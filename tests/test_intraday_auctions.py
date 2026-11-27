"""Day-ahead plus IDA1-3 on synthetic data: gates, causality, executable plans, balances."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from besslab.adapters.synthetic import synthetic_day_ahead, synthetic_intraday_auction
from besslab.data.store import SeriesStore
from besslab.forecasting.naive import SameSlotMeanForecast, SpreadToReferenceForecast
from besslab.markets.auction import AuctionMarket
from besslab.plant.model import SimplePlant
from besslab.plant.throughput import ThroughputCounter
from besslab.strategies.base import DecisionContext

START, END = date(2025, 3, 1), date(2025, 3, 20)
SERIES = {'day_ahead': 'syn', 'ida1': 'syn_ida1', 'ida2': 'syn_ida2', 'ida3': 'syn_ida3'}


def _records(seed_shift=0):
    frames = [synthetic_day_ahead('syn', START, END, 60, seed=3)]
    frames += [synthetic_intraday_auction(m, SERIES[m], START, END, seed=10 + k + seed_shift, base_seed=3)
               for k, m in enumerate(['ida1', 'ida2', 'ida3'])]
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def multi_store():
    return SeriesStore(_records())


def _forecasts():
    return {'day_ahead': SameSlotMeanForecast('syn'),
            'ida1': SpreadToReferenceForecast('syn_ida1', ['syn']),
            'ida2': SpreadToReferenceForecast('syn_ida2', ['syn_ida1', 'syn']),
            'ida3': SpreadToReferenceForecast('syn_ida3', ['syn_ida2', 'syn_ida1', 'syn'])}


def test_auction_calendar(multi_store):
    day = date(2025, 3, 12)
    p = {m: AuctionMarket(m, multi_store, s).products(day) for m, s in SERIES.items()}
    local = lambda ts: ts.tz_convert('Europe/Berlin').strftime('%d. %H:%M')
    assert [local(p[m].gate) for m in SERIES] == ['11. 12:00', '11. 15:00', '11. 22:00', '12. 10:00']
    assert len(p['ida1'].starts) == 96 and len(p['ida3'].starts) == 48 and local(p['ida3'].starts[0]) == '12. 12:00'


def test_ida_forecast_is_causal():
    """IDA1 forecast for D uses D's day-ahead prices (published) but never D's IDA1 result."""
    day = date(2025, 3, 12)
    base, changed = _records(), _records()
    market = AuctionMarket('ida1', SeriesStore(base), 'syn_ida1')
    now = market.products(day).gate - pd.Timedelta(minutes=15)
    future = (changed['series_id'] == 'syn_ida1') & (changed['available_at'] > now)
    changed.loc[future, 'value'] = 999.0
    targets = market.products(day).starts
    a = SpreadToReferenceForecast('syn_ida1', ['syn']).predict(SeriesStore(base).as_of(now), targets)
    b = SpreadToReferenceForecast('syn_ida1', ['syn']).predict(SeriesStore(changed).as_of(now), targets)
    pd.testing.assert_series_equal(a, b)
    da = SeriesStore(base).truth('syn', targets[0], targets[-1] + pd.Timedelta(minutes=15))['value']
    assert np.isfinite(a).all() and abs(a.mean() - da.mean()) < 20      # level follows the known day-ahead price


def test_ida_forecast_before_day_ahead_result_uses_day_ahead_forecast_plus_spread(multi_store):
    """At a capacity gate (D-1 08:45) D's day-ahead price is unknown: IDA1 = day-ahead forecast + mean IDA1 - DA
    spread of the same slot; without a reference forecast it falls back to the IDA1 same-slot mean."""
    day = date(2025, 3, 12)
    targets = AuctionMarket('ida1', multi_store, 'syn_ida1').products(day).starts
    now = pd.Timestamp('2025-03-11 08:45', tz='Europe/Berlin').tz_convert('UTC')
    view = multi_store.as_of(now)
    da_fc = SameSlotMeanForecast('syn')
    chained = SpreadToReferenceForecast('syn_ida1', ['syn'], 7, da_fc).predict(view, targets)
    hist = pd.concat([view.series(s, now - pd.Timedelta(days=10), targets[0])['value'].rename(s) for s in ('syn_ida1', 'syn')],
                     axis=1, sort=True)                                  # all published results up to the delivery day
    hist = hist.reindex(pd.date_range(hist.index.min(), hist.index.max(), freq='15min')).ffill(limit=3).dropna()   # hourly DA over its QHs
    local = hist.index.tz_convert('Europe/Berlin')
    keep = pd.Index(local.date).isin(sorted(set(local.date))[-7:])
    spread = (hist['syn_ida1'] - hist['syn'])[keep].groupby(local[keep].strftime('%H:%M')).mean()
    expected = da_fc.predict(view, targets).to_numpy() + spread.reindex(targets.tz_convert('Europe/Berlin').strftime('%H:%M')).to_numpy()
    np.testing.assert_allclose(chained.to_numpy(), expected)
    plain = SpreadToReferenceForecast('syn_ida1', ['syn'], 7).predict(view, targets)
    pd.testing.assert_series_equal(plain, SameSlotMeanForecast('syn_ida1', 7).predict(view, targets))


def test_ida_decision_on_top_of_day_ahead_is_executable(multi_store, asset, spec):
    pytest.importorskip('highspy')
    from besslab.strategies.milp import AuctionMilpStrategy, MilpSettings
    day = date(2025, 3, 12)
    ida1 = AuctionMarket('ida1', multi_store, 'syn_ida1').products(day)
    now = ida1.gate - pd.Timedelta(minutes=15)
    horizon = pd.date_range(now, ida1.end, freq='15min', inclusive='left')
    fixed = pd.Series(0.0, index=horizon)
    hours = fixed.index.tz_convert('Europe/Berlin').hour
    fixed[(fixed.index >= ida1.starts[0]) & (hours >= 18) & (hours < 20)] = 0.5      # day-ahead sale 18-20 h
    fixed[(fixed.index >= ida1.starts[0]) & (hours >= 2) & (hours < 4)] = -0.5       # day-ahead purchase 2-4 h
    ctx = DecisionContext(now, multi_store.as_of(now), asset, spec, asset.e_initial, ThroughputCounter(asset, spec), fixed, ida1)
    decision = AuctionMilpStrategy(_forecasts(), MilpSettings(time_limit_s=10, mip_rel_gap=1e-2)).decide(ctx)
    assert decision.info['status'] in ('optimal', 'feasible')
    assert all(b.market == 'ida1' and b.delivery_end - b.delivery_start == pd.Timedelta(minutes=15) for b in decision.bids)
    plan = decision.plan
    plant = SimplePlant(asset, ctx.energy_mwh)
    for t, row in plan.iterrows():
        assert plant.energy_mwh == pytest.approx(row['energy_start_mwh'], abs=1e-6), t
        assert plant.step(row['scheduled_mw'] + asset.aux_power_mw, 0.25).limited_by is None, t


def test_replay_with_all_auctions(multi_store, asset, spec):
    pytest.importorskip('highspy')
    from besslab.engine.simulator import Simulation
    from besslab.evaluation.kpis import compute_kpis
    from besslab.settlement.book import fill_cashflows
    from besslab.strategies.milp import AuctionMilpStrategy, MilpSettings
    markets = [AuctionMarket(m, multi_store, s) for m, s in SERIES.items()]
    strategy = AuctionMilpStrategy(_forecasts(), MilpSettings(time_limit_s=10, mip_rel_gap=1e-2))
    result = Simulation(asset, spec, multi_store, markets, strategy, date(2025, 3, 10), date(2025, 3, 12)).run()
    kpis = compute_kpis(result, asset, spec, fill_cashflows(result.fills, {}))
    assert kpis['energy_balance_error_mwh'] == pytest.approx(0.0, abs=1e-9)
    assert kpis['bids_rejected'] == 0 and kpis['decisions_failed'] == 0
    assert set(result.decisions['market']) == set(SERIES)
    assert len(result.decisions) == 4 * 2
    assert kpis['efc_per_day_max'] <= spec.limit_efc_per_day + 1e-6
    assert kpis['imbalance_abs_mwh'] == pytest.approx(0.0, abs=1e-3)
    # every decision happened before its own gate
    for d in result.decisions.itertuples():
        assert d.decided_at < AuctionMarket(d.market, multi_store, SERIES[d.market]).products(d.day).gate

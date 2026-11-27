"""FCR: frequency response, sub-second plant, capacity market, MILP reserve logic, end-to-end replay."""
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from besslab.adapters.frequency import FrequencySeries, daily_activation_records, fcr_response
from besslab.adapters.synthetic import synthetic_day_ahead, synthetic_fcr_prices, synthetic_frequency
from besslab.data.store import SeriesStore
from besslab.forecasting.naive import ActivationRatioForecast, SameSlotMeanForecast
from besslab.markets.auction import AuctionMarket
from besslab.markets.capacity import CapacityAuctionMarket, ReserveBid
from besslab.plant.model import SimplePlant
from besslab.plant.throughput import ThroughputCounter
from besslab.strategies.base import DecisionContext

START, END = date(2025, 3, 1), date(2025, 3, 16)


def test_frequency_response_sign_saturation_deadband():
    f = np.array([49.8, 49.9, 50.0, 50.1, 50.3, np.nan, 50.005])
    assert np.allclose(fcr_response(f, 200.0), [1.0, 0.5, 0.0, -0.5, -1.0, 0.0, -0.025])
    assert fcr_response(np.array([50.005]), 200.0, deadband_mhz=10.0)[0] == 0.0


def test_step_profile_matches_quarter_hour_step(asset):
    a, b = SimplePlant(asset, 1.0), SimplePlant(asset, 1.0)
    a.step(0.4, 0.25)
    prof = b.step_profile(np.full(900, 0.4), 1 / 3600)
    assert b.energy_mwh == pytest.approx(a.energy_mwh) and prof.discharge_ac_mwh == pytest.approx(0.1)
    c = SimplePlant(asset, asset.e_min + 0.01)
    prof = c.step_profile(np.full(900, 0.8), 1 / 3600)
    assert prof.soc_limited_steps > 0 and c.energy_mwh == pytest.approx(asset.e_min)


def test_capacity_products_and_award(synthetic_store):
    store = SeriesStore(synthetic_fcr_prices('fcr', START, date(2025, 4, 2), seed=1))
    market = CapacityAuctionMarket('fcr', store, 'fcr', increment_mw=0.1)
    spring = market.products(date(2025, 3, 30))
    hours = ((spring.ends - spring.starts).total_seconds() / 3600).tolist()
    assert hours == [3, 4, 4, 4, 4, 4]                                                   # DST change inside block 1
    assert spring.gate == pd.Timestamp('2025-03-29 07:00', tz='UTC')                     # 08:00 CET on D-1
    day = date(2025, 3, 10)
    p = market.products(day)
    late = market.submit(day, [ReserveBid('fcr', p.starts[0], p.ends[0], 0.8)], p.gate + pd.Timedelta(minutes=1))
    assert late.rejected and 'gate closed' in late.rejected[0][1]
    odd = market.submit(day, [ReserveBid('fcr', p.starts[0], p.ends[0], 0.25)], p.gate - pd.Timedelta(hours=1))
    assert odd.rejected
    market.submit(day, [ReserveBid('fcr', p.starts[1], p.ends[1], 0.8)], p.gate - pd.Timedelta(hours=1))
    award = market.clear(day, p.publication)[0]
    price = store.truth('fcr', p.starts[1], p.ends[1])['value'].iloc[0]
    assert award.amount_eur == pytest.approx(0.8 * price)                                  # EUR/MW per block, no hour factor


@pytest.fixture
def fcr_store():
    records = [synthetic_day_ahead('syn', START, END, 60, seed=3), synthetic_fcr_prices('fcr', START, END, seed=2)]
    values, t0 = synthetic_frequency(START, END, seed=5)
    freq = FrequencySeries(values, t0)
    records.append(daily_activation_records(freq, START, END, 200.0))
    return SeriesStore(pd.concat(records, ignore_index=True)), freq


def _milp(price_override=None):
    from besslab.strategies.milp import AuctionMilpStrategy, MilpSettings
    forecasts = {'day_ahead': SameSlotMeanForecast('syn'), 'fcr': SameSlotMeanForecast('fcr')}
    return AuctionMilpStrategy(forecasts, MilpSettings(time_limit_s=10, mip_rel_gap=1e-2), activation=ActivationRatioForecast())


@pytest.mark.parametrize('fcr_price, expect_reserve', [(5000.0, True), (0.0, False)])
def test_fcr_gate_weighs_reserve_against_anticipated_arbitrage(fcr_store, asset, spec, fcr_price, expect_reserve):
    pytest.importorskip('highspy')
    store, _ = fcr_store
    recs = store.records('fcr').copy()
    recs['value'] = fcr_price
    store = SeriesStore(pd.concat([store.records('syn'), recs, store.records('fcr_activation_abs'), store.records('fcr_activation_net')]))
    day = date(2025, 3, 12)
    fcr = CapacityAuctionMarket('fcr', store, 'fcr', increment_mw=0.1).products(day)
    da = AuctionMarket('day_ahead', store, 'syn').products(day)
    now = fcr.gate - pd.Timedelta(minutes=15)
    horizon = pd.date_range(now, fcr.end, freq='15min', inclusive='left')
    ctx = DecisionContext(now, store.as_of(now), asset, replace(spec, budget='none'), asset.e_initial, ThroughputCounter(asset, spec),
                          pd.Series(0.0, index=horizon), fcr, pd.Series(0.0, index=horizon), {'day_ahead': da})
    decision = _milp().decide(ctx)
    assert decision.info['status'] in ('optimal', 'feasible')
    assert all(isinstance(b, ReserveBid) for b in decision.bids)                           # day-ahead only anticipated, not bid
    offered = [b.capacity_mw for b in decision.bids]
    if expect_reserve:
        assert len(offered) == 6 and max(offered) == pytest.approx(0.8)                    # 1 MW / 1.25 power factor
    else:
        assert offered == []


def test_fixed_reserve_limits_day_ahead_plan(fcr_store, asset, spec):
    pytest.importorskip('highspy')
    store, _ = fcr_store
    day = date(2025, 3, 12)
    da = AuctionMarket('day_ahead', store, 'syn').products(day)
    now = da.gate - pd.Timedelta(minutes=15)
    horizon = pd.date_range(now, da.end, freq='15min', inclusive='left')
    reserve = pd.Series(0.0, index=horizon)
    reserve[(reserve.index >= da.starts[0]) & (reserve.index < da.starts[0] + pd.Timedelta(hours=8))] = 0.4
    ctx = DecisionContext(now, store.as_of(now), asset, spec, asset.e_initial, ThroughputCounter(asset, spec),
                          pd.Series(0.0, index=horizon), da, reserve, {})
    plan = _milp().decide(ctx).plan
    held = plan['reserve_mw'] > 0
    p_bat = plan['p_discharge_mw'] - plan['p_charge_mw']
    assert (p_bat[held] + 1.25 * 0.4 <= asset.power_discharge_mw + 1e-6).all()
    assert (p_bat[held] - 1.25 * 0.4 >= -asset.power_charge_mw - 1e-6).all()
    e = plan['energy_start_mwh'][held]
    assert (e >= asset.e_min + 0.25 * 0.4 / asset.eta_discharge - 1e-6).all()
    assert (e <= asset.e_max - 0.25 * 0.4 * asset.eta_charge + 1e-6).all()


def test_replay_with_fcr_and_day_ahead(fcr_store, asset, spec):
    pytest.importorskip('highspy')
    from besslab.engine.simulator import FcrPhysics, Simulation
    from besslab.evaluation.kpis import compute_kpis
    from besslab.settlement.book import fill_cashflows, reserve_cashflows
    store, freq = fcr_store
    markets = [CapacityAuctionMarket('fcr', store, 'fcr', increment_mw=0.1), AuctionMarket('day_ahead', store, 'syn')]
    result = Simulation(asset, spec, store, markets, _milp(), date(2025, 3, 10), date(2025, 3, 12), fcr=FcrPhysics(freq)).run()
    cash = pd.concat([fill_cashflows(result.fills, {}), reserve_cashflows(result.awards, {'fcr': 0.2})], ignore_index=True)
    kpis = compute_kpis(result, asset, spec, cash)
    assert kpis['energy_balance_error_mwh'] == pytest.approx(0.0, abs=1e-6)
    assert kpis['decisions_failed'] == 0 and kpis['bids_rejected'] == 0
    assert kpis['capacity_revenue_eur'] == pytest.approx(result.awards['amount_eur'].sum(), abs=0.01)   # KPIs rounded to cents
    assert kpis['pool_fee_eur'] == pytest.approx(-0.2 * kpis['capacity_revenue_eur'], abs=0.01)
    if kpis['capacity_revenue_eur'] > 0:
        assert kpis['fcr_request_abs_mwh'] > 0                                             # activation creates throughput
        assert kpis['fcr_shortfall_mwh'] < 0.01 * kpis['fcr_request_abs_mwh'] + 1e-6
    assert kpis['efc_per_day_max'] <= spec.limit_efc_per_day + 0.05                        # expected vs. actual activation

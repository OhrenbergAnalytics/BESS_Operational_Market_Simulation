"""Diagnostic foresight beyond prices (waterfall steps 'aFRR energy known' and 'perfect foresight'): realised aFRR
activation profile and energy-bid oracle, realised FCR activation, IDC prices of the trades still to come, and the
deterministic node limit of the MILP. Synthetic content only."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from besslab.adapters.afrr import AfrrSetpoint, CbmpSeries
from besslab.adapters.epex_trades import TradeTape
from besslab.adapters.frequency import FrequencySeries, daily_activation_records
from besslab.adapters.synthetic import (synthetic_afrr_setpoint, synthetic_cbmp, synthetic_day_ahead, synthetic_frequency,
                                        synthetic_trade_tape)
from besslab.core.time import QUARTER_HOUR, local_day_bounds
from besslab.data.store import SeriesStore
from besslab.forecasting.afrr import (AfrrActivationForecast, AfrrActivationTruth, AfrrEnergyBidOracle, AfrrEnergyRule,
                                     held_cbmp)
from besslab.forecasting.naive import FcrActivationTruth
from besslab.markets.continuous import ContinuousMarket, ContinuousPriceTruth, ContinuousSettings

START, END = date(2025, 3, 1), date(2025, 3, 16)
DAY = date(2025, 3, 12)


@pytest.fixture(scope='module')
def afrr_data():
    data, c0 = synthetic_cbmp(START, END, seed=1)
    sp = AfrrSetpoint(*synthetic_afrr_setpoint(START, END, seed=2))
    store = SeriesStore(synthetic_day_ahead('syn', START, END, 60, seed=3))
    return CbmpSeries(data, c0), sp, store


def _margin(sp, cbmp, start, pos_bid, neg_bid, cost_pos, cost_neg, mw=1.0):
    """Realised margin of one quarter hour's energy bids, with activation and pay as in the controller."""
    up, dn = sp.activation(start, start, 900, pos_bid, neg_bid, mw, mw)
    p_up, p_dn = held_cbmp(cbmp, start, 900)
    return float(np.nansum(up * (p_up - cost_pos)) + np.nansum(dn * (cost_neg - p_dn)))


def test_energy_bid_oracle_never_earns_less_than_the_cost_bid(afrr_data):
    cbmp, sp, _ = afrr_data
    oracle = AfrrEnergyBidOracle(sp, cbmp, 10_000.0)
    assert oracle.uses_future_information
    rng = np.random.default_rng(0)
    qh = pd.date_range(*local_day_bounds(DAY), freq=QUARTER_HOUR, inclusive='left')
    better = 0
    for start in qh[::3]:
        cost_pos, cost_neg = float(rng.uniform(0, 300)), float(rng.uniform(-100, 150))
        pos, neg = oracle.bids(start, cost_pos, cost_neg, 1.0, 1.0)
        got = _margin(sp, cbmp, start, pos, neg, cost_pos, cost_neg)
        base = _margin(sp, cbmp, start, cost_pos, cost_neg, cost_pos, cost_neg)
        assert got >= base - 1e-6
        assert got >= -1e-6                                    # never a loss: no activation is always possible
        better += got > base + 1e-6
    assert better > 0


def test_energy_bid_oracle_stays_out_when_nothing_pays(afrr_data):
    cbmp, sp, _ = afrr_data
    oracle = AfrrEnergyBidOracle(sp, cbmp, 10_000.0)
    start = local_day_bounds(DAY)[0] + pd.Timedelta(hours=9)
    assert oracle.bids(start, 1e6, -1e6, 1.0, 1.0) == (10_000.0, -10_000.0)
    assert AfrrEnergyBidOracle(None, cbmp, 10_000.0).bids(start, 50.0, 20.0, 1.0, 1.0) == (50.0, 20.0)   # CBMP rule


def test_activation_truth_matches_the_causal_statistics_of_the_same_day(afrr_data):
    cbmp, sp, store = afrr_data
    rule = AfrrEnergyRule('syn', 10.0, 10.0)
    truth = AfrrActivationTruth(cbmp, rule, store, setpoint=sp)
    assert truth.uses_future_information
    day_start, day_end = local_day_bounds(DAY)
    qh = pd.date_range(day_start, day_end, freq=QUARTER_HOUR, inclusive='left')
    prof = truth.profile(store.as_of(day_start - pd.Timedelta(days=1)), qh)
    assert prof['source'] == 'truth' and len(prof['k_pos']) == len(qh)
    assert ((prof['k_pos'] >= 0) & (prof['k_pos'] <= 1)).all() and prof['k_pos'].std() > 0
    k_pos, k_neg, up_eur, dn_eur, n = AfrrActivationForecast(cbmp, rule, setpoint=sp)._day(store.as_of(day_end + pd.Timedelta(days=2)), DAY)
    assert prof['k_pos'].mean() == pytest.approx(k_pos) and prof['k_neg'].mean() == pytest.approx(k_neg)
    assert np.sum(prof['k_pos'] * prof['price_up']) * 900 == pytest.approx(up_eur, rel=1e-3)   # price held across gaps


def test_fcr_activation_truth_matches_the_daily_statistics():
    values, t0 = synthetic_frequency(START, END, seed=5)
    freq = FrequencySeries(values, t0)
    day_start, day_end = local_day_bounds(DAY)
    qh = pd.date_range(day_start, day_end, freq=QUARTER_HOUR, inclusive='left')
    k_abs, k_net = FcrActivationTruth(freq, 200.0).profile(None, qh)
    daily = daily_activation_records(freq, DAY, date(2025, 3, 13), 200.0).set_index('series_id')['value']
    assert k_abs.mean() == pytest.approx(daily['fcr_activation_abs']) and k_net.mean() == pytest.approx(daily['fcr_activation_net'])


def test_continuous_truth_prices_the_trades_an_order_placed_now_can_meet(tmp_path):
    synthetic_trade_tape(tmp_path, START, END, seed=4, base_seed=3)
    tape, settings = TradeTape(tmp_path), ContinuousSettings()
    market = ContinuousMarket(tape, settings)
    now = market.decision_times(DAY)[5]
    prod = market.products(DAY, now)
    view = SeriesStore(synthetic_day_ahead('syn', START, END, 60, seed=3)).as_of(now)
    buy, sell = ContinuousPriceTruth(tape, settings).predict_bid_ask(view, prod.starts)
    start = prod.starts[4]
    until = min(now + pd.Timedelta(minutes=settings.cadence_min), start - pd.Timedelta(minutes=settings.close_lead_min))
    prices, volumes = tape.window(DAY, start, now + pd.Timedelta(seconds=settings.latency_s), until)
    assert volumes.sum() > 0
    vwap = prices @ volumes / volumes.sum()
    assert buy[start] == pytest.approx(vwap + settings.slippage_eur_per_mwh)
    assert sell[start] == pytest.approx(vwap - settings.slippage_eur_per_mwh)


def test_foresight_extra_groups():
    from besslab.experiments import foresight_groups
    assert foresight_groups({'strategy': {'foresight': ['afrr_energy', 'idc', 'fcr_activation']}}) == {'afrr_energy', 'idc', 'fcr_activation'}
    with pytest.raises(ValueError, match='allowed'):
        foresight_groups({'strategy': {'foresight': ['weather']}})


def test_node_limit_makes_the_decision_independent_of_the_wall_clock(asset, spec):
    pytest.importorskip('highspy')
    from besslab.forecasting.naive import SameSlotMeanForecast
    from besslab.markets.auction import AuctionMarket
    from besslab.plant.throughput import ThroughputCounter
    from besslab.strategies.base import DecisionContext
    from besslab.strategies.milp import AuctionMilpStrategy, MilpSettings
    store = SeriesStore(synthetic_day_ahead('syn', START, END, 15, seed=3))
    prod = AuctionMarket('day_ahead', store, 'syn').products(DAY)
    now = prod.gate - pd.Timedelta(minutes=15)
    horizon = pd.date_range(now, prod.end, freq='15min', inclusive='left')
    infos = []
    for _ in range(2):
        strategy = AuctionMilpStrategy(SameSlotMeanForecast('syn'), MilpSettings(mip_max_nodes=3, mip_rel_gap=0.0))
        ctx = DecisionContext(now, store.as_of(now), asset, spec, asset.e_initial, ThroughputCounter(asset, spec),
                              pd.Series(0.0, index=horizon), prod)
        d = strategy.decide(ctx)
        infos.append((d.info['objective'], [(b.delivery_start, b.quantity_mw) for b in d.bids], d.info['mip_nodes']))
    assert infos[0] == infos[1]
    assert infos[0][2] is not None and infos[0][2] <= 3


def test_complete_foresight_runs_end_to_end_and_is_flagged(tmp_path):
    """perfect_foresight plus the extra groups, water-value energy bids, SOC guard and node limit, one synthetic day."""
    pytest.importorskip('highspy')
    import json
    import yaml
    from besslab.experiments import run_experiment
    synthetic_trade_tape(tmp_path / 'tape', START, END, seed=4, base_seed=3)
    rng = {'start': '2025-03-01', 'end': '2025-03-15'}
    cfg = dict(
        name='complete', period={'start': '2025-03-12', 'end': '2025-03-13'},
        asset=dict(energy_nominal_mwh=2.0, soc_min=0.1, soc_max=0.9, initial_soc=0.5, power_charge_mw=1.0, power_discharge_mw=1.0,
                   grid_import_limit_mw=1.0, grid_export_limit_mw=1.0, eta_conv=0.975, eta_cell=0.975, aux_power_mw=0.005),
        warranty={'budget': 'calendar_day', 'limit_efc_per_day': 2.0},
        data={'day_ahead': {'adapter': 'synthetic', 'series_id': 'syn', 'seed': 3, **rng},
              'fcr': {'adapter': 'synthetic_fcr', 'series_id': 'fcr', 'seed': 2, **rng},
              'frequency': {'adapter': 'synthetic_frequency', 'seed': 5, **rng},
              'afrr_capacity': {'adapter': 'synthetic_afrr_capacity', 'series_id': 'cap', 'seed': 4, **rng},
              'cbmp': {'adapter': 'synthetic_cbmp', 'seed': 6, **rng},
              'afrr_setpoint': {'adapter': 'synthetic_afrr_setpoint', 'seed': 7, **rng}},
        market={'fcr': {'series_id': 'fcr'}, 'afrr': {'series_id': 'cap', 'activation': 'setpoint_merit_order'},
                'day_ahead': {'series_id': 'syn'}, 'idc': {'trades': 'tape', 'participation': 1e6, 'latency_s': 0}},
        strategy={'type': 'perfect_foresight', 'foresight': ['afrr_energy', 'idc', 'fcr_activation'],
                  'afrr': {'truth_price': 'average', 'energy_bidding': 'water_value', 'soc_guard_h': 0.5},
                  'milp': {'mip_max_nodes': 200, 'continuous_mip_max_nodes': 100, 'mip_rel_gap': 0.01}},
    )
    path = tmp_path / 'complete.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    summary = run_experiment(path, tmp_path / 'out')
    assert len(summary) == 1
    run_dir = next((tmp_path / 'out' / 'complete').glob('*/'))
    manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['strategy']['uses_future_information'] and manifest['strategy']['diagnostic_only']
    assert 'aFRR energy foresight' in json.dumps(manifest)
    dec = pd.read_csv(run_dir / 'decisions.csv')
    assert (dec['mip_nodes'].dropna() <= 200).all()
    assert (dec.loc[dec['market'] == 'idc', 'mip_nodes'].dropna() <= 100).all()
    assert set(dec['afrr_activation_source'].dropna()) <= {'truth'}
    assert set(dec['fcr_activation_source'].dropna()) <= {'truth'}

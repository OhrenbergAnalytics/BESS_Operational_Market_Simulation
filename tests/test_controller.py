"""Technical controller: exchangeable interface, aFRR full activation ramp, reserve-first priority,
response delay, power gradient, and the matching activation forecast. Synthetic signals only."""
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from besslab.adapters.afrr import CbmpSeries
from besslab.adapters.frequency import FrequencySeries
from besslab.controllers.reserve import ControllerSettings, QuarterHour, StandardController, ramp_track
from besslab.plant.model import SimplePlant

T = pd.Timestamp('2025-03-12 10:00', tz='UTC')
PRICE = 150.0


def _cbmp(up_seconds=(0, 900), down_seconds=None, qh=2):
    """CBMP from one hour before T: up price PRICE during [a, b) seconds after T, down price -50 during down_seconds."""
    data = np.full((2, 900 + qh * 225), np.nan, dtype=np.float32)
    a, b = up_seconds
    data[0, 900 + a // 4:900 + b // 4] = PRICE
    if down_seconds:
        data[1, 900 + down_seconds[0] // 4:900 + down_seconds[1] // 4] = -50.0
    return CbmpSeries(data, T - pd.Timedelta(hours=1))


def test_ramp_track_reaches_target_at_the_given_rate():
    y = ramp_track(np.r_[np.ones(10), np.zeros(10)], 0.25)
    assert list(y[:5]) == [0.25, 0.5, 0.75, 1.0, 1.0]
    assert list(y[10:15]) == [0.75, 0.5, 0.25, 0.0, 0.0]
    assert list(ramp_track(np.ones(3), np.inf)) == [1.0, 1.0, 1.0]


def test_simulation_uses_an_exchangeable_controller(asset, spec, synthetic_store):
    from besslab.engine.simulator import Simulation
    from besslab.forecasting.naive import SameSlotMeanForecast
    from besslab.markets.auction import DayAheadMarket
    from besslab.strategies.threshold import DayAheadThresholdStrategy

    class Recording:
        name = 'recording'

        def __init__(self, inner):
            self.inner, self.calls = inner, []

        def step(self, plant, q):
            self.calls.append(q)
            return self.inner.step(plant, q)

    ctrl = Recording(StandardController(asset))
    sim = Simulation(asset, spec, synthetic_store, DayAheadMarket(synthetic_store, 'syn'),
                     DayAheadThresholdStrategy(SameSlotMeanForecast('syn', 7)), date(2025, 3, 10), date(2025, 3, 11), controller=ctrl)
    res = sim.run()
    assert len(ctrl.calls) == len(res.telemetry)
    assert [q.scheduled_mw for q in ctrl.calls] == list(res.telemetry['scheduled_mw'])


def test_afrr_setpoint_ramps_within_the_full_activation_time(asset):
    ctrl = StandardController(asset, ControllerSettings('reserve_first', 300.0), cbmp=_cbmp((0, 1800), qh=3))
    plant = SimplePlant(asset)
    first = ctrl.step(plant, QuarterHour(T, 0.0, 0.0, 0.6, 0.0, (120.0, -1e9)))
    ramp_part = 0.002 * 300 * 301 / 2                              # 0.6 MW / 300 s per second, for 300 s
    assert first['afrr_request_pos_mwh'] == pytest.approx((ramp_part + 600 * 0.6) / 3600)
    second = ctrl.step(plant, QuarterHour(T + pd.Timedelta(minutes=15), 0.0, 0.0, 0.6, 0.0, (120.0, -1e9)))
    assert second['afrr_request_pos_mwh'] == pytest.approx(0.6 * 0.25)   # the ramp state carries over
    ideal = StandardController(asset, ControllerSettings('reserve_first', 0.0), cbmp=_cbmp((0, 1800), qh=3))
    assert ideal.step(SimplePlant(asset), QuarterHour(T, 0.0, 0.0, 0.6, 0.0, (120.0, -1e9)))['afrr_request_pos_mwh'] == pytest.approx(0.15)
    # deactivation: the setpoint ramps down and the tail is paid at the last price
    third = ctrl.step(plant, QuarterHour(T + pd.Timedelta(minutes=30), 0.0, 0.0, 0.6, 0.0, (120.0, -1e9)))
    tail = 0.002 * 299 * 300 / 2 / 3600
    assert third['afrr_request_pos_mwh'] == pytest.approx(tail, rel=1e-3)
    assert third['afrr_energy_eur'] == pytest.approx(tail * PRICE, rel=1e-3)


def _at_soc_min(asset):
    plant = SimplePlant(asset, asset.e_min)
    return plant


@pytest.mark.parametrize('priority', ['pro_rata', 'reserve_first'])
def test_reserve_first_moves_the_operating_point_instead_of_missing_reserve(asset, priority):
    ctrl = StandardController(asset, ControllerSettings(priority, 0.0), cbmp=_cbmp())
    row = ctrl.step(_at_soc_min(asset), QuarterHour(T, -0.3, 0.0, 0.6, 0.0, (120.0, -1e9)))
    # empty storage, scheduled to charge 0.3 MW, positive aFRR 0.6 MW requested: the battery can only stop charging
    assert row['p_bat_mw'] == pytest.approx(0.0, abs=1e-9)
    missing = (0.6 - 0.295) * 0.25
    assert row['imbalance_mwh'] == pytest.approx(-missing)       # the balancing group sees the same deviation either way
    if priority == 'pro_rata':
        assert row['afrr_shortfall_mwh'] == pytest.approx(missing)
        assert row['afrr_pos_mwh'] == pytest.approx(0.295 * 0.25)
        assert row['op_shift_mwh'] == pytest.approx(0.0)
    else:
        assert row['afrr_shortfall_mwh'] == pytest.approx(0.0, abs=1e-12)
        assert row['afrr_pos_mwh'] == pytest.approx(0.6 * 0.25)
        assert row['op_shift_mwh'] == pytest.approx(-missing)     # operating point moved to -0.6 MW (charging)


def test_response_delay_lags_the_fcr_response(asset):
    t0 = T - pd.Timedelta(minutes=1)
    freq = np.full(1200, 50.0, dtype=np.float32)
    freq[70:] = 49.9                                              # step at T + 10 s: 100 mHz under-frequency
    series = FrequencySeries(freq, t0)
    rows = {}
    for delay in (0, 2):
        ctrl = StandardController(replace(asset, response_delay_s=delay), ControllerSettings('pro_rata', 0.0), series)
        rows[delay] = ctrl.step(SimplePlant(asset), QuarterHour(T, 0.0, 0.4, 0.0, 0.0, None))
    assert rows[0]['fcr_shortfall_mwh'] == pytest.approx(0.0, abs=1e-12)
    assert rows[2]['fcr_shortfall_mwh'] == pytest.approx(0.4 * 0.5 * 2 / 3600, rel=1e-4)   # 0.2 MW missing for 2 s (float32 frequency)


def test_power_gradient_limit(asset):
    ramped = replace(asset, ramp_mw_per_s=0.01)
    series = FrequencySeries(np.full(1200, 50.0, dtype=np.float32), T - pd.Timedelta(minutes=1))
    ctrl = StandardController(ramped, ControllerSettings('pro_rata', 0.0), series)
    plant = SimplePlant(ramped)
    prof, _ = ctrl._dispatch(plant, 0.505, np.zeros(900))       # from 0 MW to 0.505 MW with 0.01 MW/s
    steps = np.diff(np.r_[0.0, prof.p_bat_mw])
    assert steps.max() <= 0.01 + 1e-12
    assert prof.p_bat_mw[49] == pytest.approx(0.5) and prof.p_bat_mw[-1] == pytest.approx(0.505)


def test_activation_forecast_accounts_for_the_ramp():
    from besslab.adapters.synthetic import synthetic_cbmp, synthetic_day_ahead
    from besslab.data.store import SeriesStore
    from besslab.forecasting.afrr import AfrrActivationForecast, AfrrEnergyRule
    start, end = date(2025, 3, 1), date(2025, 3, 16)
    data, t0 = synthetic_cbmp(start, end, seed=1)
    store = SeriesStore(synthetic_day_ahead('syn', start, end, 60, seed=3))
    rule = AfrrEnergyRule('syn', 10.0, 10.0)
    view = store.as_of(pd.Timestamp('2025-03-12 08:45', tz='Europe/Berlin'))
    instant = AfrrActivationForecast(CbmpSeries(data, t0), rule).stats(view)
    ramped = AfrrActivationForecast(CbmpSeries(data, t0), rule, full_activation_s=300).stats(view)
    assert ramped['k_pos'] < instant['k_pos'] and ramped['k_neg'] < instant['k_neg']

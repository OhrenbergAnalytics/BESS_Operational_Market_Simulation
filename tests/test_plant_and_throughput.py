"""Hand-calculable plant energy and warranty throughput accounting."""
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from besslab.core.config import ThroughputSpec
from besslab.plant.model import SimplePlant
from besslab.plant.throughput import ThroughputCounter, window_limit


def test_charge_one_hour_within_grid_limit(asset):
    plant = SimplePlant(asset, energy_mwh=0.5)
    for _ in range(4):
        step = plant.step(-0.9, 0.25)
    assert plant.energy_mwh == pytest.approx(0.5 + 0.9 * 0.975 * 0.975)
    assert step.p_grid_mw == pytest.approx(-0.905)          # charging power plus auxiliary load
    assert step.limited_by is None


def test_grid_import_limit_includes_auxiliary_load(asset):
    step = SimplePlant(asset, energy_mwh=0.5).step(-1.0, 0.25)
    assert step.limited_by == 'grid_import'
    assert step.p_bat_mw == pytest.approx(-0.995) and step.p_grid_mw == pytest.approx(-1.0)


def test_discharge_clipped_at_soc_min(asset):
    plant = SimplePlant(asset, energy_mwh=asset.e_min + 0.05)
    step = plant.step(1.0, 0.25)
    assert step.limited_by == 'soc_min'
    assert plant.energy_mwh == pytest.approx(asset.e_min)
    assert step.p_bat_mw == pytest.approx(0.05 * asset.eta_discharge / 0.25)


def test_efc_coefficients(asset):
    a_ch, a_dis = ThroughputSpec().efc_coefficients(asset)          # dc, average, nominal
    assert a_ch == pytest.approx(0.5 * 0.975 / 2.0)
    assert a_dis == pytest.approx(0.5 / 0.975 / 2.0)
    a_ch, a_dis = ThroughputSpec(counting_point='ac', counting_mode='discharge', reference_energy='usable').efc_coefficients(asset)
    assert (a_ch, a_dis) == (0.0, pytest.approx(1 / 1.6))


def test_calendar_day_resets_at_local_midnight_across_dst(asset, spec):
    counter = ThroughputCounter(asset, spec)
    for start in pd.date_range('2025-03-29 22:00', '2025-03-30 02:00', freq='15min', tz='UTC', inclusive='left'):
        counter.record(start, start + pd.Timedelta(minutes=15), 0.25, 0.0)
    # 29.03. 23:00 CET = 22:00 UTC; the new local day starts at 23:00 UTC
    per_day = counter.per_local_day()
    assert per_day[date(2025, 3, 29)] == pytest.approx(4 * 0.25 * counter.a_charge)
    assert per_day[date(2025, 3, 30)] == pytest.approx(12 * 0.25 * counter.a_charge)
    assert counter.used_calendar_day(date(2025, 3, 30)) == pytest.approx(per_day[date(2025, 3, 30)])


def test_annual_limit_is_daily_average_times_days(spec):
    annual = replace(spec, budget='annual', limit_efc_per_day=1.5)
    assert window_limit(annual, date(2025, 6, 1)) == pytest.approx(1.5 * 365)
    assert window_limit(replace(spec, limit_efc_per_day=None), date(2025, 6, 1)) is None

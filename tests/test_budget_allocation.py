"""Annual budget allocation: pro-rata allowance and the causally steered shadow price."""
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from besslab.plant.throughput import ThroughputCounter
from besslab.strategies.budget import AllocationSettings, annual_plan
from conftest import make_context

DAY = date(2025, 3, 12)
SHADOW = AllocationSettings(type='shadow_price', initial_eur_per_efc=10.0, gain_eur_per_efc2=20.0)


def _counter_with_usage(asset, spec, efc_total):
    """Spread `efc_total` EFC of discharge evenly over 1 Jan .. 10 Mar 2025."""
    counter = ThroughputCounter(asset, spec)
    starts = pd.date_range('2025-01-01 00:00', '2025-03-10 00:00', freq='15min', tz='UTC', inclusive='left')
    per_step = efc_total / len(starts) / counter.a_discharge
    for s in starts:
        counter.record(s, s + pd.Timedelta(minutes=15), 0.0, per_step)
    return counter


@pytest.mark.parametrize('used, expect_positive', [(30.0, False), (120.0, True)])
def test_shadow_price_follows_budget_path(synthetic_store, asset, spec, used, expect_positive):
    annual = replace(spec, budget='annual', limit_efc_per_day=1.0)
    ctx = make_context(synthetic_store, asset, annual, DAY, counter=_counter_with_usage(asset, annual, used))
    plan = annual_plan(ctx, DAY, SHADOW)
    elapsed = (ctx.now - pd.Timestamp('2024-12-31 23:00', tz='UTC')) / pd.Timedelta(days=1)
    assert plan.target_to_date_efc == pytest.approx(elapsed * 1.0)
    assert plan.used_to_date_efc == pytest.approx(used)
    expected = max(0.0, 10.0 + 20.0 * (used - plan.target_to_date_efc))
    assert plan.shadow_price_eur_per_efc == pytest.approx(expected)
    assert (plan.shadow_price_eur_per_efc > 0) == expect_positive
    assert plan.cap_efc == pytest.approx(365.0 - used)          # only the yearly remainder is hard


def test_pro_rata_allowance(synthetic_store, asset, spec):
    annual = replace(spec, budget='annual', limit_efc_per_day=1.0)
    ctx = make_context(synthetic_store, asset, annual, DAY, counter=_counter_with_usage(asset, annual, 50.0))
    plan = annual_plan(ctx, DAY, AllocationSettings())
    remaining_days = 365 - DAY.timetuple().tm_yday + 1
    assert plan.cap_efc == pytest.approx((365.0 - 50.0) / remaining_days)
    assert plan.shadow_price_eur_per_efc == 0.0


def test_higher_shadow_price_means_fewer_cycles(synthetic_store, asset, spec):
    pytest.importorskip('highspy')
    from besslab.forecasting.naive import SameSlotMeanForecast
    from besslab.strategies.milp import DayAheadMilpStrategy, MilpSettings
    ctx = make_context(synthetic_store, asset, replace(spec, budget='none'), DAY)
    efc = {}
    for price in (0.0, 400.0):
        plan = DayAheadMilpStrategy(SameSlotMeanForecast('syn', 7), MilpSettings(time_limit_s=10, mip_rel_gap=1e-2,
                                    cycle_cost_eur_per_efc=price)).decide(ctx).plan
        efc[price] = plan['efc'].sum()
    assert efc[400.0] < efc[0.0]

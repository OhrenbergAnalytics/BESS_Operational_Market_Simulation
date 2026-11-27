"""Reference MILP: causality, negative prices, budgets, commitments, product structure."""
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('highspy')

from besslab.adapters.synthetic import synthetic_day_ahead
from besslab.data.store import SeriesStore
from besslab.forecasting.naive import SameSlotMeanForecast
from besslab.plant.model import SimplePlant
from besslab.strategies.milp import DayAheadMilpStrategy, MilpSettings
from conftest import make_context

DAY = date(2025, 3, 12)
FAST = MilpSettings(time_limit_s=10, mip_rel_gap=1e-2)


def milp(settings=FAST):
    return DayAheadMilpStrategy(SameSlotMeanForecast('syn', 7), settings)


def test_future_data_do_not_change_decision(synthetic_store, asset, spec):
    """Values published after the decision time (the delivery day itself) must not matter."""
    records = synthetic_day_ahead('syn', date(2025, 3, 1), date(2025, 3, 20), 60, seed=3)
    changed = records.copy()
    decision_time = make_context(synthetic_store, asset, spec, DAY).now
    future = changed['available_at'] > decision_time
    changed.loc[future, 'value'] = -changed.loc[future, 'value'] * 5
    a = milp().decide(make_context(SeriesStore(records), asset, spec, DAY))
    b = milp().decide(make_context(SeriesStore(changed), asset, spec, DAY))
    assert [(x.delivery_start, x.quantity_mw) for x in a.bids] == [(x.delivery_start, x.quantity_mw) for x in b.bids]


def test_negative_prices_no_energy_burning(asset, spec):
    """With negative prices the plan must stay executable by the independent plant model:
    no simultaneous charge/discharge and an identical energy path when replayed."""
    records = synthetic_day_ahead('syn', date(2025, 3, 1), date(2025, 3, 20), 60, seed=3)
    records['value'] = -abs(records['value']) - 50                       # every price strongly negative
    ctx = make_context(SeriesStore(records), asset, replace(spec, budget='none'), DAY)
    decision = milp().decide(ctx)
    plan = decision.plan
    assert not ((plan['p_charge_mw'] > 1e-6) & (plan['p_discharge_mw'] > 1e-6)).any()
    # the planned battery power replays exactly in the plant; the schedule matches it up to the (penalised)
    # planned deviation, which a time-limited incumbent on a loaded machine may carry in tiny amounts
    assert decision.info['planned_imbalance_mwh'] < 1e-3
    plant = SimplePlant(asset, ctx.energy_mwh)
    for t, row in plan.iterrows():
        assert plant.energy_mwh == pytest.approx(row['energy_start_mwh'], abs=1e-6), t
        step = plant.step(row['p_discharge_mw'] - row['p_charge_mw'], 0.25)
        assert step.limited_by is None, t


def test_daily_budget_and_terminal_energy(synthetic_store, asset, spec):
    tight = replace(spec, limit_efc_per_day=0.4)
    decision = milp().decide(make_context(synthetic_store, asset, tight, DAY))
    plan = decision.plan
    day_start = decision.plan.index[decision.plan['price_forecast'].notna()][0]
    assert plan.loc[day_start:, 'efc'].sum() <= 0.4 + 1e-6
    end_energy = plan['energy_start_mwh'].iloc[-1] + (plan['p_charge_mw'].iloc[-1] * asset.eta_charge
                                                      - plan['p_discharge_mw'].iloc[-1] / asset.eta_discharge) * 0.25
    assert end_energy >= asset.e_initial - 1e-6
    assert decision.info['budget_slack_efc'] == pytest.approx(0.0, abs=1e-9)


def test_commitments_stay_fixed_and_hourly_products_constant(synthetic_store, asset, spec):
    ctx0 = make_context(synthetic_store, asset, spec, DAY)
    fixed = pd.Series(0.0, index=ctx0.fixed_position_mw.index)
    fixed.iloc[8:12] = 0.4                                               # sold earlier for 14:00-15:00 local on D-1
    ctx = make_context(synthetic_store, asset, spec, DAY, fixed=fixed)
    plan = milp().decide(ctx).plan
    pre_day = plan['price_forecast'].isna()
    assert np.allclose(plan.loc[pre_day, 'scheduled_mw'], fixed[pre_day.to_numpy()].to_numpy())
    in_day = plan.loc[~pre_day, 'scheduled_mw']
    hourly = in_day.groupby(in_day.index.floor('h')).nunique()
    assert (hourly == 1).all()

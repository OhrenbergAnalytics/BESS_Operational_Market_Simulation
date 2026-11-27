"""End-to-end replay with synthetic prices: balances, causality of auction participation, budgets."""
from datetime import date

import pytest

pytest.importorskip('highspy')

from besslab.engine.simulator import Simulation
from besslab.evaluation.kpis import compute_kpis
from besslab.forecasting.naive import SameSlotMeanForecast
from besslab.markets.auction import DayAheadMarket
from besslab.settlement.book import fill_cashflows
from besslab.strategies.milp import DayAheadMilpStrategy, MilpSettings
from besslab.strategies.threshold import DayAheadThresholdStrategy


@pytest.mark.parametrize('kind', ['milp', 'threshold'])
def test_replay_balances(synthetic_store, asset, spec, kind):
    forecast = SameSlotMeanForecast('syn', 7)
    strategy = (DayAheadMilpStrategy(forecast, MilpSettings(time_limit_s=10, mip_rel_gap=1e-2)) if kind == 'milp'
                else DayAheadThresholdStrategy(forecast))
    market = DayAheadMarket(synthetic_store, 'syn')
    result = Simulation(asset, spec, synthetic_store, market, strategy, date(2025, 3, 9), date(2025, 3, 12)).run()
    cash = fill_cashflows(result.fills, {})
    kpis = compute_kpis(result, asset, spec, cash)

    assert kpis['energy_balance_error_mwh'] == pytest.approx(0.0, abs=1e-9)
    assert kpis['bids_rejected'] == 0 and kpis['decisions_failed'] == 0
    # trading result is exactly price x energy of the fills
    assert cash['amount_eur'].sum() == pytest.approx((result.fills['price_eur_per_mwh'] * result.fills['energy_mwh']).sum())
    # every fill was decided before the gate and executed at publication
    for d in result.decisions.itertuples():
        products = market.products(d.day)
        assert d.decided_at < products.gate
        day_fills = result.fills[(result.fills['delivery_start'] >= products.starts[0]) & (result.fills['delivery_start'] <= products.starts[-1])]
        assert (day_fills['executed_at'] == products.publication).all()
    if kind == 'milp':
        assert kpis['efc_per_day_max'] <= spec.limit_efc_per_day + 1e-6
        assert kpis['imbalance_abs_mwh'] == pytest.approx(0.0, abs=1e-6)

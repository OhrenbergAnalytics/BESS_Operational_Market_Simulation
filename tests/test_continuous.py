"""Continuous intraday: causal price feed, execution against later trades, SOC management with FCR."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from besslab.adapters.epex_trades import TradeTape
from besslab.adapters.synthetic import synthetic_day_ahead, synthetic_trade_tape
from besslab.data.store import SeriesStore
from besslab.markets.auction import Bid
from besslab.markets.continuous import ContinuousMarket, ContinuousPriceForecast, ContinuousSettings

START, END = date(2025, 3, 1), date(2025, 3, 16)
DAY = date(2025, 3, 12)


@pytest.fixture(scope='module')
def tape(tmp_path_factory):
    folder = tmp_path_factory.mktemp('tape')
    synthetic_trade_tape(folder, START, END, seed=4, base_seed=3)
    return TradeTape(folder)


def test_price_feed_only_sees_past_trades(tape):
    settings = ContinuousSettings()
    market = ContinuousMarket(tape, settings)
    now = market.decision_times(DAY)[5]
    products = market.products(DAY, now).starts
    view = SeriesStore(synthetic_day_ahead('syn', START, END, 60, seed=3)).as_of(now)
    buy, sell = ContinuousPriceForecast(tape, settings).predict_bid_ask(view, products)
    assert np.allclose((buy - sell).dropna(), 2 * settings.slippage_eur_per_mwh)
    # recompute VWAP by hand from trades strictly before now - latency
    frame = tape._day(DAY)
    seen = frame[(frame['execution_time'] > now - pd.Timedelta(minutes=60)) & (frame['execution_time'] <= now - pd.Timedelta(seconds=5))
                 & frame['delivery_start'].eq(products[0])]
    expected = (seen['price_eur_per_mwh'] * seen['volume_mwh']).sum() / seen['volume_mwh'].sum()
    assert (buy.iloc[0] + sell.iloc[0]) / 2 == pytest.approx(expected)
    assert products[0] >= now + pd.Timedelta(minutes=settings.lead_min)


def test_orders_fill_only_against_later_trades_within_limits(tape):
    settings = ContinuousSettings(participation=0.5)
    market = ContinuousMarket(tape, settings)
    now = market.decision_times(DAY)[4]
    product = market.products(DAY, now).starts[4]
    end = product + pd.Timedelta(minutes=15)
    cheap, rich = -1000.0, 1000.0
    result = market.submit(DAY, [Bid('idc', product, end, 0.5, rich, now),       # sell far above market: no fill
                                 Bid('idc', product, end, -0.5, rich, now),      # buy with generous limit: fills
                                 Bid('idc', product, end, -0.5, cheap, now)], now)   # buy below market: no fill
    assert len(result.accepted) == 3
    expiry = min(now + pd.Timedelta(minutes=settings.cadence_min), product - pd.Timedelta(minutes=settings.close_lead_min))
    fills, filled = [], 0.0
    for t in pd.date_range(now + pd.Timedelta(minutes=15), expiry + pd.Timedelta(minutes=30), freq='15min'):
        new = market.process(t)
        fills += new
        filled += sum(abs(f.quantity_mw) * 0.25 for f in new)
        # booked step by step, never more than the participation share of the trades seen so far
        seen = tape.trades(DAY, pd.DatetimeIndex([product]), now + pd.Timedelta(seconds=5), min(t, expiry))['volume_mwh'].sum()
        assert filled <= 0.5 * seen + 1e-9
        assert all(now < f.executed_at <= min(t, expiry) for f in new)
    assert fills and all(f.quantity_mw < 0 and f.price_eur_per_mwh == rich for f in fills)
    assert filled <= 0.5 * 0.25 + 1e-9                                                # at most the order size
    assert market._orders == []                                                       # expired orders are gone


def test_trading_closes_before_delivery(tape):
    market = ContinuousMarket(tape, ContinuousSettings(close_lead_min=30))
    product = pd.Timestamp('2025-03-12 12:00', tz='UTC')
    late = product - pd.Timedelta(minutes=20)
    result = market.submit(DAY, [Bid('idc', product, product + pd.Timedelta(minutes=15), 0.2, 50.0, late)], late)
    assert result.rejected and 'trading closed' in result.rejected[0][1]


def test_fcr_with_continuous_intraday_keeps_soc_managed(tape, asset, spec):
    pytest.importorskip('highspy')
    from besslab.adapters.frequency import FrequencySeries, daily_activation_records
    from besslab.adapters.synthetic import synthetic_fcr_prices, synthetic_frequency
    from besslab.engine.simulator import FcrPhysics, Simulation
    from besslab.evaluation.kpis import compute_kpis
    from besslab.forecasting.naive import ActivationRatioForecast, SameSlotMeanForecast
    from besslab.markets.auction import AuctionMarket
    from besslab.markets.capacity import CapacityAuctionMarket
    from besslab.settlement.book import fill_cashflows, reserve_cashflows
    from besslab.strategies.milp import AuctionMilpStrategy, MilpSettings
    values, t0 = synthetic_frequency(START, END, seed=5)
    values = values + np.float32(0.02)                                   # biased frequency: FCR keeps charging the battery
    freq = FrequencySeries(values, t0)
    store = SeriesStore(pd.concat([synthetic_day_ahead('syn', START, END, 60, seed=3), synthetic_fcr_prices('fcr', START, END, seed=2),
                                   daily_activation_records(freq, START, END, 200.0)], ignore_index=True))
    settings = ContinuousSettings()
    forecasts = {'day_ahead': SameSlotMeanForecast('syn'), 'fcr': SameSlotMeanForecast('fcr'), 'idc': ContinuousPriceForecast(tape, settings)}
    strategy = AuctionMilpStrategy(forecasts, MilpSettings(time_limit_s=10, mip_rel_gap=1e-2, continuous_time_limit_s=3),
                                   activation=ActivationRatioForecast())
    results = {}
    for with_idc in (False, True):
        markets = [CapacityAuctionMarket('fcr', store, 'fcr', increment_mw=0.1), AuctionMarket('day_ahead', store, 'syn')]
        if with_idc:
            markets.append(ContinuousMarket(tape, settings))
        res = Simulation(asset, spec, store, markets, strategy, date(2025, 3, 10), date(2025, 3, 12), fcr=FcrPhysics(freq)).run()
        cash = pd.concat([fill_cashflows(res.fills, {}), reserve_cashflows(res.awards, {})], ignore_index=True)
        results[with_idc] = (res, compute_kpis(res, asset, spec, cash))
    res, kpis = results[True]
    assert kpis['energy_balance_error_mwh'] == pytest.approx(0.0, abs=1e-6)
    assert kpis['bids_rejected'] == 0
    assert (res.fills['market'] == 'idc').any()                          # intraday orders were filled
    assert set(res.decisions['market']) == {'fcr', 'day_ahead', 'idc'}
    # SOC management: with intraday the plant hits its SOC limits less often
    assert kpis['share_steps_curtailed'] <= results[False][1]['share_steps_curtailed'] + 1e-9


def test_missing_trade_day_aborts_the_run(tmp_path):
    """A delivery day without a prepared tape file must not run as a day without trades."""
    from besslab.experiments import continuous_setup
    synthetic_trade_tape(tmp_path, START, END, seed=4, base_seed=3)
    cfg = {'_config_path': (tmp_path / 'exp.yaml').as_posix(), 'market': {'idc': {'trades': '.'}},
           'period': {'start': START, 'end': END}}
    assert continuous_setup(cfg) is not None
    cfg['period'] = {'start': START, 'end': date(2025, 3, 18)}
    with pytest.raises(FileNotFoundError, match='lacks 2 delivery days'):
        continuous_setup(cfg)

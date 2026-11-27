"""Gate closure, product grid, fills, and trading without fictitious cycles."""
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from besslab.core.config import ThroughputSpec
from besslab.markets.auction import Bid, DayAheadMarket, Fill
from besslab.plant.model import SimplePlant
from besslab.plant.throughput import ThroughputCounter
from besslab.settlement.book import CommitmentBook, fill_cashflows

MARKET = 'day_ahead'
DAY = date(2025, 3, 10)


def _bid(start, quantity=0.5, minutes=60, limit=None, at=None):
    return Bid(MARKET, start, start + pd.Timedelta(minutes=minutes), quantity, limit, at)


def test_bid_after_gate_is_rejected(synthetic_store):
    market = DayAheadMarket(synthetic_store, 'syn')
    products = market.products(DAY)
    late = products.gate + pd.Timedelta(minutes=1)
    result = market.submit(DAY, [_bid(products.starts[10])], late)
    assert not result.accepted and 'gate closed' in result.rejected[0][1]


def test_invalid_product_and_increment_rejected(synthetic_store):
    market = DayAheadMarket(synthetic_store, 'syn')
    products = market.products(DAY)
    now = products.gate - pd.Timedelta(hours=1)
    result = market.submit(DAY, [_bid(products.starts[3] + pd.Timedelta(minutes=15), minutes=15),   # QH before 01.10.
                                 _bid(products.starts[4], quantity=0.25)], now)
    assert [r for _, r in result.rejected] == ['not a product of this auction', 'quantity not a multiple of 0.1 MW']


def test_fill_at_final_price_and_limit(synthetic_store):
    market = DayAheadMarket(synthetic_store, 'syn')
    products = market.products(DAY)
    now = products.gate - pd.Timedelta(hours=1)
    price = synthetic_store.truth('syn', products.starts[5], products.starts[6])['value'].iloc[0]
    market.submit(DAY, [_bid(products.starts[5], 0.5), _bid(products.starts[5], 0.3, limit=price + 1)], now)
    fills = market.clear(DAY, products.publication)
    assert len(fills) == 1 and fills[0].price_eur_per_mwh == price and fills[0].quantity_mw == 0.5


def test_sell_and_buy_back_gives_cash_but_no_cycles(asset):
    start = pd.Timestamp('2025-03-10 10:00', tz='UTC')
    end = start + pd.Timedelta(hours=1)
    book = CommitmentBook()
    book.add([Fill(MARKET, start, end, 1.0, 100.0, start), Fill(MARKET, start, end, -1.0, 90.0, start)])
    cash = fill_cashflows(book.to_frame(), {})
    assert cash['amount_eur'].sum() == pytest.approx(10.0)
    lossless = replace(asset, aux_power_mw=0.0)
    plant, counter = SimplePlant(lossless), ThroughputCounter(lossless, ThroughputSpec())
    for qh in pd.date_range(start, end, freq='15min', inclusive='left'):
        step = plant.step(book.position_at(qh), 0.25)
        counter.record(qh, qh + pd.Timedelta(minutes=15), step.charge_ac_mwh, step.discharge_ac_mwh)
    assert counter.history['efc'].sum() == 0.0

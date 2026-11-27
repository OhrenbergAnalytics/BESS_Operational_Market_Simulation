"""Uniform-price auctions (day-ahead, IDA1-3) as price taker (spec §11.1 AuctionAwardModel).

Our small asset does not move the historical clearing price. Bids are checked against gate
closure, product grid and volume increment; after publication they fill against the final price.
If the data hold no result for a delivery day, the auction is treated as not held: bids lapse and
the reason is reported (no filling of gaps).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from besslab.core.time import intervals, local_day_bounds, local_time
from besslab.data.store import SeriesStore
from besslab.markets.rules import AuctionRules, auction_rules


@dataclass(frozen=True)
class Bid:
    """Quantity in MW at the grid connection point; positive = sell, negative = buy."""
    market: str
    delivery_start: pd.Timestamp
    delivery_end: pd.Timestamp
    quantity_mw: float
    limit_price: float | None = None   # None = price-independent
    submitted_at: pd.Timestamp | None = None


@dataclass(frozen=True)
class Fill:
    market: str
    delivery_start: pd.Timestamp
    delivery_end: pd.Timestamp
    quantity_mw: float
    price_eur_per_mwh: float
    executed_at: pd.Timestamp

    @property
    def energy_mwh(self) -> float:
        return self.quantity_mw * (self.delivery_end - self.delivery_start) / pd.Timedelta(hours=1)

    @property
    def amount_eur(self) -> float:
        return self.energy_mwh * self.price_eur_per_mwh


@dataclass
class SubmissionResult:
    accepted: list[Bid] = field(default_factory=list)
    rejected: list[tuple[Bid, str]] = field(default_factory=list)


@dataclass(frozen=True)
class AuctionProducts:
    market: str
    day: date
    starts: pd.DatetimeIndex
    minutes: int
    gate: pd.Timestamp
    publication: pd.Timestamp
    volume_increment_mw: float

    @property
    def end(self) -> pd.Timestamp:
        return self.starts[-1] + pd.Timedelta(minutes=self.minutes)


class AuctionMarket:
    def __init__(self, market: str, store: SeriesStore, series_id: str):
        self.name = market
        self._store = store
        self._series_id = series_id
        self._pending: dict[date, list[Bid]] = {}
        self.lapsed: list[tuple[Bid, str]] = []

    def rules(self, day: date) -> AuctionRules:
        return auction_rules(self.name, day)

    def products(self, day: date) -> AuctionProducts:
        r = self.rules(day)
        start = local_time(day, r.delivery_from_local)
        return AuctionProducts(self.name, day, intervals(start, local_day_bounds(day)[1], r.product_minutes), r.product_minutes,
                               local_time(day, r.gate_local, r.gate_day_offset),
                               local_time(day, r.publication_local, r.publication_day_offset), r.volume_increment_mw)

    def submit(self, day: date, bids: list[Bid], now) -> SubmissionResult:
        """Accept bids only before gate closure and only on the valid product grid and increment."""
        now = pd.Timestamp(now)
        products = self.products(day)
        grid = set(products.starts)
        duration = pd.Timedelta(minutes=products.minutes)
        result = SubmissionResult()
        for bid in bids:
            steps = bid.quantity_mw / products.volume_increment_mw
            if bid.market != self.name:
                reason = f'bid for {bid.market} sent to {self.name}'
            elif now > products.gate:
                reason = f'gate closed at {products.gate}'
            elif bid.delivery_start not in grid or bid.delivery_end - bid.delivery_start != duration:
                reason = 'not a product of this auction'
            elif not math.isclose(steps, round(steps), abs_tol=1e-6):
                reason = f'quantity not a multiple of {products.volume_increment_mw} MW'
            else:
                result.accepted.append(bid)
                continue
            result.rejected.append((bid, reason))
        self._pending.setdefault(day, []).extend(result.accepted)
        return result

    def clear(self, day: date, now) -> list[Fill]:
        """Fill pending bids of `day` against the final historical clearing price."""
        bids = self._pending.pop(day, [])
        if not bids:
            return []
        prices = self._store.truth(self._series_id, min(b.delivery_start for b in bids), max(b.delivery_end for b in bids))['value']
        fills = []
        for bid in bids:
            if bid.delivery_start not in prices.index:
                self.lapsed.append((bid, 'auction not held for this product (no result in data)'))
                continue
            price = float(prices[bid.delivery_start])
            if bid.limit_price is not None and ((bid.quantity_mw > 0 and price < bid.limit_price) or
                                                (bid.quantity_mw < 0 and price > bid.limit_price)):
                continue
            fills.append(Fill(self.name, bid.delivery_start, bid.delivery_end, bid.quantity_mw, price, pd.Timestamp(now)))
        return fills


def DayAheadMarket(store: SeriesStore, series_id: str) -> AuctionMarket:
    return AuctionMarket('day_ahead', store, series_id)

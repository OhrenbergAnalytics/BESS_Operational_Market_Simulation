"""Reserve capacity auctions (spec §11.2), 4-hour blocks in local time (3 or 5 hours across a DST change).

FCR: symmetric, pay-as-cleared, price taker. Revenue = awarded MW x German settlement price in EUR/MW
per block (no hour factor).
aFRR: positive and negative products, pay-as-bid. A bid carries its own capacity price in EUR/MW/h;
it is awarded when that price does not exceed the German marginal (highest accepted) price of the
product, and it is paid its own price x block hours. Ties and the effect of our bid on the clearing
are not modelled (small bidder at the margin, assumption).
Participation is either direct (1 MW increments) or via a pool (smaller increments, pool fee as share
of the capacity revenue); both are explicit assumptions of the run. A missing German result means no
award (not a zero price).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, time

import pandas as pd

from besslab.core.time import local_day_bounds, local_time
from besslab.data.store import SeriesStore
from besslab.markets.rules import CapacityRules, capacity_rules


@dataclass(frozen=True)
class ReserveBid:
    market: str
    delivery_start: pd.Timestamp
    delivery_end: pd.Timestamp
    capacity_mw: float                  # capacity offered (FCR: symmetric)
    limit_price: float | None = None    # FCR: EUR/MW per block, None = accept any price; aFRR: own bid in EUR/MW/h
    submitted_at: pd.Timestamp | None = None
    direction: str = 'sym'              # 'sym' (FCR), 'pos' or 'neg' (aFRR)


@dataclass(frozen=True)
class ReserveAward:
    market: str
    delivery_start: pd.Timestamp
    delivery_end: pd.Timestamp
    capacity_mw: float
    price_eur_per_mw: float             # per block
    executed_at: pd.Timestamp
    direction: str = 'sym'

    @property
    def amount_eur(self) -> float:
        return self.capacity_mw * self.price_eur_per_mw


@dataclass(frozen=True)
class CapacityProducts:
    market: str
    day: date
    starts: pd.DatetimeIndex
    ends: pd.DatetimeIndex
    gate: pd.Timestamp
    publication: pd.Timestamp
    increment_mw: float
    rules: CapacityRules

    @property
    def end(self) -> pd.Timestamp:
        return self.ends[-1]

    def block_of(self, qh: pd.DatetimeIndex):
        """Block index for each quarter-hour start (-1 outside the day)."""
        idx = self.starts.get_indexer(qh, method='ffill')
        idx[(qh < self.starts[0]) | (qh >= self.end)] = -1
        return idx


@dataclass
class ReserveSubmission:
    accepted: list[ReserveBid] = field(default_factory=list)
    rejected: list[tuple[ReserveBid, str]] = field(default_factory=list)


class CapacityAuctionMarket:
    def __init__(self, market: str, store: SeriesStore, series_id: str, increment_mw: float | None = None):
        self.name = market
        self._store = store
        self._series_id = series_id
        self._increment = increment_mw
        self._pending: dict[date, list[ReserveBid]] = {}
        self.lapsed: list[tuple[ReserveBid, str]] = []

    def rules(self, day: date) -> CapacityRules:
        return capacity_rules(self.name, day)

    def products(self, day: date) -> CapacityProducts:
        r = self.rules(day)
        starts = [local_time(day, time(h)) for h in range(0, 24, r.block_hours)]
        ends = starts[1:] + [local_day_bounds(day)[1]]
        return CapacityProducts(self.name, day, pd.DatetimeIndex(starts), pd.DatetimeIndex(ends),
                                local_time(day, r.gate_local, r.gate_day_offset),
                                local_time(day, r.publication_local, r.publication_day_offset),
                                self._increment or r.direct_increment_mw, r)

    def submit(self, day: date, bids: list[ReserveBid], now) -> ReserveSubmission:
        now = pd.Timestamp(now)
        products = self.products(day)
        blocks = dict(zip(products.starts, products.ends))
        result = ReserveSubmission()
        for bid in bids:
            steps = bid.capacity_mw / products.increment_mw
            if bid.market != self.name:
                reason = f'bid for {bid.market} sent to {self.name}'
            elif now > products.gate:
                reason = f'gate closed at {products.gate}'
            elif blocks.get(bid.delivery_start) != bid.delivery_end:
                reason = 'not a product of this auction'
            elif bid.capacity_mw <= 0 or not math.isclose(steps, round(steps), abs_tol=1e-6):
                reason = f'capacity must be a positive multiple of {products.increment_mw} MW'
            else:
                result.accepted.append(bid)
                continue
            result.rejected.append((bid, reason))
        self._pending.setdefault(day, []).extend(result.accepted)
        return result

    def clear(self, day: date, now) -> list[ReserveAward]:
        bids = self._pending.pop(day, [])
        if not bids:
            return []
        prices = self._store.truth(self._series_id, min(b.delivery_start for b in bids), max(b.delivery_end for b in bids))['value']
        awards = []
        for bid in bids:
            if bid.delivery_start not in prices.index:
                self.lapsed.append((bid, 'auction not held for this product (no German result in data)'))
                continue
            price = float(prices[bid.delivery_start])
            if bid.limit_price is not None and bid.limit_price > price:
                continue
            awards.append(ReserveAward(self.name, bid.delivery_start, bid.delivery_end, bid.capacity_mw, price, pd.Timestamp(now)))
        return awards


class AfrrCapacityMarket(CapacityAuctionMarket):
    """aFRR capacity: positive/negative bids with own price (pay-as-bid) against the German marginal price.
    Price series: <series_id>_marginal_pos|neg in EUR/MW/h."""

    def __init__(self, store: SeriesStore, series_id: str, increment_mw: float | None = None, market: str = 'afrr'):
        super().__init__(market, store, series_id, increment_mw)

    def submit(self, day: date, bids: list[ReserveBid], now) -> ReserveSubmission:
        bad = [(b, 'aFRR bids need direction pos or neg and a finite capacity price')
               for b in bids if b.direction not in ('pos', 'neg') or b.limit_price is None or not math.isfinite(b.limit_price)]
        result = super().submit(day, [b for b in bids if not any(b is x for x, _ in bad)], now)
        result.rejected.extend(bad)
        return result

    def clear(self, day: date, now) -> list[ReserveAward]:
        bids = self._pending.pop(day, [])
        awards = []
        for direction in ('pos', 'neg'):
            own = [b for b in bids if b.direction == direction]
            if not own:
                continue
            marginal = self._store.truth(f'{self._series_id}_marginal_{direction}', min(b.delivery_start for b in own),
                                         max(b.delivery_end for b in own))['value']
            for bid in own:
                if bid.delivery_start not in marginal.index:
                    self.lapsed.append((bid, 'auction not held for this product (no German result in data)'))
                    continue
                if bid.limit_price > float(marginal[bid.delivery_start]) + 1e-9:
                    continue                                              # above the marginal price: not awarded
                hours = (bid.delivery_end - bid.delivery_start) / pd.Timedelta(hours=1)
                awards.append(ReserveAward(self.name, bid.delivery_start, bid.delivery_end, bid.capacity_mw,
                                           bid.limit_price * hours, pd.Timestamp(now), direction))
        return awards

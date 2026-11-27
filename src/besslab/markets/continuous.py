"""Continuous intraday (IDC) execution against historical trades (spec §11.1 ContinuousExecutionModel).

Every `cadence` the strategy may place limit orders on the remaining quarter-hour products of the
day (delivery start >= now + lead). An order lives until the next decision or until trading closes
for its product (delivery start - close lead). It fills only against real trades executed after it
was placed (plus latency) at the limit price or better, and at most `participation` of that traded
volume. Fills are at the limit price and are booked at every simulation step for the trades up to
that step, so decisions in between (auction gates) see the position filled so far. The unfilled
rest expires. A decision never sees the trades it is matched against, and a trade cannot be
claimed twice by one order. All parameters are explicit modelling assumptions of the run.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import pandas as pd

from besslab.adapters.epex_trades import TradeTape
from besslab.core.time import QUARTER_HOUR, local_day_bounds
from besslab.markets.auction import AuctionProducts, Bid, Fill, SubmissionResult


@dataclass(frozen=True)
class ContinuousSettings:
    cadence_min: int = 120                # decision interval
    lead_min: int = 30                    # earliest tradeable delivery start after a decision
    close_lead_min: int = 30              # order books close this long before delivery (conservative for DE)
    lookback_min: int = 60                # price estimate: VWAP of trades in this window before now
    latency_s: int = 5                    # data/order latency
    participation: float = 0.1            # max share of the matching traded volume we can take
    slippage_eur_per_mwh: float = 1.0     # limit = VWAP + slippage (buy) / - slippage (sell)
    volume_increment_mw: float = 0.1


@dataclass
class Order:
    bid: Bid
    submitted_at: pd.Timestamp
    expires_at: pd.Timestamp
    matched_to: pd.Timestamp          # trades up to here are already matched
    fillable_mwh: float = 0.0         # participation x matching volume so far
    filled_steps: int = 0             # volume increments already booked


class ContinuousMarket:
    continuous = True

    def __init__(self, tape: TradeTape, settings: ContinuousSettings = ContinuousSettings(), name: str = 'idc'):
        self.name = name
        self.tape = tape
        self.settings = settings
        self._orders: list[Order] = []
        self.lapsed: list = []                      # interface parity with auctions (nothing lapses here)
        self.stats = dict(orders=0, filled_orders=0, ordered_mwh=0.0, filled_mwh=0.0)

    def decision_times(self, day: date) -> list[pd.Timestamp]:
        start, end = local_day_bounds(day)
        step = pd.Timedelta(minutes=self.settings.cadence_min)
        return list(pd.date_range(start, end - pd.Timedelta(minutes=self.settings.lead_min + 15), freq=step))

    def products(self, day: date, now: pd.Timestamp) -> AuctionProducts:
        s = self.settings
        # first product whose trading is still open (closes after now) and at least `lead` ahead
        first = (now + pd.Timedelta(minutes=max(s.lead_min, s.close_lead_min)) + pd.Timedelta(seconds=1)).ceil(QUARTER_HOUR)
        starts = pd.date_range(max(first, local_day_bounds(day)[0]), local_day_bounds(day)[1], freq=QUARTER_HOUR, inclusive='left')
        return AuctionProducts(self.name, day, starts, 15, now, now + pd.Timedelta(minutes=s.cadence_min), s.volume_increment_mw)

    def submit(self, day: date, bids: list[Bid], now) -> SubmissionResult:
        s, now = self.settings, pd.Timestamp(now)
        result = SubmissionResult()
        for bid in bids:
            steps = bid.quantity_mw / s.volume_increment_mw
            closes = bid.delivery_start - pd.Timedelta(minutes=s.close_lead_min)
            if bid.market != self.name:
                reason = f'bid for {bid.market} sent to {self.name}'
            elif now >= closes:
                reason = f'trading closed at {closes}'
            elif bid.delivery_end - bid.delivery_start != QUARTER_HOUR:
                reason = 'only quarter-hour products are modelled'
            elif bid.limit_price is None or not math.isfinite(bid.limit_price):
                reason = 'continuous orders need a limit price'
            elif not math.isclose(steps, round(steps), abs_tol=1e-6):
                reason = f'quantity not a multiple of {s.volume_increment_mw} MW'
            else:
                expiry = min(now + pd.Timedelta(minutes=s.cadence_min), closes)
                self._orders.append(Order(bid, now, expiry, now + pd.Timedelta(seconds=s.latency_s)))
                self.stats['orders'] += 1
                self.stats['ordered_mwh'] += abs(bid.quantity_mw) * 0.25
                result.accepted.append(bid)
                continue
            result.rejected.append((bid, reason))
        return result

    def process(self, now) -> list[Fill]:
        """Match live orders against the trades executed since the last call (up to `now` or their expiry);
        book the newly filled volume increments and drop expired or completely filled orders."""
        s, now = self.settings, pd.Timestamp(now)
        fills, live = [], []
        for order in self._orders:
            bid = order.bid
            until = min(now, order.expires_at)
            if until > order.matched_to:
                day = bid.delivery_start.tz_convert('Europe/Berlin').date()
                prices, volumes = self.tape.window(day, bid.delivery_start, order.matched_to, until)
                # sell: someone paid at least our limit; buy: someone sold at most at our limit
                ok = prices >= bid.limit_price if bid.quantity_mw > 0 else prices <= bid.limit_price
                order.fillable_mwh += s.participation * float(volumes[ok].sum())
                order.matched_to = until
                max_steps = round(abs(bid.quantity_mw) / s.volume_increment_mw)
                steps = min(max_steps, math.floor(order.fillable_mwh / 0.25 / s.volume_increment_mw + 1e-9))
                if steps > order.filled_steps:
                    quantity = math.copysign((steps - order.filled_steps) * s.volume_increment_mw, bid.quantity_mw)
                    fills.append(Fill(self.name, bid.delivery_start, bid.delivery_end, round(quantity, 6),
                                      float(bid.limit_price), until))
                    self.stats['filled_orders'] += order.filled_steps == 0
                    self.stats['filled_mwh'] += abs(quantity) * 0.25
                    order.filled_steps = steps
            if order.expires_at > now and order.filled_steps < round(abs(bid.quantity_mw) / s.volume_increment_mw):
                live.append(order)
        self._orders = live
        return fills


class ContinuousPriceForecast:
    """Causal price estimate for IDC: VWAP of trades already visible at decision time (last `lookback`,
    minus latency) per product, as buy price VWAP + slippage and sell price VWAP - slippage.
    Products without recent trades are not tradeable (NaN)."""
    uses_future_information = False

    def __init__(self, tape: TradeTape, settings: ContinuousSettings = ContinuousSettings()):
        self.tape = tape
        self.settings = settings

    def predict_bid_ask(self, view, targets: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
        s = self.settings
        days = sorted({t.tz_convert('Europe/Berlin').date() for t in targets})
        vwap = pd.concat([self.tape.observed_vwap(d, targets[[t.tz_convert('Europe/Berlin').date() == d for t in targets]],
                                                  view.now, pd.Timedelta(minutes=s.lookback_min), pd.Timedelta(seconds=s.latency_s))
                          for d in days]) if len(targets) else pd.Series(dtype=float)
        vwap = vwap.reindex(targets)
        return vwap + s.slippage_eur_per_mwh, vwap - s.slippage_eur_per_mwh

    def predict(self, view, targets: pd.DatetimeIndex) -> pd.Series:
        buy, sell = self.predict_bid_ask(view, targets)
        return (buy + sell) / 2


class ContinuousPriceTruth:
    """Diagnostic only: IDC prices known in advance. Per product, the VWAP of the trades that will execute while an
    order placed now can live (after the latency, until the next decision or the close of trading), as buy price
    VWAP + slippage and sell price VWAP - slippage; products without such trades are not tradeable (NaN)."""
    uses_future_information = True

    def __init__(self, tape: TradeTape, settings: ContinuousSettings = ContinuousSettings()):
        self.tape = tape
        self.settings = settings

    def predict_bid_ask(self, view, targets: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
        s, now = self.settings, view.now
        values = []
        for start in targets:
            closes = start - pd.Timedelta(minutes=s.close_lead_min)
            until = min(now + pd.Timedelta(minutes=s.cadence_min), closes)
            prices, volumes = self.tape.window(start.tz_convert('Europe/Berlin').date(), start,
                                               now + pd.Timedelta(seconds=s.latency_s), until)
            values.append(float(prices @ volumes / volumes.sum()) if until > now and volumes.sum() > 0 else float('nan'))
        vwap = pd.Series(values, index=targets, dtype=float)
        return vwap + s.slippage_eur_per_mwh, vwap - s.slippage_eur_per_mwh

    def predict(self, view, targets: pd.DatetimeIndex) -> pd.Series:
        buy, sell = self.predict_bid_ask(view, targets)
        return (buy + sell) / 2

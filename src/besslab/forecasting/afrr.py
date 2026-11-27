"""aFRR bidding inputs for the strategy, all causal (AsOfView only).

- AfrrEnergyRule: energy bid prices of a quarter hour = day-ahead price of that quarter hour +- margin
  (positive bid: sell at >= DA + m_pos, negative bid: buy at <= DA - m_neg). The DA price is published
  long before the aFRR energy gate (T-25 min), so the rule is causal.
- AfrrCapacityBidForecast: capacity bid price per block and direction, either a quantile of the German
  marginal prices of the same block over the last N published days, or a factor times the latest published
  marginal price (persistence); acceptance probability estimated consistently from the same history
  (pay-as-bid: expected value = bid x acceptance x hours).
- AfrrActivationForecast: for the energy rule, the share of time each direction was activated and the mean
  CBMP while activated, over the last N days whose prices are assumed known (day end + lag); activation either
  from the CBMP rule or from the German setpoint and merit order (same rule as the controller).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from besslab.adapters.afrr import AfrrSetpoint, CbmpSeries
from besslab.controllers.reserve import ramp_track
from besslab.core.time import BERLIN, QUARTER_HOUR, local_day_bounds
from besslab.data.store import AsOfView, DataUnavailable, SeriesStore
from besslab.forecasting.naive import to_quarter_hours


@dataclass(frozen=True)
class AfrrEnergyRule:
    reference_series: str
    pos_margin: float = 20.0
    neg_margin: float = 20.0

    def bids(self, view: AsOfView, start: pd.Timestamp) -> tuple[float, float]:
        ref = view.series(self.reference_series, start, start + QUARTER_HOUR)
        if ref.empty:
            return float('inf'), float('-inf')          # no reference price known: bids that are never activated
        price = float(ref['value'].iloc[-1])
        return price + self.pos_margin, price - self.neg_margin


CAPACITY_BID_RULES = ('quantile', 'persistence', 'forecast')


class AfrrCapacityBidForecast:
    """rule 'quantile': bid = quantile q of the block's marginal prices over the last `lookback_days` published
    days; acceptance = share of those days whose marginal price reached the bid.

    rule 'persistence': bid = factor x min(latest, cap_multiple x median of the last `cap_days` days) per block,
    where latest is the block's marginal price of the latest published day (at the gate D-1 08:45: delivery day
    D-1); the cap keeps a single price spike from being carried into the next day's bid (cap_multiple None:
    no cap). Acceptance = revenue-weighted share of the day pairs within the last `lookback_days` in which the
    same rule would have been accepted, pooled over the blocks: sum(bid x accepted) / sum(bid). A plain count
    overstates the expected value, because rejections cluster on high bids after spikes. With `factor_grid`,
    the factor is chosen each day from the grid as the one that would have earned most over those day pairs,
    falling back to `factor` with fewer than `min_pairs` pairs.

    Backtest 2025, 1 MW per direction, kEUR/MW/yr (pos / neg): 30 % quantile of 14 days 81 / 76; factor 0.7
    uncapped 92 / 92; factor 0.7, cap 1.5 x 14-day median 105 / about 101. The expected value from the
    revenue-weighted acceptance is within about 2 % of the realised revenue for the capped rule.

    rule 'forecast': bid = factor x the block's marginal price forecast of `price_forecasts[direction]`
    (forecasting.reserve.ReservePriceRegression); acceptance = revenue-weighted share of the last `lookback_days`
    days in which factor x the forecast made then would have been accepted. Until the forecast has its own
    history (regression fitted, `min_pairs` day pairs) the persistence rule applies. Backtest 2025 with factor
    0.7, kEUR/MW/yr (H1 / H2): pos 97 / 117, neg 112 / 103, against the persistence rule 95 / 114 and 103 / 98.
    """
    uses_future_information = False

    def __init__(self, series_id: str, quantile: float = 0.3, lookback_days: int = 14, rule: str = 'quantile',
                 factor: float = 0.7, factor_grid: list[float] | None = None, min_pairs: int = 7,
                 cap_multiple: float | None = 1.5, cap_days: int = 14, price_forecasts: dict | None = None):
        if rule not in CAPACITY_BID_RULES:
            raise ValueError(f'Unknown aFRR capacity bid rule {rule!r}; allowed: {CAPACITY_BID_RULES}')
        if rule == 'forecast' and not price_forecasts:
            raise ValueError("aFRR capacity bid rule 'forecast' needs price_forecasts for 'pos' and 'neg'")
        self.series_id, self.quantile, self.lookback_days = series_id, quantile, lookback_days
        self.rule, self.factor, self.min_pairs = rule, factor, min_pairs
        self.factor_grid = None if factor_grid is None else np.asarray(sorted(factor_grid), dtype=float)
        self.cap_multiple, self.cap_days = cap_multiple, cap_days
        self.price_forecasts = price_forecasts or {}
        self.last_factor: dict[str, float] = {}
        self.last_source: dict[str, str] = {}

    def bids(self, view: AsOfView, products) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """{direction: (bid price EUR/MW/h per block, acceptance probability per block)}; NaN = no history."""
        out = {}
        slots = products.starts.tz_convert(BERLIN).hour
        for direction in ('pos', 'neg'):
            if self.rule == 'forecast':
                found = self._from_forecast(view, products, direction)
                self.last_source[direction] = 'forecast' if found is not None else 'persistence'
                if found is not None:
                    out[direction] = found
                    continue
            days = self.lookback_days + (self.cap_days if self.rule in ('persistence', 'forecast') else 0)
            hist = view.series(f'{self.series_id}_marginal_{direction}', view.now - pd.Timedelta(days=days + 3), view.now + pd.Timedelta(days=3))
            if self.rule == 'forecast':
                out[direction] = self._persistence(hist, slots, direction)
                continue
            if self.rule == 'persistence':
                out[direction] = self._persistence(hist, slots, direction)
                continue
            price, accept = np.full(len(slots), np.nan), np.zeros(len(slots))
            if not hist.empty:
                local = hist.index.tz_convert(BERLIN)
                for b, slot in enumerate(slots):
                    values = hist['value'][local.hour == slot].iloc[-self.lookback_days:].to_numpy()
                    if len(values):
                        price[b] = float(np.quantile(values, self.quantile))
                        accept[b] = float(np.mean(values >= price[b] - 1e-9))
            out[direction] = (price, accept)
        return out

    def _from_forecast(self, view: AsOfView, products, direction: str) -> tuple[np.ndarray, np.ndarray] | None:
        """factor x forecast per block with revenue-weighted acceptance of the same rule on past days, or None
        while the forecast has no own history yet."""
        from besslab.forecasting.reserve import BLOCK_HOURS
        fc = self.price_forecasts[direction]
        day = products.day
        price = fc.predict_blocks(view, day)
        if fc.last_source != 'regression':
            return None
        past = fc._history(view, day - timedelta(days=self.lookback_days), day - timedelta(days=1))
        bids, real = [], []
        for d in past.index:
            truth = past.loc[d].to_numpy(dtype=float)
            if not np.isfinite(truth).any():
                continue
            earlier, source = fc.forecast_for(view, d)
            if source != 'regression':
                continue
            bids.append(self.factor * earlier), real.append(truth)
        if len(bids) < self.min_pairs:
            return None
        bids, real = np.concatenate(bids), np.concatenate(real)
        ok = np.isfinite(bids) & np.isfinite(real)
        share = float(np.sum(np.where(bids[ok] <= real[ok] + 1e-9, bids[ok], 0.0)) / np.sum(bids[ok])) if np.sum(bids[ok]) > 0 else 0.0
        slots = products.starts.tz_convert(BERLIN).hour
        index = [BLOCK_HOURS.index(s) if s in BLOCK_HOURS else None for s in slots]
        bid = np.array([self.factor * price[i] if i is not None else np.nan for i in index])
        return bid, np.where(np.isfinite(bid), share, 0.0)

    def _persistence(self, hist: pd.DataFrame, slots, direction: str) -> tuple[np.ndarray, np.ndarray]:
        price, accept = np.full(len(slots), np.nan), np.zeros(len(slots))
        if hist.empty:
            return price, accept
        local = hist.index.tz_convert(BERLIN)
        table = pd.DataFrame({'day': local.date, 'hour': local.hour, 'value': hist['value'].to_numpy(dtype=float)}) \
            .pivot_table(index='day', columns='hour', values='value', aggfunc='last')
        table.index = pd.DatetimeIndex(table.index)
        table = table.reindex(pd.date_range(table.index.min(), table.index.max(), freq='D'))   # gaps stay NaN
        table = table[[s for s in sorted(set(slots)) if s in table.columns]]
        # bid base of each past day from the days before it (calendar predecessor, cap over the preceding days)
        base = table.shift(1)
        if self.cap_multiple is not None:
            base = np.minimum(base, self.cap_multiple * table.rolling(self.cap_days, min_periods=1).median().shift(1))
        prev, cur = base.to_numpy()[-self.lookback_days:], table.to_numpy()[-self.lookback_days:]
        pair = ~np.isnan(prev) & ~np.isnan(cur)
        prev, cur = prev[pair], cur[pair]
        factor = self.factor
        if self.factor_grid is not None and len(prev) >= self.min_pairs:
            revenue = [np.sum(np.where(f * prev <= cur + 1e-9, f * prev, 0.0)) for f in self.factor_grid]
            factor = float(self.factor_grid[int(np.argmax(revenue))])
        self.last_factor[direction] = factor
        share = float(np.sum(np.where(factor * prev <= cur + 1e-9, prev, 0.0)) / np.sum(prev)) if np.sum(prev) > 0 else 0.0
        target = {}
        for slot in table.columns:
            known = table[slot].dropna()
            if len(known):                              # latest published value of the block, capped like the history
                cap = self.cap_multiple * float(table[slot].iloc[-self.cap_days:].median()) if self.cap_multiple is not None else np.inf
                target[slot] = min(float(known.iloc[-1]), cap)
        for b, slot in enumerate(slots):
            if slot in target:
                price[b], accept[b] = factor * target[slot], share
        return price, accept


class AfrrCapacityTruth:
    """Diagnostic only: bids exactly the realised German marginal price (`price='marginal'`) or the realised average
    price of accepted bids (`'average'`, the price basis of the Battery Revenue Index). Both are always accepted,
    because the average never exceeds the marginal price."""
    uses_future_information = True

    def __init__(self, store: SeriesStore, series_id: str, price: str = 'marginal'):
        if price not in ('marginal', 'average'):
            raise ValueError(f"AfrrCapacityTruth price must be 'marginal' or 'average', not {price!r}")
        self.store, self.series_id, self.price = store, series_id, price

    def bids(self, view: AsOfView, products) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out = {}
        for direction in ('pos', 'neg'):
            truth = self.store.truth(f'{self.series_id}_{self.price}_{direction}', products.starts[0], products.end)['value']
            price = truth.reindex(products.starts).to_numpy(dtype=float)
            out[direction] = (price, np.where(np.isnan(price), 0.0, 1.0))
        return out


class AfrrAcceptanceOracle:
    """Diagnostic only: keeps the causal bid of `causal` but lowers it to the realised German marginal price where it
    would have been rejected, so every bid is awarded at min(own bid, marginal price). It separates the value of never
    being rejected (volume) from the value of knowing the price level (AfrrCapacityTruth)."""
    uses_future_information = True
    price = 'own bid capped at the marginal'

    def __init__(self, causal, store: SeriesStore, series_id: str):
        self.causal, self.store, self.series_id = causal, store, series_id

    def bids(self, view: AsOfView, products) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        own = self.causal.bids(view, products)
        out = {}
        for direction in ('pos', 'neg'):
            truth = self.store.truth(f'{self.series_id}_marginal_{direction}', products.starts[0], products.end)['value']
            marginal = truth.reindex(products.starts).to_numpy(dtype=float)
            bid = own[direction][0]
            price = np.where(np.isnan(bid), np.nan, np.fmin(bid, marginal))
            price = np.where(np.isnan(marginal), np.nan, price)          # no result for the block: no award
            out[direction] = (price, np.where(np.isnan(price), 0.0, 1.0))
        return out


class AfrrActivationForecast:
    uses_future_information = False

    def __init__(self, cbmp: CbmpSeries, rule: AfrrEnergyRule, lookback_days: int = 7,
                 availability_lag: pd.Timedelta = pd.Timedelta(days=1), prior: tuple[float, float, float, float] = (0.2, 0.2, 100.0, 60.0),
                 full_activation_s: float = 0.0, setpoint: AfrrSetpoint | None = None):
        """full_activation_s > 0: the activation share and price are taken over the ramped setpoint (as the
        controller requests it), so the forecast matches the delivered energy. setpoint: activation of past days from
        the German setpoint and merit order (as the controller with the setpoint rule), per 1 MW bid; the setpoint and
        the bid list are assumed known `availability_lag` after the day's end, like the CBMP."""
        self.cbmp, self.rule, self.lookback_days, self.lag, self.prior = cbmp, rule, lookback_days, availability_lag, prior
        self.full_activation_s, self.setpoint = full_activation_s, setpoint
        self._days: dict[date, tuple[float, float, float, float, float]] = {}

    def _setpoint_activation(self, qh: pd.DatetimeIndex, da: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Per-second activation share of 1 MW bids at DA +- margin from the setpoint rule; None without data."""
        n = int(QUARTER_HOUR.total_seconds())
        parts = [self.setpoint.activation(t, t, n, p + self.rule.pos_margin, p - self.rule.neg_margin, 1.0, 1.0)
                 for t, p in zip(qh, da)]
        if np.isnan(self.setpoint.levels(qh[0], len(qh) * n)[0]).all():
            return None
        return np.concatenate([u for u, _ in parts]), np.concatenate([d for _, d in parts])

    def _day(self, view: AsOfView, day: date) -> tuple[float, float, float, float, float] | None:
        if day in self._days:
            return self._days[day]
        start, end = local_day_bounds(day)
        ref = to_quarter_hours(view.series(self.rule.reference_series, start, end))
        qh = pd.date_range(start, end, freq=QUARTER_HOUR, inclusive='left')
        ref = ref.reindex(qh)
        if ref.isna().any():
            return None
        cycles_per_qh = int(QUARTER_HOUR.total_seconds()) // self.cbmp.cycle_s
        cyc = self.cbmp.cycles(start, len(qh) * cycles_per_qh).astype(float)
        if np.isnan(cyc).all():
            return None
        if self.setpoint is not None:                 # 1-s grid: activation from the setpoint, CBMP repeated per second
            act = self._setpoint_activation(qh, ref.to_numpy())
            if act is None:
                return None
            up_act, dn_act = act
            cyc = np.repeat(cyc, self.cbmp.cycle_s, axis=1)
        else:
            da = np.repeat(ref.to_numpy(), cycles_per_qh)
            with np.errstate(invalid='ignore'):
                up_act = (~np.isnan(cyc[0]) & (cyc[0] >= da + self.rule.pos_margin)).astype(float)
                dn_act = (~np.isnan(cyc[1]) & (cyc[1] <= da - self.rule.neg_margin)).astype(float)
        if self.full_activation_s > 0:           # per unit of capacity, ramped like the controller's setpoint
            step_s = 1 if self.setpoint is not None else self.cbmp.cycle_s
            rate = step_s / self.full_activation_s
            up_act, dn_act = ramp_track(up_act, rate), ramp_track(dn_act, rate)
        up_p = pd.Series(cyc[0]).ffill().fillna(0.0).to_numpy()
        dn_p = pd.Series(cyc[1]).ffill().fillna(0.0).to_numpy()
        stats = (float(up_act.mean()), float(dn_act.mean()), float(np.sum(up_act * up_p)), float(np.sum(dn_act * dn_p)), float(len(up_act)))
        self._days[day] = stats
        return stats

    def stats(self, view: AsOfView) -> dict:
        """k_pos, k_neg: expected share of time activated; price_up, price_dn: mean CBMP while activated."""
        now = view.now
        last = (now - self.lag).tz_convert(BERLIN).date()
        days, d = [], last
        while len(days) < self.lookback_days and (last - d).days < self.lookback_days + 7:
            if local_day_bounds(d)[1] + self.lag <= now:
                try:
                    s = self._day(view, d)
                except DataUnavailable:
                    s = None
                if s is not None:
                    days.append(s)
            d = date.fromordinal(d.toordinal() - 1)
        if not days:
            k_pos, k_neg, p_up, p_dn = self.prior
            return dict(k_pos=k_pos, k_neg=k_neg, price_up=p_up, price_dn=p_dn, source='prior')
        n = sum(s[4] for s in days)
        k_pos = sum(s[0] * s[4] for s in days) / n
        k_neg = sum(s[1] * s[4] for s in days) / n
        up_cycles, dn_cycles = k_pos * n, k_neg * n
        return dict(k_pos=k_pos, k_neg=k_neg,
                    price_up=sum(s[2] for s in days) / up_cycles if up_cycles else self.prior[2],
                    price_dn=sum(s[3] for s in days) / dn_cycles if dn_cycles else self.prior[3], source='history')


# ---------------------------------------------------------------------------------------------------------------
# Diagnostic aFRR energy foresight (waterfall step "aFRR energy known"): realised activation and CBMP


HOLD_LOOKBACK_S = 3600


def held_cbmp(cbmp: CbmpSeries, start: pd.Timestamp, seconds: int) -> tuple[np.ndarray, np.ndarray]:
    """Up and down CBMP per second of [start, start + seconds) with the last published price held across gaps (as the
    controller pays), looking back up to an hour before `start`; NaN where no price was published in that hour."""
    up, dn = (pd.Series(np.asarray(x, dtype=float)).ffill().to_numpy()[-seconds:]
              for x in cbmp.window(start - pd.Timedelta(seconds=HOLD_LOOKBACK_S), seconds + HOLD_LOOKBACK_S))
    return up, dn


class AfrrActivationTruth:
    """Diagnostic only: the realised counterpart of AfrrActivationForecast, per quarter hour of the horizon instead of
    one mean over past days. `profile(view, qh)` gives the share of time a 1 MW bid at the energy rule (day-ahead
    price +- margin) is activated and the mean CBMP while activated, from the realised setpoint, merit order and CBMP
    of each quarter hour (CBMP rule without a setpoint)."""
    uses_future_information = True

    def __init__(self, cbmp: CbmpSeries, rule: AfrrEnergyRule, store: SeriesStore, full_activation_s: float = 0.0,
                 setpoint: AfrrSetpoint | None = None):
        self.cbmp, self.rule, self.store = cbmp, rule, store
        self.full_activation_s, self.setpoint = full_activation_s, setpoint
        self._qh: dict[pd.Timestamp, tuple[float, float, float, float]] = {}

    def _one(self, start: pd.Timestamp, da: float) -> tuple[float, float, float, float]:
        if start in self._qh:
            return self._qh[start]
        n = int(QUARTER_HOUR.total_seconds())
        up_p, dn_p = (np.asarray(x, dtype=float) for x in self.cbmp.window(start, n))
        if not np.isfinite(da) or (np.isnan(up_p).all() and np.isnan(dn_p).all()):
            value = (0.0, 0.0, 0.0, 0.0)
        else:
            if self.setpoint is not None:
                up, dn = self.setpoint.activation(start, start, n, da + self.rule.pos_margin, da - self.rule.neg_margin, 1.0, 1.0)
            else:
                with np.errstate(invalid='ignore'):
                    up = (~np.isnan(up_p) & (up_p >= da + self.rule.pos_margin)).astype(float)
                    dn = (~np.isnan(dn_p) & (dn_p <= da - self.rule.neg_margin)).astype(float)
            if self.full_activation_s > 0:
                rate = 1.0 / self.full_activation_s
                up, dn = ramp_track(up, rate), ramp_track(dn, rate)
            up_p, dn_p = (np.nan_to_num(x) for x in held_cbmp(self.cbmp, start, n))
            su, sd = float(up.sum()), float(dn.sum())
            value = (su / n, sd / n, float(up @ up_p) / su if su else 0.0, float(dn @ dn_p) / sd if sd else 0.0)
        self._qh[start] = value
        if len(self._qh) > 2000:                    # keep the cache to about the last three weeks of decisions
            for key in list(self._qh)[:500]:
                del self._qh[key]
        return value

    def profile(self, view: AsOfView, qh: pd.DatetimeIndex) -> dict:
        da = to_quarter_hours(self.store.truth(self.rule.reference_series, qh[0], qh[-1] + QUARTER_HOUR)).reindex(qh)
        rows = np.array([self._one(t, float(p)) for t, p in zip(qh, da.to_numpy(dtype=float))]).reshape(len(qh), 4)
        return dict(k_pos=rows[:, 0], k_neg=rows[:, 1], price_up=rows[:, 2], price_dn=rows[:, 3], source='truth')


class AfrrEnergyBidOracle:
    """Diagnostic only: energy bids at the gate with the quarter hour's realised German setpoint, merit order and CBMP
    known. Given the marginal cost of delivery from the plan (cost_pos: least price at which delivering 1 MWh up pays,
    cost_neg: most we would pay for 1 MWh taken down), it chooses the position in the merit order that maximises the
    realised margin sum_s act_s(position) x (CBMP_s - cost) (down: cost - CBMP_s), or no activation (bid at the cap)
    when no position earns anything. Activation and pay follow the setpoint rule of the controller (CBMP held across
    gaps). Without a setpoint (CBMP activation rule) the cost bid is already optimal and is returned unchanged."""
    uses_future_information = True
    max_candidates = 64

    def __init__(self, setpoint: AfrrSetpoint | None, cbmp: CbmpSeries, cap_eur_per_mwh: float):
        self.setpoint, self.cbmp, self.cap = setpoint, cbmp, cap_eur_per_mwh

    def _best_key(self, start, direction: str, level: np.ndarray, price_margin: np.ndarray, mw: float) -> float | None:
        """Merit-order key (price paid to the provider) of the best position, None for no activation."""
        keys, cum, off = self.setpoint.merit.books[direction]
        q = int((pd.Timestamp(start) - self.setpoint.merit.t0).total_seconds()) // 900
        if q < 0 or q + 1 >= len(off) or off[q + 1] == off[q] or mw <= 0:
            return None
        a, b = int(off[q]), int(off[q + 1])
        k = np.asarray(keys[a:b], dtype=float)
        c = np.asarray(cum[a:b], dtype=float)
        first = np.unique(k, return_index=True)[1]                 # first bid of each distinct price
        ahead = np.where(first > 0, c[first - 1], 0.0)            # MW strictly better than that price
        cand_keys = np.append(k[first], k[-1] + 0.01)             # ... and a bid behind the whole list
        cand_ahead = np.append(ahead, c[-1])
        useful = cand_ahead < np.nanmax(level, initial=0.0)
        if not useful.any():
            return None
        cand_keys, cand_ahead = cand_keys[useful], cand_ahead[useful]
        if len(cand_keys) > self.max_candidates:
            pick = np.unique(np.linspace(0, len(cand_keys) - 1, self.max_candidates).round().astype(int))
            cand_keys, cand_ahead = cand_keys[pick], cand_ahead[pick]
        act = np.clip(level[None, :] - cand_ahead[:, None], 0.0, mw)
        margin = act @ price_margin
        best = int(np.argmax(margin))
        return float(cand_keys[best]) if margin[best] > 0 else None

    def bids(self, start: pd.Timestamp, cost_pos: float, cost_neg: float, mw_pos: float, mw_neg: float,
             delay_s: float = 0.0) -> tuple[float, float]:
        if self.setpoint is None:
            return cost_pos, cost_neg
        n = int(QUARTER_HOUR.total_seconds())
        level_start = start - pd.Timedelta(seconds=delay_s)
        lv_pos, lv_neg = (np.nan_to_num(x) for x in self.setpoint.levels(level_start, n))
        up_p, dn_p = held_cbmp(self.cbmp, level_start, n)
        m_up = np.nan_to_num(up_p - cost_pos) if np.isfinite(cost_pos) else np.zeros(n)
        m_dn = np.nan_to_num(cost_neg - dn_p) if np.isfinite(cost_neg) else np.zeros(n)
        key_up = self._best_key(start, 'pos', lv_pos, m_up, mw_pos)
        key_dn = self._best_key(start, 'neg', lv_neg, m_dn, mw_neg)
        pos = key_up if key_up is not None else self.cap
        neg = -key_dn if key_dn is not None else -self.cap           # negative key = minus the price we pay
        return pos, neg

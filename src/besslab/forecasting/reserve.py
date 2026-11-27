"""Joint rule for the reserve capacity prices (FCR, aFRR positive / negative) per 4-hour block, causal.

All targets share one set of daily features, built once per delivery day at a fixed time before the FCR gate
(D-1 07:45 local) from what is published then:

    re_share[d, b]  wind + solar day-ahead forecast / load forecast of the same quarter hour one week earlier,
                    mean over block b (the load forecast of d itself is published only at d-1 10:00)
    spread_fc[d]    max - min of the day-ahead price forecast of d made at that time

and each target is a median regression in logs, refitted on every call over the last `lookback_days` days:

    log(1 + y[d, b]) = a + b1 log(1 + y[d-1, b]) + b2 re_share[d, b] + b3 spread_fc[d] + block constant

The structure is fixed; only the coefficients come from past days. Logs and the median keep single price
spikes from dominating the fit. Backtest 2025 (forecast at the FCR gate, mean absolute error per block against
the previous day's value): FCR 14.5 vs 16.1 (H1), 9.8 vs 11.1 (H2); aFRR negative 12.8 vs 21.0 / 7.7 vs 11.3;
aFRR positive 9.7 vs 15.2 / 15.2 vs 22.9. With fewer than `min_days` usable days the previous day's value is
returned (`last_source` says which).
"""
from __future__ import annotations

from datetime import date, time, timedelta

import numpy as np
import pandas as pd

from besslab.core.time import BERLIN, QUARTER_HOUR, local_day_bounds, local_time
from besslab.data.store import AsOfView, DataUnavailable
from besslab.forecasting.naive import to_quarter_hours

BLOCK_HOURS = (0, 4, 8, 12, 16, 20)
GENERATION = ('solar', 'wind_onshore', 'wind_offshore')


class ReserveFeatures:
    """Daily features shared by all reserve price targets, cached per delivery day (each built with the view
    at that day's feature time, so a past day's features are exactly what was known before its FCR gate)."""

    def __init__(self, day_ahead_forecast, load_id: str, wind_solar_id: str, at_local: time = time(7, 45)):
        self.day_ahead_forecast, self.load_id, self.wind_solar_id, self.at_local = day_ahead_forecast, load_id, wind_solar_id, at_local
        self._cache: dict[date, tuple[np.ndarray, float] | None] = {}

    def time_for(self, day: date) -> pd.Timestamp:
        return local_time(day, self.at_local, -1)

    def get(self, view: AsOfView, day: date) -> tuple[np.ndarray, float] | None:
        """(re_share per block, spread_fc) of `day`, or None if not computable; needs view.now >= feature time."""
        if day in self._cache:
            return self._cache[day]
        when = self.time_for(day)
        if when > view.now:
            raise ValueError(f'features of {day} are fixed at {when}, after now ({view.now})')
        past = view.earlier(when)
        start, end = local_day_bounds(day)
        qh = pd.date_range(start, end, freq=QUARTER_HOUR, inclusive='left')
        try:
            spread = float(np.ptp(self.day_ahead_forecast.predict(past, qh).to_numpy(dtype=float)))
            gen = sum(to_quarter_hours(past.series(f'{self.wind_solar_id}_{g}', start, end)).reindex(qh) for g in GENERATION)
            load = to_quarter_hours(past.series(self.load_id, start - timedelta(days=7), end - timedelta(days=7)))
            load.index = load.index + pd.Timedelta(days=7)
            share = (gen / load.reindex(qh)).to_numpy(dtype=float)
        except DataUnavailable:
            self._cache[day] = None
            return None
        hours = qh.tz_convert(BERLIN).hour
        blocks = np.array([np.nanmean(share[(hours >= h) & (hours < h + 4)]) if np.isfinite(share[(hours >= h) & (hours < h + 4)]).any()
                           else np.nan for h in BLOCK_HOURS])
        value = (blocks, spread) if np.isfinite(blocks).all() and np.isfinite(spread) else None
        self._cache[day] = value
        return value


def _median_regression(X: np.ndarray, y: np.ndarray, iterations: int = 30) -> np.ndarray:
    """Least absolute deviations by iteratively reweighted least squares."""
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    for _ in range(iterations):
        w = np.sqrt(1.0 / np.maximum(np.abs(y - X @ coef), 1e-3))
        coef, *_ = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)
    return coef


class ReservePriceRegression:
    name = 'reserve_price_regression'
    uses_future_information = False

    def __init__(self, series_id: str, features: ReserveFeatures, lookback_days: int = 28, min_days: int = 14):
        self.series_id, self.features, self.lookback_days, self.min_days = series_id, features, lookback_days, min_days
        self.last_source = None
        self._forecasts: dict[date, tuple[np.ndarray, str]] = {}

    def _history(self, view: AsOfView, first: date, last: date) -> pd.DataFrame:
        """Published block values of days first..last (local day x block start hour), NaN where unknown."""
        start, end = local_day_bounds(first)[0], local_day_bounds(last)[1]
        rec = view.series(self.series_id, start, end)
        days = [first + timedelta(days=k) for k in range((last - first).days + 1)]
        if rec.empty:
            return pd.DataFrame(np.nan, index=days, columns=list(BLOCK_HOURS))
        local = rec.index.tz_convert(BERLIN)
        table = pd.DataFrame({'day': local.date, 'hour': local.hour, 'v': rec['value'].to_numpy(dtype=float)}) \
            .pivot_table(index='day', columns='hour', values='v', aggfunc='last')
        return table.reindex(index=days, columns=list(BLOCK_HOURS))

    @staticmethod
    def _row(prev: float, share: float, spread: float, block: int) -> list[float]:
        return [1.0, np.log1p(max(prev, 0.0)), share, spread] + [1.0 if k == block else 0.0 for k in range(1, len(BLOCK_HOURS))]

    def predict_blocks(self, view: AsOfView, day: date) -> np.ndarray:
        """Price per block of `day` (in BLOCK_HOURS order) as known at view.now."""
        # training days day-lookback .. day-1, each with its previous day as the lagged value
        hist = self._history(view, day - timedelta(days=self.lookback_days + 1), day - timedelta(days=1))
        prev = hist.iloc[-1].to_numpy(dtype=float)
        target = self.features.get(view, day) if view.now >= self.features.time_for(day) else None
        rows, ys = [], []
        for k in range(1, len(hist)):
            d = hist.index[k]
            feats = self.features.get(view, d)
            if feats is None:
                continue
            for b in range(len(BLOCK_HOURS)):
                p, v = hist.iat[k - 1, b], hist.iat[k, b]
                if np.isfinite(p) and np.isfinite(v):
                    rows.append(self._row(p, feats[0][b], feats[1], b))
                    ys.append(np.log1p(max(v, 0.0)))
        if target is None or len(rows) < self.min_days * len(BLOCK_HOURS) or not np.isfinite(prev).all():
            self.last_source = 'previous_day'
            return prev
        coef = _median_regression(np.array(rows), np.array(ys))
        self.last_source = 'regression'
        return np.expm1(np.array([self._row(prev[b], target[0][b], target[1], b) for b in range(len(BLOCK_HOURS))]) @ coef)

    def forecast_for(self, view: AsOfView, day: date) -> tuple[np.ndarray, str]:
        """(forecast, source) of `day` as made at its feature time (cached): to judge the rule on past days."""
        if day not in self._forecasts:
            values = self.predict_blocks(view.earlier(self.features.time_for(day)), day)
            self._forecasts[day] = (values, self.last_source)
        return self._forecasts[day]

    def predict(self, view: AsOfView, targets: pd.DatetimeIndex) -> pd.Series:
        """Per quarter hour (the block's price), for the MILP's block-wise use."""
        local = targets.tz_convert(BERLIN)
        out = pd.Series(np.nan, index=targets)
        for day in sorted(set(local.date)):
            if view.now < self.features.time_for(day):
                raise DataUnavailable(f'{self.series_id}: forecast of {day} is fixed at {self.features.time_for(day)}')
            values = self.predict_blocks(view, day)
            mask = local.date == day
            block = np.searchsorted(BLOCK_HOURS, local[mask].hour, side='right') - 1
            out[mask] = values[block]
        if out.isna().any():
            raise DataUnavailable(f'{self.series_id}: no forecast for some blocks')
        return out

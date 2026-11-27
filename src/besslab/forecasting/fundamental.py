"""Causal price forecast from the residual load (load - wind - solar) forecast.

ResidualLoadRegressionForecast: least squares of the price on residual load, residual load squared and the
local hour of day, fitted on the last N local days whose prices and forecasts are known at decision time:

    price(t) = a + b * RL(t) + c * RL(t)^2 + d_hour(t),   RL in GW from the day-ahead forecasts

Only forecast values available at `now` are used (AsOfView), for the fit and for the targets. Where the
target's residual load is not yet known (e.g. wind/solar not published) or fewer than `min_days` training days
exist, it falls back to the same-slot mean; `last_source` tells which was used. Backtest (Jan-Sep 2025, hourly
day-ahead, forecast at D-1 11:45): mean absolute error 15.8 EUR/MWh against 25.7 for the 7-day same-slot mean.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from besslab.core.time import BERLIN
from besslab.data.store import AsOfView, DataUnavailable
from besslab.forecasting.naive import SameSlotMeanForecast, to_quarter_hours

GENERATION = ('solar', 'wind_onshore', 'wind_offshore')


class ResidualLoadRegressionForecast:
    name = 'residual_load_regression'
    uses_future_information = False

    def __init__(self, series_id: str, load_id: str, wind_solar_id: str, lookback_days: int = 28, min_days: int = 14,
                 fallback_days: int = 7):
        self.series_id, self.load_id, self.wind_solar_id = series_id, load_id, wind_solar_id
        self.lookback_days, self.min_days = lookback_days, min_days
        self.fallback = SameSlotMeanForecast(series_id, fallback_days)
        self.last_source = None

    def residual_load(self, view: AsOfView, start, end) -> pd.Series:
        """Residual load forecast in GW per quarter hour, as known at view.now (NaN where any part is missing).
        Where the load forecast of an interval is not yet published (before D-1 10:00, e.g. at the capacity
        gates), the published load forecast of the same slot one week earlier stands in (weekly pattern)."""
        load = to_quarter_hours(view.series(self.load_id, start - pd.Timedelta(days=7), end))
        week_ago = load.copy()
        week_ago.index = week_ago.index + pd.Timedelta(days=7)
        total = load.combine_first(week_ago)
        for g in GENERATION:
            total = total.sub(to_quarter_hours(view.series(f'{self.wind_solar_id}_{g}', start, end)), fill_value=np.nan)
        return total / 1000.0

    @staticmethod
    def _design(rl: np.ndarray, hours: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(rl)), rl, rl ** 2] + [(hours == h).astype(float) for h in range(1, 24)])

    def predict(self, view: AsOfView, targets: pd.DatetimeIndex) -> pd.Series:
        start = view.now - pd.Timedelta(days=self.lookback_days + 3)
        end = targets.max() + pd.Timedelta(minutes=15)
        try:
            rl = self.residual_load(view, start, end)
            prices = to_quarter_hours(view.series(self.series_id, start, view.now + pd.Timedelta(days=3)))
        except DataUnavailable:
            rl = prices = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz='UTC'))
        rl_target = rl.reindex(targets)
        train = pd.concat([prices.rename('p'), rl.rename('rl')], axis=1, sort=True).dropna()
        local = train.index.tz_convert(BERLIN)
        days = sorted(set(local.date))[-self.lookback_days:]
        train = train[pd.Index(local.date).isin(days)]
        if len(days) < self.min_days or rl_target.isna().any():
            self.last_source = 'fallback_same_slot_mean'
            return self.fallback.predict(view, targets)
        hours = train.index.tz_convert(BERLIN).hour.to_numpy()
        coef, *_ = np.linalg.lstsq(self._design(train['rl'].to_numpy(), hours), train['p'].to_numpy(), rcond=None)
        target_hours = targets.tz_convert(BERLIN).hour.to_numpy()
        self.last_source = 'residual_load_regression'
        return pd.Series(self._design(rl_target.to_numpy(), target_hours) @ coef, index=targets)

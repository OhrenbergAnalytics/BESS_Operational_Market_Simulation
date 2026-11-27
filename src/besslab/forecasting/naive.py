"""Causal price forecasts that read only through the AsOfView.

SameSlotMeanForecast: mean price of the same local wall-clock quarter hour over the last N local
days with data. Hourly products are spread over their four quarter hours; the forecast is always
returned at 15-minute resolution. TruthForecast is the diagnostic perfect-foresight input.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from besslab.core.time import BERLIN, QUARTER_HOUR
from besslab.data.store import AsOfView, DataUnavailable, SeriesStore


def to_quarter_hours(frame: pd.DataFrame) -> pd.Series:
    """Interval records (index valid_from, column valid_to/value) -> value per quarter-hour start. Empty input
    gives an empty series that still has a UTC time index, so callers can shift and align it."""
    if frame.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz='UTC'))
    if ((frame['valid_to'] - frame.index) == QUARTER_HOUR).all():      # already quarter hours: no expansion needed
        return frame['value'].astype(float).sort_index().rename(None)
    parts = [pd.Series(row.value, index=pd.date_range(start, row.valid_to, freq=QUARTER_HOUR, inclusive='left'))
             for start, row in frame.iterrows()]
    return pd.concat(parts).sort_index()


class SameSlotMeanForecast:
    name = 'same_slot_mean'
    uses_future_information = False

    def __init__(self, series_id: str, lookback_days: int = 7):
        self.series_id = series_id
        self.lookback_days = lookback_days

    def predict(self, view: AsOfView, targets: pd.DatetimeIndex) -> pd.Series:
        history = to_quarter_hours(view.series(self.series_id, view.now - pd.Timedelta(days=self.lookback_days + 3),
                                               view.now + pd.Timedelta(days=3)))
        if history.empty:
            raise DataUnavailable(f'No {self.series_id} values available at {view.now}')
        local = history.index.tz_convert(BERLIN)
        days = sorted(set(local.date))[-self.lookback_days:]
        keep = pd.Index(local.date).isin(days)
        slot_mean = history[keep].groupby(local[keep].strftime('%H:%M')).mean()
        target_slots = targets.tz_convert(BERLIN).strftime('%H:%M')
        forecast = pd.Series(slot_mean.reindex(target_slots).to_numpy(), index=targets)
        if forecast.isna().any():
            raise DataUnavailable(f'No history for slots {sorted(set(target_slots[forecast.isna()]))}')
        return forecast


class SpreadToReferenceForecast:
    """Forecast of a later auction from an earlier one that is already published at decision time:

        forecast(t) = reference(t) + mean over the last N days of (target - reference) in the same
                      local quarter-hour slot

    References are tried in order per quarter hour (e.g. IDA2 <- IDA1, else day-ahead). This carries
    the known level and the typical intra-hour shape of 15-minute auctions over hourly products.
    Where no reference value is known yet (e.g. at the capacity gates, before the day-ahead result), the
    `reference_forecast` of the last reference stands in for it (same spread); without one, or where that
    fails too, SameSlotMeanForecast.
    """
    name = 'spread_to_reference'
    uses_future_information = False

    def __init__(self, series_id: str, reference_ids: list[str], lookback_days: int = 7, reference_forecast=None):
        self.series_id = series_id
        self.reference_ids = reference_ids
        self.lookback_days = lookback_days
        self.reference_forecast = reference_forecast
        self.fallback = SameSlotMeanForecast(series_id, lookback_days)

    def _spread(self, view: AsOfView, ref_id: str, start, end, target_hist: pd.Series):
        """(known reference values, mean target - reference per local quarter-hour slot) or None."""
        try:
            ref = to_quarter_hours(view.series(ref_id, start, end))
        except DataUnavailable:
            return None
        if ref.empty or target_hist.empty:
            return None
        both = pd.concat([target_hist.rename('t'), ref.rename('r')], axis=1, sort=True).dropna()
        local = both.index.tz_convert(BERLIN)
        days = sorted(set(local.date))[-self.lookback_days:]
        keep = pd.Index(local.date).isin(days)
        return ref, (both['t'] - both['r'])[keep].groupby(local[keep].strftime('%H:%M')).mean()

    def predict(self, view: AsOfView, targets: pd.DatetimeIndex) -> pd.Series:
        start = view.now - pd.Timedelta(days=self.lookback_days + 3)
        end = max(targets.max() + QUARTER_HOUR, view.now)
        target_hist = to_quarter_hours(view.series(self.series_id, start, end))
        forecast = pd.Series(float('nan'), index=targets)
        slots = targets.tz_convert(BERLIN).strftime('%H:%M')
        spreads = {}
        for ref_id in self.reference_ids:
            found = self._spread(view, ref_id, start, end, target_hist)
            if found is None:
                continue
            ref, spreads[ref_id] = found
            candidate = ref.reindex(targets).to_numpy() + spreads[ref_id].reindex(slots).to_numpy()
            forecast = forecast.fillna(pd.Series(candidate, index=targets))
        spread = spreads.get(self.reference_ids[-1]) if self.reference_ids else None
        if forecast.isna().any() and self.reference_forecast is not None and spread is not None:
            missing = forecast.index[forecast.isna()]
            try:
                ref_fc = self.reference_forecast.predict(view, missing).to_numpy()
                forecast.loc[missing] = ref_fc + spread.reindex(missing.tz_convert(BERLIN).strftime('%H:%M')).to_numpy()
            except DataUnavailable:
                pass
        if forecast.isna().any():
            missing = forecast.index[forecast.isna()]
            forecast.loc[missing] = self.fallback.predict(view, missing).to_numpy()
        return forecast


class ActivationRatioForecast:
    """Expected FCR activation per unit of reserved power: mean of the last N daily values that are
    known at decision time (|p| and signed p, + = discharge). Falls back to a stated prior."""
    uses_future_information = False

    def __init__(self, series_abs: str = 'fcr_activation_abs', series_net: str = 'fcr_activation_net',
                 lookback_days: int = 7, prior_abs: float = 0.1, prior_net: float = 0.0):
        self.series_abs, self.series_net = series_abs, series_net
        self.lookback_days = lookback_days
        self.prior = (prior_abs, prior_net)

    def ratios(self, view: AsOfView) -> tuple[float, float, str]:
        values = []
        for sid in (self.series_abs, self.series_net):
            try:
                hist = view.series(sid, view.now - pd.Timedelta(days=self.lookback_days + 2), view.now)
            except DataUnavailable:
                return (*self.prior, 'prior')
            if hist.empty:
                return (*self.prior, 'prior')
            values.append(float(hist['value'].iloc[-self.lookback_days:].mean()))
        return values[0], values[1], 'history'


class TruthForecast:
    """Diagnostic only: returns the final realised prices. Never a tradable strategy (spec §10.2)."""
    name = 'perfect_foresight'
    uses_future_information = True

    def __init__(self, store: SeriesStore, series_id: str):
        self.store = store
        self.series_id = series_id

    def predict(self, view: AsOfView, targets: pd.DatetimeIndex) -> pd.Series:
        truth = to_quarter_hours(self.store.truth(self.series_id, targets.min(), targets.max() + QUARTER_HOUR))
        forecast = truth.reindex(targets)
        if forecast.isna().any():
            raise DataUnavailable(f'Missing truth values for {self.series_id}')
        return forecast


class FcrActivationTruth:
    """Diagnostic only: realised FCR activation per unit of reserved power for every quarter hour of the horizon
    (mean |p| and mean signed p, + = discharge), from the one-second frequency; the counterpart of
    ActivationRatioForecast, which gives one mean of past days."""
    uses_future_information = True

    def __init__(self, frequency, full_activation_mhz: float = 200.0):
        self.frequency, self.full_activation_mhz = frequency, full_activation_mhz

    def profile(self, view: AsOfView, qh: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
        from besslab.adapters.frequency import fcr_response
        n = int(QUARTER_HOUR.total_seconds())
        k_abs, k_net = np.zeros(len(qh)), np.zeros(len(qh))
        for i, t in enumerate(qh):
            f = self.frequency.window(t, n)
            f = f[~np.isnan(f)]
            if len(f):
                p = fcr_response(f, self.full_activation_mhz)
                k_abs[i], k_net[i] = float(np.abs(p).mean()), float(p.mean())
        return k_abs, k_net

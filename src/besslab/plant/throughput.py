"""Throughput accounting for warranty budgets (spec §9.3/9.4).

Counts the actual physical battery flow reported by the plant, never planned or traded energy.
Budgets are state: a new optimization never receives a fresh daily, rolling or annual budget.
"""
from __future__ import annotations

from datetime import date

import pandas as pd

from besslab.core.config import AssetSpec, ThroughputSpec
from besslab.core.time import BERLIN, local_day_bounds


def year_days(year: int) -> int:
    return (date(year + 1, 1, 1) - date(year, 1, 1)).days


def window_limit(spec: ThroughputSpec, day: date | None = None) -> float | None:
    """EFC allowed per budget window; annual = average daily limit x days of the local year."""
    if not spec.limited:
        return None
    if spec.budget == 'annual':
        return spec.limit_efc_per_day * year_days(day.year)
    return spec.limit_efc_per_day


class ThroughputCounter:
    def __init__(self, asset: AssetSpec, spec: ThroughputSpec):
        self.asset = asset
        self.spec = spec
        self.a_charge, self.a_discharge = spec.efc_coefficients(asset)
        self._rows: list[tuple[pd.Timestamp, pd.Timestamp, float]] = []
        self._frame: pd.DataFrame | None = None

    def record(self, start: pd.Timestamp, end: pd.Timestamp, charge_ac_mwh: float, discharge_ac_mwh: float) -> float:
        efc = self.a_charge * charge_ac_mwh + self.a_discharge * discharge_ac_mwh
        self._rows.append((start, end, efc))
        self._frame = None
        return efc

    @property
    def history(self) -> pd.DataFrame:
        if self._frame is None:
            self._frame = pd.DataFrame(self._rows, columns=['start', 'end', 'efc'])
        return self._frame

    def efc_between(self, start, end) -> float:
        """EFC of recorded intervals fully inside [start, end)."""
        h = self.history
        if h.empty:
            return 0.0
        return float(h.loc[(h['start'] >= start) & (h['end'] <= end), 'efc'].sum())

    def used_calendar_day(self, day: date) -> float:
        return self.efc_between(*local_day_bounds(day))

    def used_year(self, year: int) -> float:
        return self.efc_between(local_day_bounds(date(year, 1, 1))[0], local_day_bounds(date(year, 12, 31))[1])

    def per_local_day(self) -> pd.Series:
        h = self.history
        if h.empty:
            return pd.Series(dtype=float)
        return h.groupby(h['start'].dt.tz_convert(BERLIN).dt.date)['efc'].sum()

    def rolling_24h_max(self) -> pd.Series:
        """Maximum EFC in any 24 h window ending at each recorded interval end."""
        h = self.history.set_index('end')['efc']
        return h.rolling('24h').sum() if not h.empty else h

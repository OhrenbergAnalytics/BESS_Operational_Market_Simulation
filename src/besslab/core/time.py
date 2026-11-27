"""Time conventions: UTC internally, market days in Europe/Berlin, half-open intervals [start, end)."""
from __future__ import annotations

from datetime import date, time

import pandas as pd

BERLIN = 'Europe/Berlin'
QUARTER_HOUR = pd.Timedelta(minutes=15)
DT_QH_H = 0.25


def as_date(day) -> date:
    return pd.Timestamp(day).date()


def local_day_bounds(day) -> tuple[pd.Timestamp, pd.Timestamp]:
    """UTC start and end of a local Berlin calendar day (23, 24 or 25 hours at DST changes)."""
    d = pd.Timestamp(as_date(day))
    start = d.tz_localize(BERLIN).tz_convert('UTC')
    end = (d + pd.Timedelta(days=1)).tz_localize(BERLIN).tz_convert('UTC')
    return start, end


def intervals(start, end, minutes: int = 15) -> pd.DatetimeIndex:
    """Interval start times in UTC covering [start, end)."""
    return pd.date_range(start, end, freq=f'{minutes}min', inclusive='left')


def day_intervals(day, minutes: int = 15) -> pd.DatetimeIndex:
    return intervals(*local_day_bounds(day), minutes=minutes)


def local_time(day, clock: time, day_offset: int = 0) -> pd.Timestamp:
    """UTC timestamp of a local wall-clock time on a given day (non-ambiguous times only)."""
    d = pd.Timestamp(as_date(day)) + pd.Timedelta(days=day_offset)
    return pd.Timestamp.combine(d.date(), clock).tz_localize(BERLIN).tz_convert('UTC')


def local_dates(index: pd.DatetimeIndex) -> pd.Index:
    """Local Berlin calendar date of each UTC timestamp."""
    return pd.Index(index.tz_convert(BERLIN).date)


def delivery_days(start, end) -> list[date]:
    """Local delivery days in [start, end)."""
    return [d.date() for d in pd.date_range(as_date(start), as_date(end), freq='D', inclusive='left')]


def ensure_utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        raise ValueError(f'Timestamp without timezone: {ts}')
    return ts.tz_convert('UTC')

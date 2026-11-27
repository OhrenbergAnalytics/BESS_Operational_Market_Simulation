"""Versioned time-series store and the clock-bound AsOfView (spec §6).

A strategy only ever receives an AsOfView: it returns values with available_at <= now and, per
interval, the latest version available at that time. The simulator itself (markets, settlement,
evaluation) reads the final truth via SeriesStore.truth().
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from besslab.core.time import ensure_utc

CANONICAL_COLUMNS = ['series_id', 'valid_from', 'valid_to', 'published_at', 'available_at', 'ingested_at',
                     'value', 'unit', 'revision_id', 'availability_basis']
TIME_COLUMNS = ['valid_from', 'valid_to', 'published_at', 'available_at', 'ingested_at']


class DataUnavailable(LookupError):
    """Required data are missing; callers must stop or use an explicitly named substitute."""


def validate_records(records: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in CANONICAL_COLUMNS if c not in records.columns]
    if missing:
        raise ValueError(f'Missing canonical columns: {missing}')
    frame = records[CANONICAL_COLUMNS].copy()
    for col in TIME_COLUMNS:
        frame[col] = pd.to_datetime(frame[col], utc=True)
    if frame[['valid_from', 'valid_to', 'available_at']].isna().any().any():
        raise ValueError('valid_from, valid_to and available_at are mandatory')
    if (frame['valid_to'] <= frame['valid_from']).any():
        raise ValueError('valid_to must be after valid_from')
    if frame.duplicated(['series_id', 'valid_from', 'revision_id']).any():
        raise ValueError('Duplicate (series_id, valid_from, revision_id)')
    frame['value'] = pd.to_numeric(frame['value'])
    return frame


class SeriesStore:
    def __init__(self, records: pd.DataFrame | None = None):
        self._series: dict[str, pd.DataFrame] = {}
        if records is not None:
            self.add(records)

    def add(self, records: pd.DataFrame) -> None:
        frame = validate_records(records)
        for series_id, group in frame.groupby('series_id'):
            combined = pd.concat([self._series.get(series_id), group]) if series_id in self._series else group
            if combined.duplicated(['valid_from', 'revision_id']).any():
                raise ValueError(f'Duplicate versions for {series_id}')
            self._series[series_id] = combined.sort_values(['valid_from', 'available_at', 'revision_id']).reset_index(drop=True)

    @property
    def series_ids(self) -> list[str]:
        return sorted(self._series)

    def records(self, series_id: str) -> pd.DataFrame:
        if series_id not in self._series:
            raise DataUnavailable(f'Unknown series {series_id!r}')
        return self._series[series_id]

    def truth(self, series_id: str, start, end) -> pd.DataFrame:
        """Final (latest) version per interval overlapping [start, end); simulator use only."""
        return _latest(_overlap(self.records(series_id), start, end))

    def as_of(self, now) -> 'AsOfView':
        return AsOfView(self, now)

    def to_parquet(self, path) -> None:
        pd.concat(self._series.values()).to_parquet(Path(path), index=False)

    @classmethod
    def from_parquet(cls, path) -> 'SeriesStore':
        return cls(pd.read_parquet(Path(path)))


class AsOfView:
    """Read-only view bound to one simulation time. It deliberately offers no way to change `now`."""

    __slots__ = ('_store', '_now')

    def __init__(self, store: SeriesStore, now):
        self._store = store
        self._now = pd.Timestamp(now).tz_convert('UTC')

    @property
    def now(self) -> pd.Timestamp:
        return self._now

    def series(self, series_id: str, start, end) -> pd.DataFrame:
        """Intervals overlapping [start, end) as known at `now` (latest available version each)."""
        frame = _overlap(self._store.records(series_id), start, end)
        return _latest(frame[frame['available_at'] <= self._now])

    def earlier(self, when) -> 'AsOfView':
        """The view as it was at an earlier time (e.g. to rebuild a past day's forecast). Never later than `now`."""
        when = pd.Timestamp(when).tz_convert('UTC')
        if when > self._now:
            raise ValueError(f'earlier({when}) lies after now ({self._now}): no future views')
        return AsOfView(self._store, when)


def _overlap(frame: pd.DataFrame, start, end) -> pd.DataFrame:
    start, end = ensure_utc(start), ensure_utc(end)
    return frame[(frame['valid_from'] < end) & (frame['valid_to'] > start)]


def _latest(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = frame.sort_values(['valid_from', 'available_at', 'revision_id'])
    return ordered.drop_duplicates('valid_from', keep='last').set_index('valid_from')[['valid_to', 'value', 'unit', 'available_at', 'revision_id', 'availability_basis']]

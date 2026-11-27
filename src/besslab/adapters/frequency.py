"""Grid frequency (Netztransparenz, D10) as a one-second UTC grid for the FCR simulation.

The raw CSV (DATE;TIME;FREQUENCY_[HZ], local time, decimal comma, ~31.5 million rows) is converted
once into data/derived/.../*.npy (float32, NaN where a second is missing) plus a JSON manifest.
Workers memory-map the file. Missing seconds stay NaN and are counted, never filled.

Daily FCR activation statistics derived from it are available to strategies at the end of each
local day (the operator measures frequency locally in real time).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from besslab.core.time import BERLIN, delivery_days, local_day_bounds

COLUMNS = ['series_id', 'valid_from', 'valid_to', 'published_at', 'available_at', 'ingested_at', 'value', 'unit',
           'revision_id', 'availability_basis']


def local_grid(year: int | None = None, start=None, end=None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """UTC bounds of the local days [start, end) (end exclusive), or of the local calendar year."""
    if year is not None:
        if start is not None or end is not None:
            raise ValueError('give either year or start/end')
        start, end = f'{year}-01-01', f'{year + 1}-01-01'
    if start is None or end is None:
        raise ValueError('give year or both start and end')
    last = (pd.Timestamp(end) - pd.Timedelta(days=1)).date()
    return local_day_bounds(pd.Timestamp(start).date())[0], local_day_bounds(last)[1]


def prepare_frequency(csv_path, out_npy, year: int | None = None, *, start=None, end=None) -> dict:
    """Convert one or more local-time CSVs into a float32 array over the UTC seconds of the local calendar year,
    or of the local days [start, end) when the forecast warm-up needs days of the previous year."""
    paths = [Path(p) for p in (csv_path if isinstance(csv_path, (list, tuple)) else [csv_path])]
    out_npy = Path(out_npy)
    t0, t1 = local_grid(year, start, end)
    n = int((t1 - t0).total_seconds())
    values = np.full(n, np.nan, dtype=np.float32)
    filled = np.zeros(n, dtype=bool)
    rows = outside = duplicates = 0
    for path in paths:
        frame = pd.read_csv(path, sep=';', decimal=',', dtype={'DATE': str, 'TIME': str})
        local = pd.to_datetime(frame['DATE'] + ' ' + frame['TIME'], format='%d.%m.%Y %H:%M:%S')
        utc = local.dt.tz_localize(BERLIN, ambiguous='infer', nonexistent='raise').dt.tz_convert('UTC')
        offset = ((utc - t0).dt.total_seconds()).astype('int64').to_numpy()
        inside = (offset >= 0) & (offset < n)
        idx = offset[inside]
        duplicates += int(pd.Series(idx).duplicated().sum() + filled[idx].sum())
        values[idx] = frame['FREQUENCY_[HZ]'].to_numpy(dtype=np.float32)[inside]
        filled[idx] = True
        rows += int(len(frame))
        outside += int((~inside).sum())
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, values)
    sources = [dict(path=p.as_posix(), bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]
    meta = dict(source=sources[0]['path'] if len(sources) == 1 else [s['path'] for s in sources],
                source_bytes=sources[0]['bytes'] if len(sources) == 1 else [s['bytes'] for s in sources],
                source_sha256=sources[0]['sha256'] if len(sources) == 1 else [s['sha256'] for s in sources],
                t0_utc=t0.isoformat(), t1_utc=t1.isoformat(), seconds=n, rows_in_source=rows, rows_outside_year=outside,
                duplicate_seconds=duplicates, missing_seconds=int(np.isnan(values).sum()),
                created_at=datetime.now(timezone.utc).isoformat(), note='derived file; raw CSV unchanged')
    out_npy.with_suffix('.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return meta


class FrequencySeries:
    """One-second frequency values on a UTC grid starting at t0 (memory-mapped)."""

    def __init__(self, values: np.ndarray, t0: pd.Timestamp):
        self.values = values
        self.t0 = pd.Timestamp(t0).tz_convert('UTC')

    @classmethod
    def load(cls, npy_path) -> 'FrequencySeries':
        npy_path = Path(npy_path)
        meta = json.loads(npy_path.with_suffix('.json').read_text(encoding='utf-8'))
        return cls(np.load(npy_path, mmap_mode='r'), pd.Timestamp(meta['t0_utc']))

    def window(self, start: pd.Timestamp, seconds: int) -> np.ndarray:
        """Frequency for [start, start + seconds); NaN outside the covered range."""
        i0 = int((pd.Timestamp(start) - self.t0).total_seconds())
        out = np.full(seconds, np.nan, dtype=np.float64)
        lo, hi = max(i0, 0), min(i0 + seconds, len(self.values))
        if hi > lo:
            out[lo - i0:hi - i0] = self.values[lo:hi]
        return out


def fcr_response(frequency_hz: np.ndarray, full_activation_mhz: float, deadband_mhz: float = 0.0) -> np.ndarray:
    """Per-unit FCR power (+ = discharge/injection) for each second; 0 where frequency is missing."""
    dev_mhz = (np.nan_to_num(frequency_hz, nan=50.0) - 50.0) * 1000.0
    dev_mhz = np.sign(dev_mhz) * np.maximum(np.abs(dev_mhz) - deadband_mhz, 0.0)
    return np.clip(-dev_mhz / (full_activation_mhz - deadband_mhz), -1.0, 1.0)


def daily_activation_records(freq: FrequencySeries, start, end, full_activation_mhz: float,
                             series_abs: str = 'fcr_activation_abs', series_net: str = 'fcr_activation_net') -> pd.DataFrame:
    """Per local day: mean |per-unit FCR power| and mean signed per-unit power, available at day end."""
    rows = []
    for day in delivery_days(start, end):
        d0, d1 = local_day_bounds(day)
        f = freq.window(d0, int((d1 - d0).total_seconds()))
        if np.isnan(f).all():
            continue
        p = fcr_response(f[~np.isnan(f)], full_activation_mhz)
        for sid, value in ((series_abs, float(np.abs(p).mean())), (series_net, float(p.mean()))):
            rows.append((sid, d0, d1, d1, d1, d1, value, 'per unit of reserved FCR power', 1,
                         'derived from D10 frequency; known to the operator at the end of the day'))
    return pd.DataFrame(rows, columns=COLUMNS)

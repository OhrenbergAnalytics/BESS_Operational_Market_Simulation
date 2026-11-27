"""EPEX SPOT auction wide files (day-ahead, IDA1-3) -> canonical records.

Format (verified on the 2024/2025 files): one comment line, then one row per delivery day with
columns 'Hour 1'..'Hour 24' incl. 'Hour 3A'/'Hour 3B' (optionally ' Q1'..' Q4'). Only existing
local intervals are filled (23/24/25 h). Filled columns, in column order, map one-to-one to the
consecutive UTC intervals of the auction's delivery window (whole day, IDA3 12:00-24:00); the
count is checked, never guessed.

The files contain no per-day publication time. available_at is the assumed publication time of
the versioned auction rules (plus access latency) and is recorded in availability_basis.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from besslab.core.time import intervals, local_day_bounds, local_time
from besslab.markets.rules import auction_rules

COLUMNS = ['series_id', 'valid_from', 'valid_to', 'published_at', 'available_at', 'ingested_at', 'value', 'unit',
           'revision_id', 'availability_basis']


def read_auction_wide(path, series_id: str, market: str = 'day_ahead',
                      access_latency: pd.Timedelta = pd.Timedelta(0)) -> pd.DataFrame:
    path = Path(path)
    frame = pd.read_csv(path, skiprows=1, dtype=str)
    value_cols = [c for c in frame.columns if c.startswith('Hour')]
    minutes = 15 if any(' Q' in c for c in value_cols) else 60
    ingested_at = pd.Timestamp(path.stat().st_mtime, unit='s', tz='UTC')
    rows = []
    for _, row in frame.iterrows():
        day = pd.to_datetime(row['Delivery day'], format='%d/%m/%Y').date()
        rules = auction_rules(market, day)
        if rules.product_minutes != minutes:
            raise ValueError(f'{path.name} {day}: {minutes}-min columns, but {market} rules say {rules.product_minutes} min')
        values = pd.to_numeric(row[value_cols].dropna(), errors='raise')
        starts = intervals(local_time(day, rules.delivery_from_local), local_day_bounds(day)[1], minutes)
        if len(values) != len(starts):
            raise ValueError(f'{path.name} {day}: {len(values)} values for {len(starts)} local intervals')
        published = local_time(day, rules.publication_local, rules.publication_day_offset)
        basis = (f'assumption_based: {market} results assumed published {rules.publication_local:%H:%M} Europe/Berlin, '
                 f'day offset {rules.publication_day_offset}, access latency {access_latency}')
        for start, value in zip(starts, values):
            rows.append((series_id, start, start + pd.Timedelta(minutes=minutes), published, published + access_latency,
                         ingested_at, float(value), 'EUR/MWh', 1, basis))
    records = pd.DataFrame(rows, columns=COLUMNS)
    if records.duplicated('valid_from').any():
        raise ValueError(f'{path.name}: duplicate delivery intervals')
    return records


def read_auctions(paths, series_id: str, market: str = 'day_ahead', **kwargs) -> pd.DataFrame:
    records = pd.concat([read_auction_wide(p, series_id, market, **kwargs) for p in paths], ignore_index=True)
    overlap = records.duplicated('valid_from', keep=False)
    if overlap.any():
        raise ValueError(f'Overlapping delivery intervals across files: {records.loc[overlap, "valid_from"].min()}')
    return records


read_day_ahead = read_auctions   # backwards-compatible name

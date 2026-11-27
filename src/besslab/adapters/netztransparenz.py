"""netztransparenz.de reBAP export (CSV) -> canonical imbalance price records.

Verified on the 2025 file (D16): semicolon separated, decimal comma, columns Datum; Zeitzone; von; bis;
Einheit; reBAP unterdeckt; reBAP ueberdeckt; Zeitzone UTC, quarter hours, EUR/MWh. Both columns are
read into separate series (<id>_short: balancing group short, <id>_long: long); in 2025 they are equal.
The prices are settlement values: strategies never use them, so the availability time is an explicit
assumption (after the end of the delivery month). Empty cells stay missing, never 0.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from besslab.core.time import BERLIN, QUARTER_HOUR

COLUMNS = ['series_id', 'valid_from', 'valid_to', 'published_at', 'available_at', 'ingested_at', 'value', 'unit',
           'revision_id', 'availability_basis']
PRICE_COLUMNS = {'reBAP unterdeckt': 'short', 'reBAP ueberdeckt': 'long'}


def read_rebap(path, series_id: str) -> pd.DataFrame:
    path = Path(path)
    frame = pd.read_csv(path, sep=';', dtype=str)
    missing = {'Datum', 'Zeitzone', 'von', 'bis', 'Einheit', *PRICE_COLUMNS} - set(frame.columns)
    if missing:
        raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
    if set(frame['Zeitzone'].unique()) != {'UTC'} or set(frame['Einheit'].unique()) != {'EUR/MWh'}:
        raise ValueError(f'{path.name}: expected time zone UTC and unit EUR/MWh, got '
                         f'{sorted(frame["Zeitzone"].unique())} / {sorted(frame["Einheit"].unique())}')
    start = pd.to_datetime(frame['Datum'] + ' ' + frame['von'], format='%d.%m.%Y %H:%M', utc=True)
    end_clock = pd.to_datetime(frame['bis'], format='%H:%M')
    if not ((start + QUARTER_HOUR).dt.strftime('%H:%M') == end_clock.dt.strftime('%H:%M')).all():
        raise ValueError(f'{path.name}: not a quarter-hour series')
    if start.duplicated().any():
        raise ValueError(f'{path.name}: duplicate quarter hours')
    # assumption: settlement price known after the end of the delivery month (local)
    local = start.dt.tz_convert(BERLIN)
    month_start = pd.to_datetime(local.dt.strftime('%Y-%m-01')).dt.tz_localize(BERLIN)
    available = (month_start + pd.offsets.MonthBegin(1)).dt.tz_convert('UTC')
    ingested_at = pd.Timestamp(path.stat().st_mtime, unit='s', tz='UTC')
    parts = []
    for column, side in PRICE_COLUMNS.items():
        value = pd.to_numeric(frame[column].str.strip().str.replace(',', '.', regex=False), errors='coerce')
        ok = value.notna()
        parts.append(pd.DataFrame({
            'series_id': f'{series_id}_{side}', 'valid_from': start[ok], 'valid_to': start[ok] + QUARTER_HOUR,
            'published_at': available[ok], 'available_at': available[ok], 'ingested_at': ingested_at,
            'value': value[ok].astype(float), 'unit': 'EUR/MWh', 'revision_id': 1,
            'availability_basis': 'assumption: settlement price, available after the delivery month; used only for settlement'}))
    return pd.concat(parts, ignore_index=True)[COLUMNS]

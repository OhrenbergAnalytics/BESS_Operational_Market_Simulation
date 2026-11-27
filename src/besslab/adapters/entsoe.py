"""ENTSO-E Transparency Platform exports (D17) -> canonical forecast records.

Verified on the 2025 monthly files: tab separated, timestamps in UTC, one row per area and market time
unit (for 14.1.D also per production type). The German bidding zone DE-LU (10Y1001A1001A82H, type BZN) and
the country aggregate Germany (10Y1001A1001A83F, CTY) are in 15-minute resolution without gaps.

Availability: the export carries only the time of the latest update (often months after delivery), not the
original publication, so available_at is a stated rule or assumption per series. Regulation (EU) 543/2013
sets the publication deadlines: day-ahead total load forecast (6.1.B) no later than two hours before
day-ahead gate closure (10:00 CET for a 12:00 gate); wind and solar day-ahead forecast (14.1.D) no later than
18:00 CET one day before delivery, intraday updates with at least one at 08:00 CET on the delivery day.
Deadlines are given as local clock times relative to the local delivery day, e.g. 'D-1 18:00'.
Missing values stay missing (never 0).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from besslab.core.time import BERLIN

COLUMNS = ['series_id', 'valid_from', 'valid_to', 'published_at', 'available_at', 'ingested_at', 'value', 'unit',
           'revision_id', 'availability_basis']
DE_LU = '10Y1001A1001A82H'
TECHNOLOGIES = {'Solar': 'solar', 'Wind Onshore': 'wind_onshore', 'Wind Offshore': 'wind_offshore'}
RESOLUTIONS = {'PT15M': pd.Timedelta(minutes=15), 'PT30M': pd.Timedelta(minutes=30), 'PT60M': pd.Timedelta(hours=1)}

LOAD_RULE = 'D-1 10:00'          # 543/2013 art. 6(1)(b): two hours before the 12:00 day-ahead gate closure
WIND_SOLAR_RULE = 'D-1 18:00'    # 543/2013 art. 14(1)(d): day-ahead forecast by 18:00 CET the day before
INTRADAY_RULE = 'D 08:00'        # 543/2013 art. 14(1)(d): at least one intraday update at 08:00 CET on the day


def parse_deadline(spec: str) -> tuple[int, pd.Timedelta]:
    """'D-1 08:00' -> (-1, 8 h); 'D 08:00' -> (0, 8 h)."""
    m = re.fullmatch(r'D(?:([+-]\d+))?\s+(\d{1,2}):(\d{2})', spec.strip())
    if not m:
        raise ValueError(f'Deadline must look like "D-1 08:00", got {spec!r}')
    return int(m.group(1) or 0), pd.Timedelta(hours=int(m.group(2)), minutes=int(m.group(3)))


def available_times(valid_from: pd.Series, deadline: str) -> pd.Series:
    """Local clock deadline relative to the local delivery day of each interval, as UTC."""
    offset, clock = parse_deadline(deadline)
    local_day = pd.to_datetime(valid_from.dt.tz_convert(BERLIN).dt.strftime('%Y-%m-%d'))
    return (local_day + pd.Timedelta(days=offset) + clock).dt.tz_localize(BERLIN).dt.tz_convert('UTC')   # wall clock, DST-safe


def _basis(deadline: str, rule: str, what: str) -> str:
    return (f'rule: {what}, published by {deadline} local (Reg. 543/2013)' if deadline == rule
            else f'assumption: {what} known from {deadline} local (legal deadline {rule}); original publication time not in the export')


def _read(paths, area_code: str, value_columns: list[str], extra: list[str] | None = None) -> pd.DataFrame:
    frames = []
    for path in paths:
        path = Path(path)
        frame = pd.read_csv(path, sep='\t', usecols=['DateTime(UTC)', 'ResolutionCode', 'AreaCode', *(extra or []), *value_columns])
        frame = frame[frame['AreaCode'] == area_code]
        if frame.empty:
            raise ValueError(f'{path.name}: no rows for area {area_code}')
        frames.append(frame.assign(_file=path))
    data = pd.concat(frames, ignore_index=True)
    unknown = set(data['ResolutionCode']) - set(RESOLUTIONS)
    if unknown:
        raise ValueError(f'Unexpected resolutions {sorted(unknown)}')
    data['valid_from'] = pd.to_datetime(data['DateTime(UTC)'], utc=True)
    data['valid_to'] = data['valid_from'] + data['ResolutionCode'].map(RESOLUTIONS)
    return data


def _records(data: pd.DataFrame, series_id: str, column: str, available: pd.Series, basis: str) -> pd.DataFrame:
    ok = data[column].notna()
    if data.loc[ok, 'valid_from'].duplicated().any():
        raise ValueError(f'{series_id}: duplicate intervals')
    ingested = data.loc[ok, '_file'].map(lambda p: pd.Timestamp(Path(p).stat().st_mtime, unit='s', tz='UTC'))
    return pd.DataFrame({
        'series_id': series_id, 'valid_from': data.loc[ok, 'valid_from'], 'valid_to': data.loc[ok, 'valid_to'],
        'published_at': available[ok], 'available_at': available[ok], 'ingested_at': ingested,
        'value': data.loc[ok, column].astype(float), 'unit': 'MW', 'revision_id': 1, 'availability_basis': basis})[COLUMNS]


def read_load_forecast(paths, series_id: str, area_code: str = DE_LU, available: str = LOAD_RULE) -> pd.DataFrame:
    """Day-ahead total load forecast [6.1.B] of one area -> series `series_id` (MW)."""
    data = _read(paths, area_code, ['TotalLoad[MW]']).drop_duplicates(['valid_from', 'TotalLoad[MW]'])
    return _records(data, series_id, 'TotalLoad[MW]', available_times(data['valid_from'], available),
                    _basis(available, LOAD_RULE, 'day-ahead load forecast'))


def read_wind_solar_forecast(paths, series_id: str, area_code: str = DE_LU, day_ahead: str = WIND_SOLAR_RULE,
                             intraday: str | None = INTRADAY_RULE) -> pd.DataFrame:
    """Wind and solar forecasts [14.1.D] of one area -> `<id>_solar|_wind_onshore|_wind_offshore` (day-ahead) and,
    if `intraday` is given, `<id>_<tech>_intraday` (intraday forecast, known from that deadline)."""
    data = _read(paths, area_code, ['DayAheadGenerationForecast[MW]', 'IntradayGenerationForecast[MW]'], ['ProductionType'])
    parts = []
    for name, tech in TECHNOLOGIES.items():
        rows = data[data['ProductionType'] == name].drop_duplicates(
            ['valid_from', 'DayAheadGenerationForecast[MW]', 'IntradayGenerationForecast[MW]']).reset_index(drop=True)
        if rows.empty:
            raise ValueError(f'No {name} forecast for area {area_code}')
        parts.append(_records(rows, f'{series_id}_{tech}', 'DayAheadGenerationForecast[MW]',
                              available_times(rows['valid_from'], day_ahead),
                              _basis(day_ahead, WIND_SOLAR_RULE, f'day-ahead {name} forecast')))
        if intraday:
            parts.append(_records(rows, f'{series_id}_{tech}_intraday', 'IntradayGenerationForecast[MW]',
                                  available_times(rows['valid_from'], intraday),
                                  _basis(intraday, INTRADAY_RULE, f'intraday {name} forecast')))
    return pd.concat(parts, ignore_index=True)

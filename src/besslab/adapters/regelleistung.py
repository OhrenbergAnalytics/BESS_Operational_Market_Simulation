"""regelleistung.net FCR result overview (XLSX) -> canonical capacity price records.

Verified on the 2025 file: one row per delivery date, tender number and product NEGPOS_hh_hh;
German price column GERMANY_SETTLEMENTCAPACITY_PRICE_[EUR/MW] (EUR/MW per block). Only tender
round 1 carries German results in 2025; '-' means no result and is skipped, never read as 0.
Publication = allocation time of the versioned capacity rules (verified D-1 08:30 for 2025).
"""
from __future__ import annotations

import warnings
from datetime import time
from pathlib import Path

import pandas as pd

from besslab.core.time import local_day_bounds, local_time
from besslab.markets.rules import capacity_rules

PRICE_COLUMN = 'GERMANY_SETTLEMENTCAPACITY_PRICE_[EUR/MW]'
COLUMNS = ['series_id', 'valid_from', 'valid_to', 'published_at', 'available_at', 'ingested_at', 'value', 'unit',
           'revision_id', 'availability_basis']


def read_fcr_results(path, series_id: str, market: str = 'fcr') -> pd.DataFrame:
    path = Path(path)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Workbook contains no default style')   # harmless, regelleistung.net export
        frame = pd.read_excel(path, dtype={'PRODUCTNAME': str})
    missing = {'DATE_FROM', 'TENDER_NUMBER', 'PRODUCTNAME', PRICE_COLUMN} - set(frame.columns)
    if missing:
        raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
    ingested_at = pd.Timestamp(path.stat().st_mtime, unit='s', tz='UTC')
    rows = []
    for rec in frame[frame['TENDER_NUMBER'] == 1].to_dict('records'):
        price = pd.to_numeric(rec[PRICE_COLUMN], errors='coerce')
        if pd.isna(price):
            continue
        day = pd.Timestamp(rec['DATE_FROM']).date()
        rules = capacity_rules(market, day)
        _, h_from, h_to = rec['PRODUCTNAME'].split('_')
        start = local_time(day, time(int(h_from)))
        end = local_day_bounds(day)[1] if int(h_to) == 24 else local_time(day, time(int(h_to)))
        published = local_time(day, rules.publication_local, rules.publication_day_offset)
        rows.append((series_id, start, end, published, published, ingested_at, float(price), 'EUR/MW per block', 1,
                     'verified: allocation deadline from LIST_OF_TENDERS (tender round 1)'))
    records = pd.DataFrame(rows, columns=COLUMNS)
    if records.duplicated('valid_from').any():
        raise ValueError(f'{path.name}: several German results for one block')
    return records

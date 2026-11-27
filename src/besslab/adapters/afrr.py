"""aFRR data: capacity auction results (regelleistung.net, D11) and cross-border marginal prices (ENTSO-E, D13).

Capacity (verified on the 2025 files): RESULT_OVERVIEW has one row per delivery date and product
POS|NEG_hh_hh with German average and marginal capacity prices in (EUR/MW)/h; the auction is pay-as-bid,
so the marginal price is the highest accepted bid. LIST_OF_TENDERS 2025: gate D-1 09:00, allocation
D-1 09:30, one round, for all 4380 products. Records: <id>_marginal_pos|neg and <id>_average_pos|neg,
valid over the product's block, available at the allocation time.

CBMP (verified on the 2025 files): one tab-separated file per UTC day, PT4S optimisation cycles,
UpPrice/DownPrice per load-frequency area in EUR/MWh; an empty price means no activation in that
direction. The four German areas carry identical prices. Down prices are energy prices paid by the
provider (positive: provider pays, negative: provider is paid). `prepare_cbmp` converts one area once
into a float32 array [2, n] (up, down) on the 4-second grid of the local calendar year, or of a range of
local days for the forecast warm-up (NaN = no price), which workers memory-map.
"""
from __future__ import annotations

import json
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from besslab.adapters.frequency import local_grid
from besslab.core.time import local_day_bounds, local_time
from besslab.markets.rules import capacity_rules

COLUMNS = ['series_id', 'valid_from', 'valid_to', 'published_at', 'available_at', 'ingested_at', 'value', 'unit',
           'revision_id', 'availability_basis']
PRICE_COLUMNS = {'marginal': 'GERMANY_MARGINAL_CAPACITY_PRICE_[(EUR/MW)/h]', 'average': 'GERMANY_AVERAGE_CAPACITY_PRICE_[(EUR/MW)/h]'}
CYCLE_S = 4


def read_afrr_capacity_results(path, series_id: str) -> pd.DataFrame:
    path = Path(path)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Workbook contains no default style')
        frame = pd.read_excel(path, dtype={'PRODUCT': str})
    missing = {'DATE_FROM', 'PRODUCT', *PRICE_COLUMNS.values()} - set(frame.columns)
    if missing:
        raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
    if frame.duplicated(['DATE_FROM', 'PRODUCT']).any():
        raise ValueError(f'{path.name}: several results for one product')
    ingested_at = pd.Timestamp(path.stat().st_mtime, unit='s', tz='UTC')
    rows = []
    for rec in frame.to_dict('records'):
        day = pd.Timestamp(rec['DATE_FROM']).date()
        rules = capacity_rules('afrr', day)
        direction, h_from, h_to = rec['PRODUCT'].split('_')
        start = local_time(day, pd.Timestamp(f'{int(h_from):02d}:00').time())
        end = local_day_bounds(day)[1] if int(h_to) == 24 else local_time(day, pd.Timestamp(f'{int(h_to):02d}:00').time())
        published = local_time(day, rules.publication_local, rules.publication_day_offset)
        for kind, column in PRICE_COLUMNS.items():
            price = pd.to_numeric(rec[column], errors='coerce')
            if pd.isna(price):
                continue
            rows.append((f'{series_id}_{kind}_{direction.lower()}', start, end, published, published, ingested_at, float(price),
                         'EUR/MW/h', 1, 'verified: allocation deadline from LIST_OF_TENDERS (aFRR capacity 2025)'))
    return pd.DataFrame(rows, columns=COLUMNS)


def prepare_cbmp(src_dir, out_npy, year: int | None = None, area: str = 'DE_TenneT_GER', *, start=None, end=None) -> dict:
    """Daily CBMP files from one or more folders -> float32 [2, n] (up, down) on the 4-second grid of the local year,
    or of the local days [start, end) when the forecast warm-up needs days of the previous year, plus JSON metadata."""
    dirs = [Path(d) for d in (src_dir if isinstance(src_dir, (list, tuple)) else [src_dir])]
    out_npy = Path(out_npy)
    t0, t1 = local_grid(year, start, end)
    n = int((t1 - t0).total_seconds()) // CYCLE_S
    data = np.full((2, n), np.nan, dtype=np.float32)
    files = sorted(p for d in dirs for p in d.glob('*_CrossBorderMarginalPriceForAfrrCs_*.csv'))
    if len({p.name for p in files}) != len(files):
        raise ValueError('the same daily CBMP file appears in several folders')
    seen = rows = 0
    for path in files:
        frame = pd.read_csv(path, sep='\t', usecols=['OptimizationCycleStart(UTC)', 'ResolutionCode', 'AreaMapCode', 'UpPrice', 'DownPrice'])
        frame = frame[frame['AreaMapCode'] == area]
        if frame.empty:
            continue
        if set(frame['ResolutionCode'].unique()) != {'PT4S'}:
            raise ValueError(f'{path.name}: unexpected resolution {sorted(frame["ResolutionCode"].unique())}')
        start = pd.to_datetime(frame['OptimizationCycleStart(UTC)'], utc=True)
        idx = ((start - t0).dt.total_seconds() // CYCLE_S).astype(np.int64).to_numpy()
        ok = (idx >= 0) & (idx < n)
        if pd.Index(idx[ok]).duplicated().any():
            raise ValueError(f'{path.name}: duplicate optimisation cycles for {area}')
        data[0, idx[ok]] = frame['UpPrice'].to_numpy(dtype=np.float32)[ok]
        data[1, idx[ok]] = frame['DownPrice'].to_numpy(dtype=np.float32)[ok]
        seen += 1
        rows += int(ok.sum())
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, data)
    meta = dict(area=area, year=year, start=None if start is None else str(start), end=None if end is None else str(end),
                sources=[d.as_posix() for d in dirs], t0_utc=t0.isoformat(), t1_utc=t1.isoformat(), cycle_s=CYCLE_S, n=n,
                files=seen, rows=rows,
                cycles_without_row=int(n - rows), up_price_share=float(np.mean(~np.isnan(data[0]))),
                down_price_share=float(np.mean(~np.isnan(data[1]))),
                note='NaN = no price in that direction (no activation) or no row for the cycle')
    out_npy.with_suffix('.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return meta


class CbmpSeries:
    """Memory-mapped CBMP array; `window(start, seconds)` returns up and down prices per second (4-s cycles repeated)."""

    def __init__(self, data: np.ndarray, t0: pd.Timestamp, cycle_s: int = CYCLE_S):
        self.data, self.t0, self.cycle_s = data, pd.Timestamp(t0), cycle_s

    @classmethod
    def load(cls, path) -> 'CbmpSeries':
        path = Path(path)
        meta = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        return cls(np.load(path, mmap_mode='r'), pd.Timestamp(meta['t0_utc']), meta['cycle_s'])

    def cycles(self, start, count: int) -> np.ndarray:
        """[2, count] prices of the optimisation cycles from `start` (NaN outside the data)."""
        i0 = int((pd.Timestamp(start) - self.t0).total_seconds()) // self.cycle_s
        out = np.full((2, count), np.nan, dtype=np.float32)
        lo, hi = max(i0, 0), min(i0 + count, self.data.shape[1])
        if hi > lo:
            out[:, lo - i0:hi - i0] = self.data[:, lo:hi]
        return out

    def window(self, start, seconds: int) -> tuple[np.ndarray, np.ndarray]:
        cyc = self.cycles(start, -(-seconds // self.cycle_s))
        per_s = np.repeat(cyc, self.cycle_s, axis=1)[:, :seconds]
        return per_s[0], per_s[1]


# ---------------------------------------------------------------------------------------------------------------
# German aFRR setpoint (D14) and energy-bid merit order (D12): activation of one bid from the measured German demand
#
# Setpoint (verified on the 2025 file): SRL_Soll CSV, one row per second, columns DATE;TIME;GERMANY_aFRR_SETPOINT_[MW],
# local time with DST (82,800 rows on 30.03., 90,000 on 26.10.), rows consecutive; + = positive aFRR. Its quarter-hour
# means match the quality-assured activated aFRR of netztransparenz.de (corr 0.997). `prepare_setpoint` stores it as
# float32 on the UTC second grid.
#
# Merit order (verified on the 2025 file): RESULT_LIST_ANONYM_ENERGY_MARKET_aFRR, one row per bid and quarter-hour
# product POS|NEG_<k> (k-th quarter hour of the local delivery day), price with payment direction, allocated MW, all
# country DE. `scripts/prepare_afrr_energy_bids_2025.py` converts the xlsx to parquet; `prepare_merit_order` sorts the
# bids per product into the merit order. Key per direction, ascending = activated first:
#   POS: price paid to the provider (GRID_TO_PROVIDER +, PROVIDER_TO_GRID -), cheapest first
#   NEG: price paid to the provider as well (= minus the price the provider pays), provider paying most first
# A bid of ours is activated with min(cap, max(0, level - volume of strictly better bids)), level = max(+-setpoint, 0):
# a small bidder inserted into the published merit order (it does not move the other bids).

SETPOINT_STEP_S = 1


def prepare_setpoint(csv_path, out_npy, start_utc) -> dict:
    """German 1-s aFRR setpoint CSV -> float32 array on the UTC second grid from `start_utc` (the file's first row)."""
    csv_path, out_npy = Path(csv_path), Path(out_npy)
    head = pd.read_csv(csv_path, sep=';', nrows=1)
    if list(head.columns) != ['DATE', 'TIME', 'GERMANY_aFRR_SETPOINT_[MW]']:
        raise ValueError(f'{csv_path.name}: unexpected columns {list(head.columns)}')
    with open(csv_path, 'rb') as f:                       # last row without reading 31.5 million time stamps
        f.seek(max(0, csv_path.stat().st_size - 200))
        last_row = f.read().decode('utf-8').strip().splitlines()[-1].split(';')
    data = pd.read_csv(csv_path, sep=';', decimal=',', usecols=[2], dtype='float32').iloc[:, 0].to_numpy()
    t0 = pd.Timestamp(start_utc)
    stamp = lambda d, t: pd.to_datetime(f'{d} {t}', dayfirst=True)
    first = stamp(head['DATE'].iloc[0], head['TIME'].iloc[0]).tz_localize('Europe/Berlin')
    last = stamp(*last_row[:2]).tz_localize('Europe/Berlin', ambiguous=False)
    if first != t0 or int((last - first).total_seconds()) + 1 != len(data):
        raise ValueError(f'{csv_path.name}: rows are not consecutive seconds from {t0} ({first} .. {last}, {len(data)} rows)')
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, data)
    meta = dict(source=csv_path.as_posix(), t0_utc=t0.isoformat(), step_s=SETPOINT_STEP_S, n=int(len(data)), unit='MW',
                missing=int(np.isnan(data).sum()),
                note='GERMANY_aFRR_SETPOINT, + = positive aFRR; file in local time with DST, rows consecutive, index i = t0 + i s')
    out_npy.with_suffix('.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return meta


def merit_order_arrays(q: np.ndarray, direction: np.ndarray, price: np.ndarray, pay_dir: np.ndarray, mw: np.ndarray,
                       n_qh: int) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Bids (quarter-hour index q on the grid, POS|NEG, price, payment direction, allocated MW) -> per direction
    (key, cum, off): keys ascending within each quarter hour, cum = cumulative MW restarting per quarter hour,
    off = start index of each quarter hour (length n_qh + 1)."""
    to_provider = np.where(pay_dir == 'GRID_TO_PROVIDER', price, -price).astype(float)
    out = {}
    for name in ('POS', 'NEG'):
        m = (direction == name) & (q >= 0) & (q < n_qh) & (mw > 0)
        order = np.lexsort((to_provider[m], q[m]))
        qq, kk, vol = q[m][order], to_provider[m][order], mw[m][order].astype(float)
        off = np.searchsorted(qq, np.arange(n_qh + 1)).astype(np.int64)
        cum = np.cumsum(vol)
        base = np.concatenate(([0.0], cum))[off[:-1]]
        cum = cum - np.repeat(base, np.diff(off))
        out[name.lower()] = (kk.astype(np.float32), cum.astype(np.float32), off)
    return out


def prepare_merit_order(bid_dir, out_dir, start, end) -> dict:
    """Parquet bid lists (scripts/prepare_afrr_energy_bids_2025.py) -> merit order per quarter hour of the local days
    [start, end): per direction <dir>_key.npy, <dir>_cum.npy, <dir>_off.npy plus meta.json (UTC start of the grid)."""
    out_dir = Path(out_dir)
    t0 = local_day_bounds(pd.Timestamp(start).date())[0]
    t1 = local_day_bounds((pd.Timestamp(end) - pd.Timedelta(days=1)).date())[1]
    n_qh = int((t1 - t0).total_seconds()) // 900
    bids = pd.concat([pd.read_parquet(p, columns=['date', 'product', 'price', 'pay_dir', 'allocated_mw', 'country'])
                      for p in sorted(Path(bid_dir).glob('bids_*.parquet'))], ignore_index=True)
    countries = sorted(bids['country'].astype(str).unique())
    if countries != ['DE']:
        raise ValueError(f'unexpected countries {countries}')
    product = bids['product'].astype(str)
    days = pd.to_datetime(bids['date'])
    day_start = {d: local_day_bounds(d.date())[0] for d in days.unique()}
    q = ((days.map(day_start) - t0).dt.total_seconds().to_numpy() // 900).astype(np.int64) + product.str[4:].astype(int).to_numpy() - 1
    books = merit_order_arrays(q, product.str[:3].to_numpy(), bids['price'].to_numpy(float), bids['pay_dir'].astype(str).to_numpy(),
                               bids['allocated_mw'].to_numpy(float), n_qh)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(source=Path(bid_dir).as_posix(), t0_utc=t0.isoformat(), n_qh=n_qh, bids=int(len(bids)),
                note='key ascending = activated first; key = price paid to the provider (NEG: minus the price the provider '
                     'pays); cum = cumulative allocated MW within the quarter hour')
    for name, (key, cum, off) in books.items():
        np.save(out_dir / f'{name}_key.npy', key)
        np.save(out_dir / f'{name}_cum.npy', cum)
        np.save(out_dir / f'{name}_off.npy', off)
        meta[f'{name}_quarter_hours_without_bids'] = int(np.sum(np.diff(off) == 0))
    (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return meta


class MeritOrder:
    """Merit order per quarter hour and direction (see prepare_merit_order); arrays may be memory-mapped."""

    def __init__(self, t0: pd.Timestamp, books: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]):
        self.t0, self.books = pd.Timestamp(t0), books

    @classmethod
    def load(cls, folder) -> 'MeritOrder':
        folder = Path(folder)
        meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))
        books = {d: tuple(np.load(folder / f'{d}_{part}.npy', mmap_mode='r') for part in ('key', 'cum', 'off')) for d in ('pos', 'neg')}
        return cls(pd.Timestamp(meta['t0_utc']), books)

    def threshold(self, start, direction: str, key: float) -> float:
        """MW of strictly better bids ahead of a bid with key `key` (price paid to the provider) in the quarter hour
        starting at `start`. NaN: no merit order for that quarter hour; +inf key (no bid): never reached."""
        keys, cum, off = self.books[direction]
        q = int((pd.Timestamp(start) - self.t0).total_seconds()) // 900
        if q < 0 or q + 1 >= len(off) or off[q + 1] == off[q]:
            return np.nan
        if np.isnan(key) or key == np.inf:
            return np.inf
        a, b = int(off[q]), int(off[q + 1])
        i = int(np.searchsorted(keys[a:b], key, side='left'))
        return float(cum[a + i - 1]) if i else 0.0


class AfrrSetpoint:
    """German aFRR setpoint (1 s) with the merit order: per-second activation of one bid of ours."""

    def __init__(self, setpoint: np.ndarray, t0: pd.Timestamp, merit: MeritOrder):
        self.setpoint, self.t0, self.merit = setpoint, pd.Timestamp(t0), merit

    @classmethod
    def load(cls, setpoint_npy, merit_dir) -> 'AfrrSetpoint':
        setpoint_npy = Path(setpoint_npy)
        meta = json.loads(setpoint_npy.with_suffix('.json').read_text(encoding='utf-8'))
        if meta.get('step_s', SETPOINT_STEP_S) != SETPOINT_STEP_S:
            raise ValueError(f'{setpoint_npy.name}: setpoint step {meta.get("step_s")} s, expected {SETPOINT_STEP_S} s')
        return cls(np.load(setpoint_npy, mmap_mode='r'), pd.Timestamp(meta['t0_utc']), MeritOrder.load(merit_dir))

    def levels(self, start, seconds: int) -> tuple[np.ndarray, np.ndarray]:
        """Positive and negative German activation level in MW per second (NaN outside the data)."""
        i0 = int((pd.Timestamp(start) - self.t0).total_seconds())
        out = np.full(seconds, np.nan)
        lo, hi = max(i0, 0), min(i0 + seconds, len(self.setpoint))
        if hi > lo:
            out[lo - i0:hi - i0] = self.setpoint[lo:hi]
        return np.maximum(out, 0.0), np.maximum(-out, 0.0)

    def activation(self, qh_start, level_start, seconds: int, bid_up: float, bid_dn: float,
                   cap_up: float, cap_dn: float) -> tuple[np.ndarray, np.ndarray]:
        """Activated MW per second for our bids of the quarter hour starting at `qh_start` (bid_up: price paid to us
        for positive energy; bid_dn: price we pay for negative energy), from the setpoint starting at `level_start`
        (later than qh_start by a response delay). No merit order or no setpoint value: no activation."""
        pos, neg = self.levels(level_start, seconds)
        v_up = self.merit.threshold(qh_start, 'pos', bid_up)
        v_dn = self.merit.threshold(qh_start, 'neg', -bid_dn)        # our key: price paid to us = - price we pay
        with np.errstate(invalid='ignore'):
            up = np.nan_to_num(np.clip(pos - v_up, 0.0, cap_up)) if cap_up > 0 else np.zeros(seconds)
            dn = np.nan_to_num(np.clip(neg - v_dn, 0.0, cap_dn)) if cap_dn > 0 else np.zeros(seconds)
        return up, dn

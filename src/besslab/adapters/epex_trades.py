"""EPEX continuous intraday trades (D07) -> compact per-day trade tape for the execution model.

Verified on the 2025 files (see data_audit_2025.md): one CSV per local delivery day inside a .csv.zip,
first line a comment; each trade appears once or twice (BUY/SELL row per German area), volumes in MWh,
times in UTC. The tape keeps quarter-hour products (XBID and local), trade phase CONT, no self trades,
one row per TradeId: delivery_start, execution_time, price_eur_per_mwh, volume_mwh.
Derived files go to data/derived/...; the raw files stay unchanged.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

QH_PRODUCTS = {'XBID_Quarter_Hour_Power', 'Intraday_Quarter_Hour_Power'}
USECOLS = ['TradeId', 'Product', 'DeliveryStart', 'ExecutionTime', 'TradePhase', 'SelfTrade', 'Price', 'Volume', 'VolumeUnit']


def prepare_trade_day(zip_path, out_dir) -> dict:
    zip_path, out_dir = Path(zip_path), Path(out_dir)
    frame = pd.read_csv(zip_path, skiprows=1, usecols=USECOLS, dtype={'TradeId': str, 'Product': str, 'TradePhase': str,
                                                                        'SelfTrade': str, 'VolumeUnit': str})
    if set(frame['VolumeUnit'].unique()) - {'MWH'}:
        raise ValueError(f'{zip_path.name}: unexpected volume unit {set(frame["VolumeUnit"])}')
    keep = frame['Product'].isin(QH_PRODUCTS) & frame['TradePhase'].eq('CONT') & frame['SelfTrade'].ne('Y')
    tape = frame[keep].drop_duplicates('TradeId')
    tape = pd.DataFrame({'delivery_start': pd.to_datetime(tape['DeliveryStart'], utc=True),
                         'execution_time': pd.to_datetime(tape['ExecutionTime'], utc=True, format='ISO8601'),
                         'price_eur_per_mwh': tape['Price'].astype('float64'),
                         'volume_mwh': tape['Volume'].astype('float64')}).sort_values(['delivery_start', 'execution_time'])
    day = zip_path.name.split('-')[2]                     # Continuous_Trades-DE-YYYYMMDD-...
    out = out_dir / f'qh_cont_{day}.parquet'
    out_dir.mkdir(parents=True, exist_ok=True)
    tape.to_parquet(out, index=False)
    return dict(day=day, source=zip_path.name, rows_source=int(len(frame)), trades=int(len(tape)),
                volume_mwh=round(float(tape['volume_mwh'].sum()), 1))


def prepare_trades(src_dir, out_dir, start: str, end: str) -> list[dict]:
    """Convert all daily files with delivery day in [start, end) (YYYYMMDD strings)."""
    files = sorted(p for p in Path(src_dir).glob('Continuous_Trades-DE-*.csv.zip') if start <= p.name.split('-')[2] < end)
    log = [prepare_trade_day(p, out_dir) for p in files]
    manifest = Path(out_dir) / 'manifest.json'
    previous = json.loads(manifest.read_text(encoding='utf-8'))['days'] if manifest.exists() else []
    merged = {d['day']: d for d in previous + log}
    manifest.write_text(json.dumps(dict(created_at=datetime.now(timezone.utc).isoformat(), filters=dict(
        products=sorted(QH_PRODUCTS), trade_phase='CONT', self_trade_excluded='Y', dedup='TradeId'),
        days=[merged[k] for k in sorted(merged)]), indent=2), encoding='utf-8')
    return log


def _ns(ts) -> int:
    return pd.Timestamp(ts).as_unit('ns').value


_EMPTY = (np.array([], dtype='int64'), np.array([]), np.array([]))


class TradeTape:
    """Per-day trade tape with lazy loading. Strategies read it only through `observed_vwap` (up to `now`);
    the execution model uses `window` on trades after an order was placed."""

    def __init__(self, directory, cache_days: int = 3):
        self.directory = Path(directory)
        self.cache_days = cache_days
        self._cache: dict[str, tuple[pd.DataFrame, dict]] = {}

    def _load(self, delivery_day) -> tuple[pd.DataFrame, dict]:
        key = pd.Timestamp(delivery_day).strftime('%Y%m%d')
        if key not in self._cache:
            path = self.directory / f'qh_cont_{key}.parquet'
            frame = pd.read_parquet(path) if path.exists() else pd.DataFrame(
                columns=['delivery_start', 'execution_time', 'price_eur_per_mwh', 'volume_mwh'])
            # per product: execution times (ns, sorted), prices, volumes for fast window queries
            index = {}
            for start, g in frame.sort_values(['delivery_start', 'execution_time']).groupby('delivery_start', sort=False):
                index[_ns(start)] = (pd.DatetimeIndex(g['execution_time']).as_unit('ns').asi8,
                                     g['price_eur_per_mwh'].to_numpy(float), g['volume_mwh'].to_numpy(float))
            if len(self._cache) >= self.cache_days:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = (frame, index)
        return self._cache[key]

    def _day(self, delivery_day) -> pd.DataFrame:
        return self._load(delivery_day)[0]

    def trades(self, delivery_day, products: pd.DatetimeIndex, exec_from, exec_to) -> pd.DataFrame:
        """Trades of the given quarter-hour products executed in (exec_from, exec_to]."""
        frame = self._day(delivery_day)
        if frame.empty:
            return frame
        mask = (frame['execution_time'] > exec_from) & (frame['execution_time'] <= exec_to) & frame['delivery_start'].isin(products)
        return frame[mask]

    def window(self, delivery_day, product_start, exec_from, exec_to) -> tuple[np.ndarray, np.ndarray]:
        """Prices and volumes of one product's trades executed in (exec_from, exec_to]."""
        times, prices, volumes = self._load(delivery_day)[1].get(_ns(product_start), _EMPTY)
        lo, hi = np.searchsorted(times, [_ns(exec_from), _ns(exec_to)], side='right')
        return prices[lo:hi], volumes[lo:hi]

    def observed_vwap(self, delivery_day, products: pd.DatetimeIndex, now, lookback: pd.Timedelta,
                      latency: pd.Timedelta) -> pd.Series:
        """VWAP per product from trades already visible at `now` (executed up to now - latency)."""
        values = []
        for start in products:
            prices, volumes = self.window(delivery_day, start, now - lookback, now - latency)
            values.append(float(prices @ volumes / volumes.sum()) if volumes.sum() > 0 else np.nan)
        return pd.Series(values, index=products, dtype=float)

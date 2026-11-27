"""Clearly synthetic auction prices for offline examples and tests. Not market data."""
from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

from besslab.core.time import BERLIN, delivery_days, day_intervals, intervals, local_day_bounds, local_time
from besslab.markets.rules import auction_rules


def synthetic_fcr_prices(series_id: str, start, end, seed: int = 0, block_hours: int = 4) -> pd.DataFrame:
    """FCR capacity prices in EUR/MW per 4-hour block (roughly 30-80), published D-1 08:30. Not market data."""
    from datetime import time as dtime
    rng = np.random.default_rng(seed)
    rows = []
    for day in delivery_days(start, end):
        published = local_time(day, dtime(8, 30), -1)
        starts = [local_time(day, dtime(h)) for h in range(0, 24, block_hours)]
        ends = starts[1:] + [local_day_bounds(day)[1]]
        for s, e in zip(starts, ends):
            rows.append((series_id, s, e, published, published, published, round(float(rng.uniform(30, 80)), 2),
                         'EUR/MW per block', 1, 'synthetic'))
    return pd.DataFrame(rows, columns=['series_id', 'valid_from', 'valid_to', 'published_at', 'available_at',
                                       'ingested_at', 'value', 'unit', 'revision_id', 'availability_basis'])


def synthetic_afrr_capacity(series_id: str, start, end, seed: int = 0, block_hours: int = 4) -> pd.DataFrame:
    """aFRR capacity marginal and average prices in EUR/MW/h per 4-hour block and direction (<id>_marginal_pos, ...),
    published D-1 09:30. Not market data."""
    from datetime import time as dtime
    rng = np.random.default_rng(seed)
    rows = []
    for day in delivery_days(start, end):
        published = local_time(day, dtime(9, 30), -1)
        starts = [local_time(day, dtime(h)) for h in range(0, 24, block_hours)]
        ends = starts[1:] + [local_day_bounds(day)[1]]
        for s, e in zip(starts, ends):
            for direction, level in (('pos', 15.0), ('neg', 10.0)):
                marginal = round(float(rng.uniform(0.6, 1.6) * level), 2)
                for kind, value in (('marginal', marginal), ('average', round(0.75 * marginal, 2))):
                    rows.append((f'{series_id}_{kind}_{direction}', s, e, published, published, published, value,
                                 'EUR/MW/h', 1, 'synthetic'))
    return pd.DataFrame(rows, columns=['series_id', 'valid_from', 'valid_to', 'published_at', 'available_at',
                                       'ingested_at', 'value', 'unit', 'revision_id', 'availability_basis'])


def synthetic_afrr_setpoint(start, end, seed: int = 0, bids_per_qh: int = 30):
    """German-style aFRR setpoint (1 s, MW, + = positive aFRR; episodes of a few minutes with a smooth rise) and a
    merit order per quarter hour of 10 MW bids (POS keys 40..400 EUR/MWh paid to the provider, NEG keys -150..100)
    over [start, end) local days. Returns (setpoint, t0, MeritOrder) for besslab.adapters.afrr.AfrrSetpoint.
    Not market data."""
    from besslab.adapters.afrr import MeritOrder, merit_order_arrays
    t0 = local_day_bounds(start)[0]
    n = int((local_day_bounds(pd.Timestamp(end) - pd.Timedelta(days=1))[1] - t0).total_seconds())
    rng = np.random.default_rng(seed)
    n_ep = n // 180 + 1                                              # 3-minute episodes
    level = rng.choice([-1.0, 0.0, 1.0], n_ep, p=[0.35, 0.3, 0.35]) * rng.uniform(20, 250, n_ep)
    target = np.repeat(level, 180)[:n]
    kernel = np.ones(60) / 60                                         # one-minute smoothing: a gradual rise
    setpoint = np.convolve(target, kernel, mode='same').astype(np.float32)
    n_qh = n // 900
    q = np.repeat(np.arange(n_qh), bids_per_qh)
    books = {}
    for name, lo, hi in (('POS', 40.0, 400.0), ('NEG', -150.0, 100.0)):
        books[name] = rng.uniform(lo, hi, len(q))
    q2 = np.concatenate([q, q])
    direction = np.array(['POS'] * len(q) + ['NEG'] * len(q))
    price = np.concatenate([books['POS'], books['NEG']])
    pay = np.where(price >= 0, 'GRID_TO_PROVIDER', 'PROVIDER_TO_GRID')
    arrays = merit_order_arrays(q2, direction, np.abs(price), pay, np.full(len(q2), 10.0), n_qh)
    return setpoint, t0, MeritOrder(t0, arrays)


def synthetic_cbmp(start, end, seed: int = 0) -> tuple[np.ndarray, pd.Timestamp]:
    """aFRR cross-border marginal prices on the 4-s grid over [start, end) local days: [2, n] float32 (up, down),
    NaN when a direction is not activated (activation in persistent episodes of a few minutes). Not market data."""
    t0 = local_day_bounds(start)[0]
    n = int((local_day_bounds(pd.Timestamp(end) - pd.Timedelta(days=1))[1] - t0).total_seconds()) // 4
    rng = np.random.default_rng(seed)
    out = np.full((2, n), np.nan, dtype=np.float32)
    for row, (level, share) in enumerate(((130.0, 0.6), (70.0, 0.5))):
        episodes = np.repeat(rng.random(n // 45 + 1) < share, 45)[:n]      # 3-minute on/off episodes
        prices = level + rng.normal(0, 35, n // 45 + 1).repeat(45)[:n] + rng.normal(0, 8, n)
        out[row, episodes] = prices[episodes].astype(np.float32)
    return out, t0


def synthetic_rebap(series_id: str, start, end, seed: int = 0) -> pd.DataFrame:
    """Imbalance prices per quarter hour (around 90 EUR/MWh, occasional spikes of either sign), equal for
    long and short (<id>_long, <id>_short), available after the delivery month. Not market data."""
    t0, t1 = local_day_bounds(start)[0], local_day_bounds(pd.Timestamp(end) - pd.Timedelta(days=1))[1]
    starts = pd.date_range(t0, t1, freq='15min', inclusive='left')
    rng = np.random.default_rng(seed)
    value = np.round(rng.normal(90, 40, len(starts)) + np.where(rng.random(len(starts)) < 0.01, rng.normal(0, 800, len(starts)), 0), 2)
    available = starts[-1] + pd.Timedelta(days=31)
    frames = [pd.DataFrame({'series_id': f'{series_id}_{side}', 'valid_from': starts, 'valid_to': starts + pd.Timedelta(minutes=15),
                            'published_at': available, 'available_at': available, 'ingested_at': available, 'value': value,
                            'unit': 'EUR/MWh', 'revision_id': 1, 'availability_basis': 'synthetic'}) for side in ('long', 'short')]
    return pd.concat(frames, ignore_index=True)


def synthetic_frequency(start, end, seed: int = 0) -> tuple[np.ndarray, pd.Timestamp]:
    """One-second frequency around 50 Hz (AR(1), std about 20 mHz) over [start, end) local days. Not measured data."""
    t0 = local_day_bounds(start)[0]
    n = int((local_day_bounds(pd.Timestamp(end) - pd.Timedelta(days=1))[1] - t0).total_seconds())
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.0012, n)
    dev = np.empty(n)
    acc = 0.0
    for k in range(n):
        acc = 0.997 * acc + noise[k]
        dev[k] = acc
    return (50.0 + dev).astype(np.float32), t0


def synthetic_trade_tape(out_dir, start, end, seed: int = 0, base_seed: int = 0, trades_per_product: int = 40) -> None:
    """Quarter-hour continuous trades around the synthetic day-ahead level, executed between D-1 16:00
    local and 30 minutes before delivery, written in the TradeTape layout. Not market data."""
    from datetime import time as dtime
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hourly = synthetic_day_ahead('base', start, end, 60, seed=base_seed)
    base = pd.concat([pd.Series(r.value, index=pd.date_range(r.valid_from, r.valid_to, freq='15min', inclusive='left'))
                      for r in hourly.itertuples()])
    rng = np.random.default_rng(seed)
    sawtooth = np.array([-6.0, -2.0, 2.0, 6.0])
    for day in delivery_days(start, end):
        open_ = local_time(day, dtime(16, 0), -1)
        rows = []
        for s in day_intervals(day, 15):
            quarter = s.tz_convert(BERLIN).minute // 15
            close = s - pd.Timedelta(minutes=30)
            times = open_ + (close - open_) * np.sort(rng.random(trades_per_product))
            prices = base[s] + sawtooth[quarter] + rng.normal(0, 10, trades_per_product)
            volumes = np.round(rng.uniform(0.1, 2.0, trades_per_product), 2)
            rows += list(zip([s] * trades_per_product, times, prices, volumes))
        tape = pd.DataFrame(rows, columns=['delivery_start', 'execution_time', 'price_eur_per_mwh', 'volume_mwh'])
        tape.to_parquet(out_dir / f'qh_cont_{pd.Timestamp(day):%Y%m%d}.parquet', index=False)


def synthetic_intraday_auction(market: str, series_id: str, start, end, seed: int = 0, base_seed: int = 0) -> pd.DataFrame:
    """15-minute auction prices around the synthetic day-ahead level of the same base seed: a
    quarter-hour sawtooth within each hour plus noise; delivery window and publication per auction rules."""
    hourly = synthetic_day_ahead('base', start, end, 60, seed=base_seed)   # identical to the synthetic DA series
    base = pd.concat([pd.Series(r.value, index=pd.date_range(r.valid_from, r.valid_to, freq='15min', inclusive='left'))
                      for r in hourly.itertuples()])
    rng = np.random.default_rng(seed)
    sawtooth = np.array([-6.0, -2.0, 2.0, 6.0])
    rows = []
    for day in delivery_days(start, end):
        rules = auction_rules(market, day)
        starts = intervals(local_time(day, rules.delivery_from_local), local_day_bounds(day)[1], 15)
        quarter = (starts.tz_convert(BERLIN).minute // 15).to_numpy()
        price = base.reindex(starts).to_numpy() + sawtooth[quarter] + rng.normal(0, 8, len(starts))
        published = local_time(day, rules.publication_local, rules.publication_day_offset)
        for s, p in zip(starts, price):
            rows.append((series_id, s, s + pd.Timedelta(minutes=15), published, published, published,
                         round(float(p), 2), 'EUR/MWh', 1, 'synthetic'))
    return pd.DataFrame(rows, columns=['series_id', 'valid_from', 'valid_to', 'published_at', 'available_at',
                                       'ingested_at', 'value', 'unit', 'revision_id', 'availability_basis'])


def synthetic_day_ahead(series_id: str, start, end, resolution_minutes: int = 60, seed: int = 0,
                        publication_local: time = time(12, 45)) -> pd.DataFrame:
    """Daily shape with morning/evening peaks, a midday solar dip (sometimes negative) and noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in delivery_days(start, end):
        starts = day_intervals(day, resolution_minutes)
        hours = starts.tz_convert(BERLIN).hour + starts.tz_convert(BERLIN).minute / 60
        level = 80 + rng.normal(0, 10)
        solar = rng.uniform(40, 130)
        price = (level + 35 * np.exp(-((hours - 8) / 1.5) ** 2) + 60 * np.exp(-((hours - 19) / 1.8) ** 2)
                 - solar * np.exp(-((hours - 13) / 2.5) ** 2) + rng.normal(0, 6, len(starts)))
        published = local_time(day, publication_local, -1)
        for s, p in zip(starts, price):
            rows.append((series_id, s, s + pd.Timedelta(minutes=resolution_minutes), published, published,
                         published, round(float(p), 2), 'EUR/MWh', 1, 'synthetic'))
    return pd.DataFrame(rows, columns=['series_id', 'valid_from', 'valid_to', 'published_at', 'available_at',
                                       'ingested_at', 'value', 'unit', 'revision_id', 'availability_basis'])

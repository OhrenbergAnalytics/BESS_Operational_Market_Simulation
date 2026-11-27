"""Interactive dashboard of one simulation run: a self-contained HTML page (inline data and code, works offline).

Overview of the whole period (KPIs, revenue by market and day, cumulative result) and, for the selected day, all
dynamic quantities on one time axis: state of charge, power and reserve held, traded position by market, reserve
activation, energy and imbalance prices, aFRR energy bids against the cross-border marginal price, aFRR capacity bids
against the German auction result, and the day's revenue by market.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from besslab.experiments import load_cbmp, load_store

TEMPLATE = Path(__file__).parent / 'templates' / 'run_dashboard.html'
BERLIN = 'Europe/Berlin'
GROUP = {('fcr', 'capacity'): 'fcr', ('afrr', 'capacity'): 'afrr_cap', ('afrr', 'afrr_energy'): 'afrr_energy',
         ('day_ahead', 'energy_trade'): 'day_ahead', ('ida1', 'energy_trade'): 'ida', ('ida2', 'energy_trade'): 'ida',
         ('ida3', 'energy_trade'): 'ida', ('idc', 'energy_trade'): 'idc', ('imbalance', 'imbalance'): 'imbalance'}
MARKETS = ['fcr', 'afrr_cap', 'afrr_energy', 'day_ahead', 'ida', 'idc', 'imbalance']
LABEL = {'fcr': 'FCR capacity', 'afrr_cap': 'aFRR capacity', 'afrr_energy': 'aFRR energy', 'day_ahead': 'Day-ahead',
         'ida': 'Intraday auctions', 'idc': 'Continuous intraday', 'imbalance': 'Imbalance (reBAP)'}
TRADE_MARKETS = ['day_ahead', 'ida1', 'ida2', 'ida3', 'idc']


def _num(values) -> list:
    """JSON list with None for missing values (keeps gaps visible instead of inventing numbers)."""
    out = []
    for v in values:
        x = None if v is None else float(v)          # also numpy float32/float64
        out.append(None if x is None or not np.isfinite(x) else round(x, 4))
    return out


def _series_on(store, series_id: str, start, end, index: pd.DatetimeIndex) -> list:
    """Truth of a series repeated onto the quarter-hour index (step values per product or block); None if absent."""
    if series_id not in store.series_ids:
        return [None] * len(index)
    t = store.truth(series_id, start, end)
    out = pd.Series(np.nan, index=index)
    for vf, vt, v in zip(t.index, t['valid_to'], t['value']):      # truth() is indexed by valid_from
        out[(index >= vf) & (index < vt)] = v
    return _num(out.to_numpy())


def collect(run_dir, config_path=None) -> dict:
    """Everything the dashboard shows, from the run folder and the data of its configuration."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
    # resolved configuration of the run (variant overrides applied); data paths are relative to the experiment file
    cfg = yaml.safe_load((run_dir / 'config.resolved.yaml').read_text(encoding='utf-8'))
    if config_path is not None:
        cfg['_config_path'] = Path(config_path).resolve().as_posix()
    if not Path(cfg.get('_config_path', '')).exists():
        cfg = None                                   # data not reachable: dashboard without market prices
    tel = pd.read_csv(run_dir / 'telemetry.csv', parse_dates=['start'])
    tel = tel[tel['in_period'].astype(bool)] if 'in_period' in tel else tel
    idx = pd.DatetimeIndex(pd.to_datetime(tel['start'], utc=True))
    start, end = idx[0], idx[-1] + pd.Timedelta(minutes=15)
    local = idx.tz_convert(BERLIN)
    col = lambda name: tel[name] if name in tel else pd.Series(0.0, index=tel.index)   # markets not in the run
    day = local.strftime('%Y-%m-%d')

    cash = pd.read_csv(run_dir / 'cashflows.csv')
    cash['group'] = [GROUP.get((m, c), 'other') for m, c in zip(cash['market'], cash['category'])]
    cash['day'] = pd.to_datetime(cash['delivery_start'], utc=True).dt.tz_convert(BERLIN).dt.strftime('%Y-%m-%d')
    cash = cash[cash['day'].isin(set(day))]
    by_day = cash.pivot_table(index='day', columns='group', values='amount_eur', aggfunc='sum').reindex(sorted(set(day))).fillna(0.0)
    markets = [m for m in MARKETS if m in by_day.columns and (by_day[m].abs() > 1e-6).any()]

    efc = pd.read_csv(run_dir / 'efc_per_day.csv')
    efc = dict(zip(efc['day'].astype(str), efc['efc']))
    resolved = yaml.safe_load((run_dir / 'config.resolved.yaml').read_text(encoding='utf-8'))
    limit = (resolved.get('warranty') or {}).get('limit_efc_per_day')
    capacity = float((resolved.get('asset') or {}).get('energy_nominal_mwh', 0) or 0) or None
    power = (resolved.get('asset') or {}).get('power_discharge_mw')

    # traded position by market per quarter hour (fills of hourly products cover their four quarter hours)
    position = {m: np.zeros(len(idx)) for m in TRADE_MARKETS}
    fills_path = run_dir / 'fills.csv'
    if fills_path.exists():
        fills = pd.read_csv(fills_path)
        for m, f in fills.groupby('market'):
            if m not in position:
                continue
            for s, e, q in zip(pd.to_datetime(f['delivery_start'], utc=True), pd.to_datetime(f['delivery_end'], utc=True),
                               f['quantity_mw']):
                position[m][(idx >= s) & (idx < e)] += q

    qh = dict(t=[t.strftime('%Y-%m-%dT%H:%M') for t in local], day=list(day),
              soc=_num(100 * tel['energy_end_mwh'] / capacity) if capacity else _num(tel['energy_end_mwh']),
              soc_lo=_num(100 * tel['energy_min_mwh'] / capacity) if capacity and 'energy_min_mwh' in tel else None,
              soc_hi=_num(100 * tel['energy_max_mwh'] / capacity) if capacity and 'energy_max_mwh' in tel else None,
              schedule=_num(col('scheduled_mw')), grid=_num(col('p_grid_mw')), battery=_num(col('p_bat_mw')),
              fcr=_num(col('fcr_reserved_mw')), afrr_up=_num(col('afrr_pos_reserved_mw')),
              afrr_dn=_num(col('afrr_neg_reserved_mw')),
              fcr_act=_num(col('fcr_request_net_mwh') * 4), afrr_act_up=_num(col('afrr_pos_mwh') * 4),
              afrr_act_dn=_num(-col('afrr_neg_mwh') * 4), imbalance=_num(col('imbalance_mwh') * 4),
              bid_up=_num(col('afrr_bid_pos_eur_per_mwh')), bid_dn=_num(col('afrr_bid_neg_eur_per_mwh')),
              position={m: _num(v) for m, v in position.items() if np.any(v != 0)})

    blocks = []
    if cfg is not None:
        store, sources = load_store(cfg)
        mk = cfg['market']
        for key, m in (('da', 'day_ahead'), ('ida1', 'ida1'), ('ida2', 'ida2'), ('ida3', 'ida3')):
            if m in mk:
                qh[f'price_{key}'] = _series_on(store, mk[m]['series_id'], start, end, idx)
        reb = next((s for s in cfg['data'].values() if s.get('role') == 'imbalance_price' or 'rebap' in s['adapter']), None)
        if reb:
            qh['price_rebap'] = _series_on(store, f"{reb['series_id']}_long", start, end, idx)
        cbmp = load_cbmp(cfg)
        if cbmp is not None:
            cyc = cbmp.cycles(start, len(idx) * 900 // cbmp.cycle_s).reshape(2, len(idx), -1)
            import warnings
            with np.errstate(all='ignore'), warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)   # quarter hours without activation stay empty
                qh['cbmp_up'], qh['cbmp_dn'] = _num(np.nanmean(cyc[0], axis=1)), _num(np.nanmean(cyc[1], axis=1))
        if 'afrr' in mk:
            sid = mk['afrr']['series_id']
            awards = pd.read_csv(run_dir / 'reserve_awards.csv') if (run_dir / 'reserve_awards.csv').exists() else pd.DataFrame()
            for s in pd.date_range(start, end, freq='4h', inclusive='left'):
                row = dict(t=s.tz_convert(BERLIN).strftime('%Y-%m-%dT%H:%M'), day=s.tz_convert(BERLIN).strftime('%Y-%m-%d'))
                for d in ('pos', 'neg'):
                    for kind in ('marginal', 'average'):
                        v = _series_on(store, f'{sid}_{kind}_{d}', s, s + pd.Timedelta(hours=4), pd.DatetimeIndex([s]))[0]
                        row[f'{kind}_{d}'] = v
                    if not awards.empty:
                        a = awards[(awards['market'] == 'afrr') & (awards['direction'] == d)
                                   & (pd.to_datetime(awards['delivery_start'], utc=True) == s)]
                        mw = float(a['capacity_mw'].sum()) if len(a) else 0.0
                        row[f'mw_{d}'] = mw
                        row[f'bid_{d}'] = round(float((a['price_eur_per_mw'] / 4).mean()), 3) if len(a) else None
                fcr = _series_on(store, mk['fcr']['series_id'], s, s + pd.Timedelta(hours=4), pd.DatetimeIndex([s]))[0] \
                    if 'fcr' in mk else None
                row['fcr_price'] = fcr
                blocks.append(row)
        synthetic = [s['name'] for s in sources if 'synthetic' in str(s.get('note', '')).lower() or 'synthetic' in s['adapter']]
        if 'idc' in mk and 'synthetic' in str(mk['idc'].get('trades', '')).lower():
            synthetic.append('continuous intraday trades')
    else:
        synthetic = []

    k = manifest.get('kpis', {})
    days = []
    for d in by_day.index:
        row = {m: round(float(by_day.loc[d, m]), 2) for m in markets}
        days.append(dict(day=d, net=round(float(by_day.loc[d].sum()), 2), by_market=row, efc=round(float(efc.get(d, np.nan)), 3)
                         if d in efc else None))
    kpi = dict(net=round(float(by_day.to_numpy().sum()), 2),
               by_market={m: round(float(by_day[m].sum()), 2) for m in markets},
               efc_mean=round(float(np.nanmean([x['efc'] for x in days if x['efc'] is not None])), 3) if efc else None,
               efc_limit=limit, imbalance_mwh=round(float(col('imbalance_mwh').abs().sum()), 3),
               afrr_energy_mwh=round(float(col('afrr_pos_mwh').sum() + col('afrr_neg_mwh').sum()), 3),
               fcr_shortfall_mwh=round(float(tel['fcr_shortfall_mwh'].sum()), 4) if 'fcr_shortfall_mwh' in tel else None,
               afrr_shortfall_mwh=round(float(tel['afrr_shortfall_mwh'].sum()), 4) if 'afrr_shortfall_mwh' in tel else None,
               solver_runtime_s=k.get('solver_runtime_s'))
    return dict(title=manifest.get('run_id', run_dir.name), experiment=manifest.get('experiment', run_dir.parent.name),
                period=dict(start=local[0].strftime('%Y-%m-%d'), end=local[-1].strftime('%Y-%m-%d')),
                asset=dict(power_mw=power, energy_mwh=capacity,
                           soc_window=[100 * float((resolved.get('asset') or {}).get('soc_min', 0.0)),
                                       100 * float((resolved.get('asset') or {}).get('soc_max', 1.0))]),
                synthetic=synthetic, markets=markets, labels={m: LABEL[m] for m in MARKETS}, kpi=kpi, days=days,
                qh=qh, blocks=blocks)


def write_run_dashboard(run_dir, out_html, config_path=None, title: str | None = None) -> Path:
    data = collect(run_dir, config_path)
    raw = json.dumps(data, allow_nan=False).replace('</', '<\\/')
    page = TEMPLATE.read_text(encoding='utf-8').replace('__TITLE__', html.escape(title or 'BESS Operational Market Simulation'))
    page = page.replace('__DATA_JSON__', raw)
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding='utf-8')
    return out

"""Compact JSON digest of an experiment's results for dashboards and reports.

Reads the run folders written by besslab.experiments and aggregates per local delivery day. Adds the
day-ahead price context: daily mean and spread, and quarter-hour prices for a few example days.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from besslab.core.time import BERLIN
from besslab.experiments import load_store
from besslab.forecasting.naive import to_quarter_hours


def _local_day(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.tz_convert(BERLIN).dt.date.astype(str)


def run_period(run_dir: Path) -> tuple[pd.Timestamp, pd.Timestamp]:
    cfg = yaml.safe_load((run_dir / 'config.resolved.yaml').read_text(encoding='utf-8'))
    return pd.Timestamp(cfg['period']['start']), pd.Timestamp(cfg['period']['end'])


STRATEGY_LABEL = {'milp': 'MILP', 'perfect_foresight': 'Perfect Foresight', 'threshold': 'Schwellenwert'}
BUDGET_LABEL = {'calendar_day': 'Tagesbudget', 'annual': 'Jahresbudget', 'rolling_24h': 'gleitend 24 h', 'none': 'ohne Limit'}


def _group(manifest: dict, cfg: dict) -> dict:
    """Comparable run family (everything except the swept limit) with a readable German label."""
    strategy, budget = manifest['strategy']['name'], manifest['throughput']['budget']
    allocation = (cfg.get('strategy', {}).get('milp') or {}).get('annual_allocation') or {'type': 'pro_rata_carryover'}
    label = f'{STRATEGY_LABEL.get(strategy, strategy)} · {BUDGET_LABEL.get(budget, budget)}'
    if budget == 'annual' and strategy != 'threshold':
        if allocation.get('type') == 'shadow_price':
            label += f", Schattenpreis k={allocation.get('gain_eur_per_efc2', 20):g}"
        else:
            label += ', pro rata'
    key = manifest.get('variant') or f'{strategy}|{budget}|{allocation.get("type")}'
    asset = manifest.get('asset', {})
    power = asset.get('power_discharge_mw') or 0.0
    duration_h = asset['energy_nominal_mwh'] / power if power and 'energy_nominal_mwh' in asset else None
    return dict(key=key, label=label, strategy=strategy, budget=budget, allocation=allocation.get('type'),
                diagnostic_only=manifest['strategy']['diagnostic_only'], duration_h=duration_h)


def _group_order(group: dict) -> tuple:
    """Stable, meaningful order (and thus colours): causal before reference, daily before annual, pro rata before shadow price."""
    strategy = ['milp', 'threshold', 'perfect_foresight'].index(group['strategy']) if group['strategy'] in ('milp', 'threshold', 'perfect_foresight') else 9
    budget = ['calendar_day', 'rolling_24h', 'annual', 'none'].index(group['budget']) if group['budget'] in ('calendar_day', 'rolling_24h', 'annual', 'none') else 9
    allocation = 0 if group['allocation'] in (None, 'pro_rata_carryover') else 1
    return (group['diagnostic_only'], strategy, budget, allocation, group.get('duration_h') or 0.0, group['label'])


def build_digest(experiment_dir, example_days: list[str] | None = None, benchmark_dir=None, compare_dir=None) -> dict:
    """example_days None -> pick automatically: widest spread, lowest price, median spread.
    benchmark_dir: optional experiment with perfect foresight and constant cycle prices (lambda curve).
    compare_dir: optional experiment with the same run ids but other markets (e.g. without continuous intraday)."""
    root = Path(experiment_dir)
    summary = pd.read_csv(root / 'summary.csv')
    runs, daily, groups = [], {}, {}
    first_manifest = None
    aux_values = set()
    for row in summary.itertuples():
        run_dir = root / row.run_id
        manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
        run_cfg = yaml.safe_load((run_dir / 'config.resolved.yaml').read_text(encoding='utf-8'))
        first_manifest = first_manifest or manifest
        decisions = pd.read_csv(run_dir / 'decisions.csv')
        cash = pd.read_csv(run_dir / 'cashflows.csv')
        efc = pd.read_csv(run_dir / 'efc_per_day.csv')
        days = pd.date_range(*run_period(run_dir), freq='D', inclusive='left').strftime('%Y-%m-%d')
        net = cash.groupby(_local_day(cash['delivery_start']))['amount_eur'].sum().reindex(days, fill_value=0.0)
        efc_day = efc.set_index(efc['day'].astype(str))['efc'].reindex(days, fill_value=0.0)
        gaps = decisions['mip_gap'].dropna() if 'mip_gap' in decisions else pd.Series(dtype=float)
        group = _group(manifest, run_cfg)
        groups.setdefault(group['key'], group)
        aux_values.add(manifest['asset'].get('aux_power_mw'))
        runs.append(dict(
            run_id=row.run_id, group=group['key'], strategy=manifest['strategy']['name'],
            diagnostic_only=manifest['strategy']['diagnostic_only'],
            budget=manifest['throughput']['budget'], limit_efc_per_day=manifest['throughput']['limit_efc_per_day'],
            energy_nominal_mwh=manifest['asset']['energy_nominal_mwh'], kpis=manifest['kpis'],
            mip_gap_median=float(gaps.median()) if len(gaps) else None,
            mip_gap_p90=float(gaps.quantile(0.9)) if len(gaps) else None,
            status_counts=decisions['status'].value_counts().to_dict() if 'status' in decisions else {},
        ))
        daily[row.run_id] = dict(net_eur=[round(v, 2) for v in net], efc=[round(v, 4) for v in efc_day])
        if 'fcr' in manifest.get('markets', []):
            tel = pd.read_csv(run_dir / 'telemetry.csv', usecols=['start', 'fcr_reserved_mw', 'fcr_request_abs_mwh'])
            by = tel.groupby(_local_day(tel['start']))
            daily[row.run_id]['fcr_mw'] = [round(v, 3) for v in by['fcr_reserved_mw'].mean().reindex(days, fill_value=0.0)]
            daily[row.run_id]['fcr_activation_mwh'] = [round(v, 4) for v in by['fcr_request_abs_mwh'].sum().reindex(days, fill_value=0.0)]
        if 'afrr' in manifest.get('markets', []):
            tel = pd.read_csv(run_dir / 'telemetry.csv', usecols=['start', 'afrr_pos_reserved_mw', 'afrr_neg_reserved_mw', 'afrr_pos_mwh', 'afrr_neg_mwh'])
            by = tel.groupby(_local_day(tel['start']))
            for key, col, how in (('afrr_pos_mw', 'afrr_pos_reserved_mw', 'mean'), ('afrr_neg_mw', 'afrr_neg_reserved_mw', 'mean'),
                                  ('afrr_pos_mwh', 'afrr_pos_mwh', 'sum'), ('afrr_neg_mwh', 'afrr_neg_mwh', 'sum')):
                daily[row.run_id][key] = [round(v, 3) for v in getattr(by[col], how)().reindex(days, fill_value=0.0)]
        if 'cycle_price_eur_per_efc' in decisions and decisions['cycle_price_eur_per_efc'].fillna(0).abs().sum() > 0:
            # several auctions per day: take the first decision of the delivery day (day-ahead gate)
            first = decisions.sort_values('decided_at').drop_duplicates('day', keep='first')
            price = first.set_index(first['day'].astype(str))['cycle_price_eur_per_efc'].reindex(days)
            daily[row.run_id]['cycle_price'] = _rounded(price)

    # experiments that vary the storage duration: name it in every group label
    if len({g['duration_h'] for g in groups.values()}) > 1:
        for g in groups.values():
            g['label'] += f" · {g['duration_h']:g} h" if g['duration_h'] else ''
    cfg = yaml.safe_load((root / runs[0]['run_id'] / 'config.resolved.yaml').read_text(encoding='utf-8'))
    start, end = run_period(root / runs[0]['run_id'])
    dates = list(pd.date_range(start, end, freq='D', inclusive='left').strftime('%Y-%m-%d'))
    prices = _prices(cfg, dates)
    by_day = prices.groupby(prices.index.tz_convert(BERLIN).strftime('%Y-%m-%d'))
    spread = (by_day.max() - by_day.min()).reindex(dates)
    mean = by_day.mean().reindex(dates)
    picks = (_auto_example_days(spread, by_day.min().reindex(dates)) if example_days is None
             else [(day, 'manuell gewählt') for day in example_days])
    energy = first_manifest['asset']['energy_nominal_mwh']
    asset = dict(first_manifest['asset'])
    energies = sorted({r['energy_nominal_mwh'] for r in runs})
    if len(energies) > 1:                        # experiments that vary the storage size: list every size
        asset['energy_nominal_mwh_values'] = energies
    if len(aux_values) > 1:
        asset['aux_power_mw_values'] = sorted(v for v in aux_values if v is not None)
    return dict(
        experiment=first_manifest['experiment'], period=dict(start=str(start.date()), end_exclusive=str(end.date())),
        asset=asset, throughput_base={k: v for k, v in first_manifest['throughput'].items()
                                                        if k not in ('budget', 'limit_efc_per_day')},
        assumptions=first_manifest['assumptions'], not_modelled=first_manifest['not_modelled'],
        data_sources=[{k: s[k] for k in ('adapter', 'series_id', 'availability_basis') if k in s} for s in first_manifest['data_sources']],
        dates=dates, daily_price_spread_eur_per_mwh=_rounded(spread), daily_price_mean_eur_per_mwh=_rounded(mean),
        groups=sorted(groups.values(), key=_group_order), runs=runs, daily=daily,
        lambda_benchmark=_lambda_benchmark(benchmark_dir) if benchmark_dir else None,
        markets=first_manifest.get('markets', []),
        comparison=_comparison(compare_dir, {r['run_id'] for r in runs}) if compare_dir else None,
        example_days=[{**_example_day(root, runs, day, energy, prices), 'reason': reason} for day, reason in picks],
    )


def _comparison(compare_dir, run_ids: set[str]) -> dict:
    """KPIs of the runs with the same run id in another experiment (same period and variants, other markets)."""
    root = Path(compare_dir)
    runs, experiment, markets = [], None, []
    for manifest_path in sorted(root.glob('*/manifest.json')):
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest['run_id'] not in run_ids:
            continue
        experiment, markets = manifest['experiment'], manifest.get('markets', [])
        runs.append(dict(run_id=manifest['run_id'], kpis=manifest['kpis']))
    if not runs:
        raise ValueError(f'no run in {root} matches the run ids of this experiment')
    return dict(experiment=experiment, markets=markets, runs=runs)


def _lambda_benchmark(benchmark_dir) -> list[dict]:
    """(lambda, total EFC, net result) of perfect-foresight runs with a constant cycle price, by lambda."""
    points = []
    for manifest_path in Path(benchmark_dir).glob('*/manifest.json'):
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        cfg = yaml.safe_load((manifest_path.parent / 'config.resolved.yaml').read_text(encoding='utf-8'))
        points.append(dict(cycle_price_eur_per_efc=float((cfg['strategy'].get('milp') or {}).get('cycle_cost_eur_per_efc', 0.0)),
                           efc_total=manifest['kpis']['efc_total'], net_result_eur=manifest['kpis']['net_result_eur'],
                           days=manifest['kpis']['days']))
    return sorted(points, key=lambda p: p['cycle_price_eur_per_efc'])


def _rounded(series: pd.Series) -> list[float | None]:
    return [None if pd.isna(v) else round(float(v), 2) for v in series]


def _prices(cfg: dict, dates: list[str]) -> pd.Series:
    """Final day-ahead prices at quarter-hour resolution for the period (hourly products repeated)."""
    store, _ = load_store(cfg)
    start = pd.Timestamp(dates[0]).tz_localize(BERLIN)
    end = (pd.Timestamp(dates[-1]) + pd.Timedelta(days=1)).tz_localize(BERLIN)
    return to_quarter_hours(store.truth(cfg['market']['day_ahead']['series_id'], start, end))


def _auto_example_days(spread: pd.Series, minimum: pd.Series) -> list[tuple[str, str]]:
    picks = [(spread.idxmax(), 'größte Preisspanne'), (minimum.idxmin(), 'niedrigster Preis'),
             ((spread - spread.median()).abs().idxmin(), 'typischer Tag (mittlere Spanne)')]
    seen, out = set(), []
    for day, reason in picks:
        if day not in seen:
            seen.add(day)
            out.append((day, reason))
    return out


def _example_day(root: Path, runs: list[dict], day: str, energy_nominal_mwh: float, prices: pd.Series) -> dict:
    out = {}
    times = None
    for run in runs:
        tel = pd.read_csv(root / run['run_id'] / 'telemetry.csv')
        tel = tel[_local_day(tel['start']) == day]
        starts = pd.to_datetime(tel['start'], utc=True)
        times = list(starts.dt.tz_convert(BERLIN).dt.strftime('%H:%M'))
        energy = run.get('energy_nominal_mwh', energy_nominal_mwh)          # each run's own storage size
        out[run['run_id']] = dict(scheduled_mw=[round(v, 3) for v in tel['scheduled_mw']],
                                  soc=[round(v / energy, 4) for v in tel['energy_end_mwh']])
    price = prices.reindex(pd.DatetimeIndex(starts))
    return dict(day=day, time=times, price_eur_per_mwh=_rounded(price), runs=out)


def write_digest(experiment_dir, out_path, example_days: list[str] | None = None, benchmark_dir=None, compare_dir=None) -> Path:
    digest = build_digest(experiment_dir, example_days, benchmark_dir, compare_dir)
    out = Path(out_path)
    out.write_text(json.dumps(digest, ensure_ascii=False, separators=(',', ':'), default=str), encoding='utf-8')
    return out

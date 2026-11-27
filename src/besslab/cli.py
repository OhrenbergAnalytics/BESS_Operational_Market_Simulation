"""Command line: `besslab list CONFIG` shows sweep runs, `besslab run CONFIG` executes them."""
from __future__ import annotations

import argparse
import sys

from besslab.core.config import expand_sweep, load_experiment


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='besslab')
    sub = parser.add_subparsers(dest='command', required=True)
    show = sub.add_parser('list', help='list the runs an experiment expands to')
    show.add_argument('config')
    run = sub.add_parser('run', help='run an experiment (all sweep variants or selected ones)')
    run.add_argument('config')
    run.add_argument('--out', default='results', help='output root directory (default: results)')
    run.add_argument('--run', action='append', dest='only', help='run only this run_id (repeatable)')
    run.add_argument('--quiet', action='store_true')
    run.add_argument('--workers', type=int, default=1, help='run sweep variants in parallel processes')
    digest = sub.add_parser('digest', help='aggregate an experiment result folder into one JSON for dashboards')
    digest.add_argument('experiment_dir')
    digest.add_argument('--out', required=True)
    digest.add_argument('--example-day', action='append', dest='example_days',
                        help='local delivery day (YYYY-MM-DD) at 15-min resolution; repeatable; default: automatic choice')
    digest.add_argument('--benchmark', help='experiment folder with perfect-foresight runs at constant cycle prices')
    digest.add_argument('--compare', help='experiment folder with the same run ids but other markets (e.g. without intraday)')
    settle = sub.add_parser('settle', help='price the deviations of finished runs at the imbalance price of CONFIG (no re-simulation)')
    settle.add_argument('experiment_dir')
    settle.add_argument('config', help='experiment YAML with a data entry of adapter netztransparenz_rebap')
    dash = sub.add_parser('dashboard', help='render a digest JSON into a self-contained HTML dashboard')
    dash.add_argument('digest')
    dash.add_argument('--out', required=True)
    dash.add_argument('--title', help='page title (default derived from the markets in the digest)')
    prog = sub.add_parser('progress', help='show progress and remaining time of the runs in an experiment result folder')
    prog.add_argument('experiment_dir')
    prog.add_argument('--watch', type=int, metavar='SEC', help='refresh every SEC seconds until all runs are done or failed')
    args = parser.parse_args(argv)

    if args.command == 'progress':
        return show_progress(args.experiment_dir, args.watch)

    if args.command == 'dashboard':
        from besslab.evaluation.dashboard import write_dashboard
        print(write_dashboard(args.digest, args.out, args.title))
        return 0
    if args.command == 'digest':
        from besslab.evaluation.digest import write_digest
        print(write_digest(args.experiment_dir, args.out, args.example_days, args.benchmark, args.compare))
        return 0

    if args.command == 'settle':
        from besslab.experiments import settle_imbalance
        summary = settle_imbalance(args.experiment_dir, args.config)
        print(summary[['run_id', 'imbalance_result_eur', 'net_result_eur']].to_string(index=False))
        return 0

    if args.command == 'list':
        for variant in expand_sweep(load_experiment(args.config)):
            print(variant['run_id'])
        return 0

    from besslab.experiments import run_experiment

    def progress(day, info):
        if not args.quiet:
            print(f'  {day} {info.get("status")} bids={info.get("n_bids", 0)} t={info.get("runtime_s", "-")}', flush=True)

    summary = run_experiment(args.config, args.out, args.only, None if args.quiet else progress, args.workers)
    cols = [c for c in ['run_id', 'net_result_eur', 'efc_total', 'efc_per_day_max', 'imbalance_abs_mwh', 'decisions_failed'] if c in summary]
    print(summary[cols].to_string(index=False))
    return 0


def _hm(seconds) -> str:
    if seconds is None or seconds != seconds:
        return '-'
    seconds = int(seconds)
    return f'{seconds // 3600}:{seconds % 3600 // 60:02d} h'


FINAL_STATUS = ('done', 'failed', 'stopped')
STALE_AFTER_S = 1800          # a running simulation reports at every local midnight (about once a minute)


def format_progress(table, now=None) -> str:
    """Text table of `progress_table`: one bar per run plus the expected local end time. A run that is not finished
    but has not reported for STALE_AFTER_S is marked: its process is probably gone (killed, machine restarted)."""
    from datetime import datetime, timedelta, timezone
    if table.empty:
        return 'no run has started yet'
    now = now or datetime.now(timezone.utc)
    lines = []
    for rec in table.to_dict('records'):
        share = float(rec.get('fraction') or 0.0)
        bar = '#' * round(30 * share) + '.' * (30 - round(30 * share))
        rem = rec.get('remaining_s')
        updated = datetime.fromisoformat(rec['updated_at']) if rec.get('updated_at') else None
        status = rec['status']
        if status not in FINAL_STATUS and updated and (now - updated).total_seconds() > STALE_AFTER_S:
            status = f'NO UPDATE since {updated.astimezone():%d.%m. %H:%M} (process gone?)'
            rem = None
        has_rem = rem is not None and rem == rem
        end = (updated.astimezone() + timedelta(seconds=rem)).strftime('%d.%m. %H:%M') if has_rem and updated else '-'
        lines.append(f'{rec["run_id"]:<24} [{bar}] {100 * share:5.1f} %  {str(rec.get("day") or ""):<10}  '
                     f'elapsed {_hm(rec.get("elapsed_s")):>8}  remaining {_hm(rem):>8}  end {end:<12} {status}'
                     + (f'  {rec["error"]}' if rec.get('error') else ''))
    return '\n'.join(lines)


def show_progress(experiment_dir, watch: int | None) -> int:
    import os
    import time
    from datetime import datetime
    from besslab.experiments import progress_table
    while True:
        table = progress_table(experiment_dir)
        text = format_progress(table)
        if watch:
            os.system('cls' if os.name == 'nt' else 'clear')
            print(f'{experiment_dir}   {datetime.now():%d.%m.%Y %H:%M:%S}   (Ctrl+C to stop)\n')
        print(text, flush=True)
        finished = not table.empty and table['status'].isin(FINAL_STATUS).all()
        if not watch or finished:
            return 0
        time.sleep(watch)


if __name__ == '__main__':
    sys.exit(main())

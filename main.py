"""Run the demo: simulate one week of a 1 MW / 2 MWh BESS in all German energy and reserve markets and open the dashboard.

    python main.py                    simulate (about 20 minutes, progress shown in the terminal) and open the dashboard
    python main.py --dashboard-only   rebuild and open the dashboard of the last simulation
    python main.py --config configs/epex_template.yaml   run with your own EPEX SPOT data (see README)

Results are written to results/<experiment>/<variant>/ (telemetry, fills, cash flows, decisions, KPIs), the dashboard to
results/<experiment>/dashboard.html.
"""
from __future__ import annotations

import argparse
import sys
import time
import webbrowser
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

from besslab.core.config import expand_sweep, load_experiment  # noqa: E402
from besslab.evaluation.run_dashboard import write_run_dashboard  # noqa: E402
from besslab.experiments import run_experiment  # noqa: E402


class ProgressBar:
    """One-line progress display in the terminal: share of strategy decisions done, elapsed and remaining time."""

    def __init__(self, cfg: dict):
        days = (pd.Timestamp(str(cfg['period']['end'])) - pd.Timestamp(str(cfg['period']['start']))).days
        auctions = sum(m in cfg['market'] for m in ('fcr', 'afrr', 'day_ahead', 'ida1', 'ida2', 'ida3'))
        idc = cfg['market'].get('idc')
        per_day = auctions + (24 * 60 // int(idc.get('cadence_min', 120)) if idc else 0)
        self.total, self.done, self.t0 = max(days * per_day, 1), 0, time.time()

    def __call__(self, day, info) -> None:
        self.done += 1
        share = min(self.done / self.total, 1.0)
        elapsed = time.time() - self.t0
        remaining = elapsed / share * (1 - share) if share > 0.02 else None
        bar = '#' * int(30 * share) + '-' * (30 - int(30 * share))
        rest = f'remaining ~{remaining / 60:.0f} min' if remaining is not None else 'estimating ...'
        line = f'\r[{bar}] {100 * share:3.0f} %  {day} {info.get("market", ""):<9} elapsed {elapsed // 60:.0f}:{elapsed % 60:02.0f}  {rest}'
        print(line.ljust(100), end='', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description='BESS market simulation demo')
    ap.add_argument('--config', default=str(ROOT / 'configs' / 'demo.yaml'))
    ap.add_argument('--out', default=str(ROOT / 'results'))
    ap.add_argument('--dashboard-only', action='store_true', help='skip the simulation, rebuild the dashboard')
    ap.add_argument('--no-browser', action='store_true')
    args = ap.parse_args()

    config = Path(args.config).resolve()
    experiment = load_experiment(config)
    name = experiment['config']['name']
    run_ids = [v['run_id'] for v in expand_sweep(experiment)]
    out = Path(args.out).resolve()
    if not args.dashboard_only:
        print(f'Simulating {name} ({experiment["config"]["period"]["start"]} to {experiment["config"]["period"]["end"]}), '
              'this takes about 20 minutes ...')
        t0 = time.time()
        run_experiment(config, out_root=out, progress=ProgressBar(experiment['config']))
        print(f'\nSimulation finished in {(time.time() - t0) / 60:.1f} min.')
    run_dir = out / name / run_ids[0]
    if not (run_dir / 'telemetry.csv').exists():
        raise SystemExit(f'No results in {run_dir}; run without --dashboard-only first.')
    html = write_run_dashboard(run_dir, out / name / 'dashboard.html', config_path=config)
    print(f'Dashboard: {html}')
    if not args.no_browser:
        webbrowser.open(html.as_uri())


if __name__ == '__main__':
    main()

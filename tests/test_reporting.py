"""Experiment -> digest -> dashboard chain on a tiny synthetic sweep (threshold strategy, no solver)."""
import json

import pytest
import yaml

from besslab.evaluation.dashboard import write_dashboard
from besslab.evaluation.digest import build_digest
from besslab.experiments import run_experiment


def test_experiment_digest_dashboard(tmp_path):
    cfg = dict(
        name='mini', period={'start': '2025-03-12', 'end': '2025-03-15'},
        asset=dict(energy_nominal_mwh=2.0, soc_min=0.1, soc_max=0.9, initial_soc=0.5, power_charge_mw=1.0, power_discharge_mw=1.0,
                   grid_import_limit_mw=1.0, grid_export_limit_mw=1.0, eta_conv=0.975, eta_cell=0.975,
                   aux_power_mw={'value': 0.005, 'status': 'assumption', 'note': 'test'}),
        warranty={'budget': 'calendar_day', 'limit_efc_per_day': 1.0},
        data={'day_ahead': {'adapter': 'synthetic', 'series_id': 'syn', 'start': '2025-03-01', 'end': '2025-03-16', 'seed': 1}},
        market={'day_ahead': {'series_id': 'syn'}},
        strategy={'type': 'threshold'},
        sweep={'warranty.limit_efc_per_day': [1.0, 2.0]},
    )
    path = tmp_path / 'mini.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    summary = run_experiment(path, tmp_path / 'out')
    assert list(summary['run_id']) == ['limit_efc_per_day=1.0', 'limit_efc_per_day=2.0']

    digest = build_digest(tmp_path / 'out' / 'mini', example_days=['2025-03-13'])
    assert digest['dates'] == ['2025-03-12', '2025-03-13', '2025-03-14']
    assert len(digest['daily_price_spread_eur_per_mwh']) == 3 and len(digest['daily_price_mean_eur_per_mwh']) == 3
    run = digest['runs'][0]
    assert sum(digest['daily'][run['run_id']]['net_eur']) == pytest.approx(run['kpis']['net_result_eur'], abs=0.05)
    assert 'asset.aux_power_mw' in digest['assumptions']
    example = digest['example_days'][0]
    assert len(example['runs'][run['run_id']]['soc']) == 96 and len(example['price_eur_per_mwh']) == 96
    assert None not in example['price_eur_per_mwh']
    assert len(build_digest(tmp_path / 'out' / 'mini')['example_days']) >= 1   # automatic choice
    # comparison with another experiment holding the same run ids (here: itself)
    compared = build_digest(tmp_path / 'out' / 'mini', example_days=['2025-03-13'], compare_dir=tmp_path / 'out' / 'mini')['comparison']
    assert compared['experiment'] == 'mini' and {r['run_id'] for r in compared['runs']} == set(summary['run_id'])
    with pytest.raises(ValueError):
        build_digest(tmp_path / 'out' / 'mini', compare_dir=tmp_path)

    digest_path = tmp_path / 'digest.json'
    digest_path.write_text(json.dumps(digest), encoding='utf-8')
    html = write_dashboard(digest_path, tmp_path / 'dash.html').read_text(encoding='utf-8')
    assert '__DIGEST_JSON__' not in html and '"experiment": "mini"' in html


def test_digest_with_several_storage_sizes(tmp_path):
    """Storage duration in the group labels, every size and auxiliary load in the header, SOC per run's own size."""
    cfg = dict(
        name='sizes', period={'start': '2025-03-12', 'end': '2025-03-14'},
        asset=dict(energy_nominal_mwh=2.0, soc_min=0.1, soc_max=0.9, initial_soc=0.5, power_charge_mw=1.0, power_discharge_mw=1.0,
                   grid_import_limit_mw=1.0, grid_export_limit_mw=1.0, eta_conv=0.975, eta_cell=0.975, aux_power_mw=0.005),
        warranty={'budget': 'calendar_day', 'limit_efc_per_day': 1.0},
        data={'day_ahead': {'adapter': 'synthetic', 'series_id': 'syn', 'start': '2025-03-01', 'end': '2025-03-16', 'seed': 1}},
        market={'day_ahead': {'series_id': 'syn'}},
        strategy={'type': 'threshold'},
        variants=[{'name': 'klein', 'asset.energy_nominal_mwh': 1.0, 'asset.aux_power_mw': 0.0025},
                  {'name': 'gross', 'asset.energy_nominal_mwh': 4.0, 'asset.aux_power_mw': 0.01}],
    )
    path = tmp_path / 'sizes.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    run_experiment(path, tmp_path / 'out')
    digest = build_digest(tmp_path / 'out' / 'sizes', example_days=['2025-03-13'])
    assert sorted(g['label'][-4:] for g in digest['groups']) == [' 1 h', ' 4 h']
    assert digest['asset']['energy_nominal_mwh_values'] == [1.0, 4.0]
    assert digest['asset']['aux_power_mw_values'] == [0.0025, 0.01]
    for run in digest['runs']:
        soc = digest['example_days'][0]['runs'][run['run_id']]['soc']
        assert 0.1 - 1e-6 <= min(soc) and max(soc) <= 0.9 + 1e-6          # normalised by the run's own size

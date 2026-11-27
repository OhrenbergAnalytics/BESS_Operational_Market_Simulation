"""Experiment configuration: provenance, sweeps, run ids, validation."""
from pathlib import Path

import pytest
import yaml

from besslab.core.config import build_asset, build_throughput, expand_sweep, load_experiment

ROOT = Path(__file__).resolve().parents[1]


def test_reference_configs_load_and_expand():
    exp = load_experiment(ROOT / 'configs/experiments/synthetic_demo.yaml')
    asset, spec = build_asset(exp['config']), build_throughput(exp['config'])
    assert (asset.energy_nominal_mwh, asset.soc_min, asset.soc_max) == (2.0, 0.1, 0.9)
    assert exp['provenance']['asset.eta_cell']['status'] == 'assumption'
    runs = expand_sweep(exp)
    assert [r['run_id'] for r in runs] == ['limit_efc_per_day=1.0__type=milp', 'limit_efc_per_day=1.0__type=threshold',
                                           'limit_efc_per_day=2.0__type=milp', 'limit_efc_per_day=2.0__type=threshold']
    assert runs[2]['config']['warranty']['limit_efc_per_day'] == 2.0
    assert runs[2]['provenance']['warranty.limit_efc_per_day']['status'] == 'sweep'


def _experiment(tmp_path, asset_extra=None, sweep=None):
    asset = yaml.safe_load((ROOT / 'configs/assets/reference_1mw_2mwh.yaml').read_text(encoding='utf-8'))
    asset.update(asset_extra or {})
    cfg = dict(name='t', period={'start': '2025-03-01', 'end': '2025-03-02'}, asset=asset,
               warranty={'budget': 'calendar_day', 'limit_efc_per_day': 1.0}, sweep=sweep or {})
    path = tmp_path / 'exp.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    return load_experiment(path)


def test_unknown_asset_parameter_is_rejected(tmp_path):
    exp = _experiment(tmp_path, {'eta_celll': 0.9})
    with pytest.raises(ValueError, match='Unknown asset parameters'):
        build_asset(exp['config'])


def test_run_ids_are_file_system_safe(tmp_path):
    exp = _experiment(tmp_path, sweep={'period': [{'start': '2025-01-08', 'end': '2025-01-29'}], 'warranty.budget': ['rolling_24h']})
    assert expand_sweep(exp)[0]['run_id'] == 'period=2025-01-08_2025-01-29__budget=rolling_24h'


def test_named_variants_times_sweep(tmp_path):
    exp = _experiment(tmp_path, sweep={'warranty.limit_efc_per_day': [1.0, 2.0]})
    exp['variants'] = [{'name': 'tag', 'warranty.budget': 'calendar_day'},
                       {'name': 'jahr_schatten', 'warranty.budget': 'annual', 'strategy.milp.annual_allocation.type': 'shadow_price'}]
    runs = expand_sweep(exp)
    assert [r['run_id'] for r in runs] == ['tag__limit_efc_per_day=1.0', 'tag__limit_efc_per_day=2.0',
                                           'jahr_schatten__limit_efc_per_day=1.0', 'jahr_schatten__limit_efc_per_day=2.0']
    assert runs[3]['config']['strategy']['milp']['annual_allocation']['type'] == 'shadow_price'
    assert runs[3]['config']['warranty'] == {'budget': 'annual', 'limit_efc_per_day': 2.0}


def test_extends_deep_overrides_base(tmp_path):
    base = dict(name='base', period={'start': '2025-01-01', 'end': '2026-01-01'},
                warranty={'budget': 'calendar_day', 'limit_efc_per_day': {'value': 2.0, 'status': 'definition'}},
                market={'idc': {'latency_s': {'value': 5, 'status': 'assumption', 'note': 'n'}, 'participation': 0.1}},
                sweep={'warranty.limit_efc_per_day': [1.0, 2.0]})
    (tmp_path / 'base.yaml').write_text(yaml.safe_dump(base), encoding='utf-8')
    child = dict(extends='base.yaml', name='pilot', period={'end': '2025-02-01'}, market={'idc': {'latency_s': 0}})
    (tmp_path / 'pilot.yaml').write_text(yaml.safe_dump(child), encoding='utf-8')
    exp = load_experiment(tmp_path / 'pilot.yaml')
    cfg = exp['config']
    assert cfg['name'] == 'pilot' and cfg['period'] == {'start': '2025-01-01', 'end': '2025-02-01'}
    assert cfg['market']['idc'] == {'latency_s': 0, 'participation': 0.1}       # leaf replaced, sibling kept
    assert 'market.idc.latency_s' not in exp['provenance'] and exp['provenance']['warranty.limit_efc_per_day']['status'] == 'definition'
    assert exp['sweep'] == {'warranty.limit_efc_per_day': [1.0, 2.0]}           # inherited when not overridden
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'x.yaml').write_text(yaml.safe_dump({'extends': '../base.yaml', 'name': 'x'}), encoding='utf-8')
    with pytest.raises(ValueError, match='same folder'):
        load_experiment(tmp_path / 'sub' / 'x.yaml')


def test_invalid_warranty_value_is_rejected(tmp_path):
    exp = _experiment(tmp_path, sweep={'warranty.budget': ['weekly']})
    with pytest.raises(ValueError, match='budget'):
        build_throughput(expand_sweep(exp)[0]['config'])


def test_partial_foresight_replaces_only_the_chosen_group(synthetic_store):
    from besslab.experiments import build_forecasts
    from besslab.forecasting.naive import TruthForecast
    cfg = {'market': {'day_ahead': {'series_id': 'syn'}, 'fcr': {'series_id': 'fcr'}},
           'strategy': {'forecast': {'lookback_days': 7}, 'foresight': ['reserve']}}
    fc = build_forecasts(cfg, synthetic_store, perfect=False)
    assert isinstance(fc['fcr'], TruthForecast) and not fc['day_ahead'].uses_future_information
    cfg['strategy']['foresight'] = ['energy_auctions']
    fc = build_forecasts(cfg, synthetic_store, perfect=False)
    assert isinstance(fc['day_ahead'], TruthForecast) and not fc['fcr'].uses_future_information
    cfg['strategy']['foresight'] = ['prices']
    with pytest.raises(ValueError, match='foresight'):
        build_forecasts(cfg, synthetic_store, perfect=False)

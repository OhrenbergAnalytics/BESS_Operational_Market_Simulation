"""Prepared data (adapter series_parquet) as used by the public demo, and removal of data entries via extends."""
import pandas as pd
import pytest
import yaml

from besslab.adapters.synthetic import synthetic_day_ahead, synthetic_rebap
from besslab.core.config import load_experiment
from besslab.experiments import imbalance_prices, is_imbalance_source, load_store


def _config(tmp_path, data):
    path = tmp_path / 'exp.yaml'
    path.write_text(yaml.safe_dump(dict(name='p', period={'start': '2025-03-03', 'end': '2025-03-05'}, data=data)), encoding='utf-8')
    cfg = load_experiment(path)['config']
    return cfg


def test_series_parquet_loads_canonical_records_and_filters(tmp_path):
    records = pd.concat([synthetic_day_ahead('da', '2025-03-01', '2025-03-06', 60, seed=1),
                         synthetic_rebap('rebap', '2025-03-01', '2025-03-06', seed=2)], ignore_index=True)
    records.to_parquet(tmp_path / 'series.parquet', index=False)
    cfg = _config(tmp_path, {
        'prices': {'adapter': 'series_parquet', 'path': 'series.parquet', 'series_ids': ['da']},
        'imbalance_price': {'adapter': 'series_parquet', 'role': 'imbalance_price', 'series_id': 'rebap',
                            'path': 'series.parquet', 'series_ids': ['rebap_long', 'rebap_short']}})
    store, sources = load_store(cfg)
    assert store.series_ids == ['da', 'rebap_long', 'rebap_short']
    expected = records[records['series_id'] == 'da'].sort_values('valid_from')['value'].to_numpy()
    assert (store.records('da')['value'].to_numpy() == expected).all()
    assert is_imbalance_source(cfg['data']['imbalance_price']) and not is_imbalance_source(cfg['data']['prices'])
    long, short = imbalance_prices(cfg, store)
    assert len(long) == 2 * 96 and long.notna().all() and (long.to_numpy() == short.to_numpy()).all()


def test_series_parquet_rejects_missing_series(tmp_path):
    synthetic_day_ahead('da', '2025-03-01', '2025-03-03', 60).to_parquet(tmp_path / 's.parquet', index=False)
    cfg = _config(tmp_path, {'x': {'adapter': 'series_parquet', 'path': 's.parquet', 'series_ids': ['da', 'fcr']}})
    with pytest.raises(ValueError, match='fcr'):
        load_store(cfg)


def test_run_dashboard_from_a_finished_run(tmp_path):
    import json
    from besslab.evaluation.run_dashboard import write_run_dashboard
    from besslab.experiments import run_experiment
    cfg = dict(
        name='dash', period={'start': '2025-03-12', 'end': '2025-03-14'},
        asset=dict(energy_nominal_mwh=2.0, soc_min=0.1, soc_max=0.9, initial_soc=0.5, power_charge_mw=1.0, power_discharge_mw=1.0,
                   grid_import_limit_mw=1.0, grid_export_limit_mw=1.0, eta_conv=0.975, eta_cell=0.975, aux_power_mw=0.005),
        warranty={'budget': 'calendar_day', 'limit_efc_per_day': 1.0},
        data={'day_ahead': {'adapter': 'synthetic', 'series_id': 'syn', 'start': '2025-03-01', 'end': '2025-03-15', 'seed': 1},
              'imbalance_price': {'adapter': 'synthetic_rebap', 'series_id': 'rebap', 'start': '2025-03-01', 'end': '2025-03-15'}},
        market={'day_ahead': {'series_id': 'syn'}},
        strategy={'type': 'threshold'},
        variants=[{'name': 'only'}],
    )
    path = tmp_path / 'dash.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    run_experiment(path, tmp_path / 'out')
    out = write_run_dashboard(tmp_path / 'out' / 'dash' / 'only', tmp_path / 'd.html', config_path=path)
    page = out.read_text(encoding='utf-8')
    data = json.loads(page.split('const D = ', 1)[1].split(';\nconst css', 1)[0])
    assert [d['day'] for d in data['days']] == ['2025-03-12', '2025-03-13']
    assert len(data['qh']['soc']) == 2 * 96 and len(data['qh']['price_da']) == 2 * 96
    assert data['synthetic'] and 'day_ahead' in data['markets']
    assert abs(data['kpi']['net'] - sum(d['net'] for d in data['days'])) < 0.05     # values rounded to cents


def test_extends_null_removes_a_data_entry(tmp_path):
    base = dict(name='base', period={'start': '2025-03-03', 'end': '2025-03-05'},
                data={'a': {'adapter': 'synthetic', 'series_id': 'a'}, 'b': {'adapter': 'synthetic', 'series_id': 'b'}})
    (tmp_path / 'base.yaml').write_text(yaml.safe_dump(base), encoding='utf-8')
    (tmp_path / 'child.yaml').write_text(yaml.safe_dump({'extends': 'base.yaml', 'data': {'a': None}}), encoding='utf-8')
    assert list(load_experiment(tmp_path / 'child.yaml')['config']['data']) == ['b']

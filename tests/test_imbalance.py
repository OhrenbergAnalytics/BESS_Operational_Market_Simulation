"""Imbalance settlement: reBAP adapter on a synthetic file in the provider layout, sign convention,
and pricing of finished runs without re-simulation."""
import json

import pandas as pd
import pytest
import yaml

from besslab.adapters.netztransparenz import read_rebap
from besslab.settlement.book import imbalance_cashflows

HEADER = 'Datum;Zeitzone;von;bis;Einheit;reBAP unterdeckt;reBAP ueberdeckt\n'


def test_rebap_adapter_reads_provider_layout(tmp_path):
    path = tmp_path / 'reBAP unterdeckt [synthetic].csv'
    path.write_text(HEADER + '31.12.2024;UTC;23:45;00:00;EUR/MWh;100,50;99,50\n'
                             '01.01.2025;UTC;00:00;00:15;EUR/MWh;-1234,25;-1234,25\n'
                             '01.01.2025;UTC;00:15;00:30;EUR/MWh;;7,00\n', encoding='utf-8')
    rec = read_rebap(path, 'rebap')
    short = rec[rec['series_id'] == 'rebap_short'].set_index('valid_from')['value']
    long = rec[rec['series_id'] == 'rebap_long'].set_index('valid_from')['value']
    assert short[pd.Timestamp('2024-12-31 23:45', tz='UTC')] == 100.5 and long[pd.Timestamp('2024-12-31 23:45', tz='UTC')] == 99.5
    assert short[pd.Timestamp('2025-01-01 00:00', tz='UTC')] == -1234.25
    assert len(short) == 2 and len(long) == 3                      # the empty cell stays missing, not 0
    # settlement price, strategies must not see it during the delivery month
    assert (rec['available_at'] >= pd.Timestamp('2025-01-01', tz='Europe/Berlin')).all()


def test_rebap_adapter_rejects_other_time_zone(tmp_path):
    path = tmp_path / 'rebap.csv'
    path.write_text(HEADER + '01.01.2025;CET;00:00;00:15;EUR/MWh;1,00;1,00\n', encoding='utf-8')
    with pytest.raises(ValueError):
        read_rebap(path, 'rebap')


def test_imbalance_cashflow_signs():
    starts = pd.date_range('2025-03-01 00:00', periods=4, freq='15min', tz='UTC')
    tel = pd.DataFrame(dict(start=starts, imbalance_mwh=[0.1, -0.2, 0.0, -0.1], in_period=[True, True, True, False]))
    long = pd.Series([50.0, 60.0, 70.0, 80.0], index=starts)
    short = pd.Series([55.0, 65.0, 75.0, 85.0], index=starts)
    cash = imbalance_cashflows(tel, long, short)
    assert list(cash['amount_eur'].round(6)) == [5.0, -13.0]      # long credited at the long price, short pays the short price
    with pytest.raises(ValueError):
        imbalance_cashflows(tel, long.iloc[1:], short.iloc[1:])    # missing price is an error, never 0


def test_settle_finished_runs_matches_simulation(tmp_path):
    from besslab.experiments import run_experiment, settle_imbalance
    cfg = dict(
        name='mini', period={'start': '2025-03-12', 'end': '2025-03-14'},
        asset=dict(energy_nominal_mwh=2.0, soc_min=0.1, soc_max=0.9, initial_soc=0.5, power_charge_mw=1.0, power_discharge_mw=1.0,
                   grid_import_limit_mw=1.0, grid_export_limit_mw=1.0, eta_conv=0.975, eta_cell=0.975, aux_power_mw=0.005),
        warranty={'budget': 'calendar_day', 'limit_efc_per_day': 1.0},
        data={'day_ahead': {'adapter': 'synthetic', 'series_id': 'syn', 'start': '2025-03-01', 'end': '2025-03-15', 'seed': 1}},
        market={'day_ahead': {'series_id': 'syn'}},
        strategy={'type': 'threshold'},
    )
    plain = tmp_path / 'plain.yaml'
    plain.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    priced_cfg = {**cfg, 'name': 'mini_priced',
                  'data': {**cfg['data'], 'imbalance_price': {'adapter': 'synthetic_rebap', 'series_id': 'rebap',
                                                              'start': '2025-03-01', 'end': '2025-03-15', 'seed': 2}}}
    priced = tmp_path / 'priced.yaml'
    priced.write_text(yaml.safe_dump(priced_cfg, sort_keys=False), encoding='utf-8')
    run_experiment(plain, tmp_path / 'out')
    direct = run_experiment(priced, tmp_path / 'out')
    assert direct['imbalance_priced'].all()

    # threshold strategy: the aux load is not traded, so there are deviations to price
    settled = settle_imbalance(tmp_path / 'out' / 'mini', priced)
    settle_imbalance(tmp_path / 'out' / 'mini', priced)            # idempotent
    again = pd.read_csv(tmp_path / 'out' / 'mini' / 'summary.csv')
    assert again['net_result_eur'].iloc[0] == pytest.approx(settled['net_result_eur'].iloc[0])
    assert settled['imbalance_result_eur'].iloc[0] == pytest.approx(direct['imbalance_result_eur'].iloc[0])
    assert settled['net_result_eur'].iloc[0] == pytest.approx(direct['net_result_eur'].iloc[0])
    manifest = json.loads(next((tmp_path / 'out' / 'mini').glob('*/manifest.json')).read_text(encoding='utf-8'))
    assert manifest['kpis']['imbalance_priced'] and manifest['imbalance_settlement']
    assert not any(n.startswith('imbalance settlement price') for n in manifest['not_modelled'])


def test_parallel_runs_write_progress_files(tmp_path):
    """Every run (also in worker processes) leaves a progress.json that `besslab progress` turns into a table."""
    from besslab.cli import format_progress
    from besslab.experiments import progress_table, run_experiment
    cfg = dict(
        name='prog', period={'start': '2025-03-12', 'end': '2025-03-14'},
        asset=dict(energy_nominal_mwh=2.0, soc_min=0.1, soc_max=0.9, initial_soc=0.5, power_charge_mw=1.0, power_discharge_mw=1.0,
                   grid_import_limit_mw=1.0, grid_export_limit_mw=1.0, eta_conv=0.975, eta_cell=0.975, aux_power_mw=0.005),
        warranty={'budget': 'calendar_day', 'limit_efc_per_day': 1.0},
        data={'day_ahead': {'adapter': 'synthetic', 'series_id': 'syn', 'start': '2025-03-01', 'end': '2025-03-15', 'seed': 1}},
        market={'day_ahead': {'series_id': 'syn'}},
        strategy={'type': 'threshold'},
        sweep={'warranty.limit_efc_per_day': [0.5, 1.0]},
    )
    path = tmp_path / 'prog.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    run_experiment(path, tmp_path / 'out', workers=2)
    table = progress_table(tmp_path / 'out' / 'prog')
    assert sorted(table['run_id']) == ['limit_efc_per_day=0.5', 'limit_efc_per_day=1.0']
    assert (table['status'] == 'done').all() and (table['fraction'] == 1.0).all() and (table['remaining_s'] == 0).all()
    assert 'limit_efc_per_day=0.5' in format_progress(table) and '100.0 %' in format_progress(table)


def test_progress_marks_a_running_entry_without_updates_as_stale():
    """A killed run cannot write its final status; the display must not keep showing it as running."""
    from datetime import datetime, timedelta, timezone
    import pandas as pd
    from besslab.cli import format_progress
    now = datetime(2026, 11, 24, 17, 40, tzinfo=timezone.utc)
    rows = [dict(run_id='alive', status='running', day='2025-03-01', fraction=0.2, elapsed_s=600, remaining_s=2400, error=None,
                 updated_at=(now - timedelta(minutes=2)).isoformat()),
            dict(run_id='gone', status='running', day='2025-02-14', fraction=0.12, elapsed_s=3100, remaining_s=22000, error=None,
                 updated_at=(now - timedelta(hours=1)).isoformat()),
            dict(run_id='finished', status='done', day=None, fraction=1.0, elapsed_s=9000, remaining_s=0, error=None,
                 updated_at=(now - timedelta(hours=5)).isoformat())]
    text = format_progress(pd.DataFrame(rows), now=now).splitlines()
    assert 'running' in text[0] and 'NO UPDATE' not in text[0]
    assert 'NO UPDATE since' in text[1] and 'remaining        -' in text[1]
    assert text[2].rstrip().endswith('done')


def test_progress_file_held_open_by_a_reader_does_not_stop_the_run(tmp_path):
    from besslab.experiments import RunProgress
    tracker = RunProgress(tmp_path, 'r')
    tracker.write('running', '2025-01-01', 0.1)
    with open(tmp_path / 'progress.json', encoding='utf-8'):        # a display reading at the wrong moment
        tracker.write('running', '2025-01-02', 0.2)                  # must not raise
    tracker.write('done', fraction=1.0)
    assert '"done"' in (tmp_path / 'progress.json').read_text(encoding='utf-8')


def test_rerun_of_one_variant_keeps_the_other_summary_rows(tmp_path):
    from besslab.experiments import run_experiment
    cfg = dict(
        name='rerun', period={'start': '2025-03-12', 'end': '2025-03-13'},
        asset=dict(energy_nominal_mwh=2.0, soc_min=0.1, soc_max=0.9, initial_soc=0.5, power_charge_mw=1.0, power_discharge_mw=1.0,
                   grid_import_limit_mw=1.0, grid_export_limit_mw=1.0, eta_conv=0.975, eta_cell=0.975, aux_power_mw=0.005),
        warranty={'budget': 'calendar_day', 'limit_efc_per_day': 1.0},
        data={'day_ahead': {'adapter': 'synthetic', 'series_id': 'syn', 'start': '2025-03-01', 'end': '2025-03-15', 'seed': 1}},
        market={'day_ahead': {'series_id': 'syn'}},
        strategy={'type': 'threshold'},
        sweep={'warranty.limit_efc_per_day': [0.5, 1.0]},
    )
    path = tmp_path / 'rerun.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    run_experiment(path, tmp_path / 'out')
    run_experiment(path, tmp_path / 'out', only=['limit_efc_per_day=0.5'])
    summary = pd.read_csv(tmp_path / 'out' / 'rerun' / 'summary.csv')
    assert list(summary['run_id']) == ['limit_efc_per_day=0.5', 'limit_efc_per_day=1.0']

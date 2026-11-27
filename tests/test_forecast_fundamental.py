"""ENTSO-E forecast adapter and the residual-load price forecast (synthetic content in the provider layout)."""
import numpy as np
import pandas as pd
import pytest

from besslab.adapters.entsoe import DE_LU, read_load_forecast, read_wind_solar_forecast
from besslab.data.store import SeriesStore
from besslab.forecasting.fundamental import ResidualLoadRegressionForecast

HEADER_LOAD = 'DateTime(UTC)\tResolutionCode\tAreaCode\tAreaDisplayName\tAreaTypeCode\tAreaMapCode\tTotalLoad[MW]\tUpdateTime(UTC)\n'
HEADER_WS = ('DateTime(UTC)\tResolutionCode\tAreaCode\tAreaDisplayName\tAreaTypeCode\tAreaMapCode\tProductionType\t'
             'DayAheadGenerationForecast[MW]\tIntradayGenerationForecast[MW]\tCurrentGenerationForecast[MW]\tUpdateTime(UTC)\n')


def _write_load(path, times, values):
    lines = [HEADER_LOAD]
    for i, t in enumerate(times):
        lines.append(f'{t:%Y-%m-%d %H:%M:%S}\tPT15M\t{DE_LU}\tDE-LU\tBZN\tDE_LU\t{values[i]}\t2025-10-01 00:00:00\n')
        lines.append(f'{t:%Y-%m-%d %H:%M:%S}\tPT15M\tOTHER\tXX\tBZN\tXX\t1.0\t2025-10-01 00:00:00\n')
    path.write_text(''.join(lines), encoding='utf-8')


def _write_ws(path, start, periods, solar, wind, intraday_missing_at=None):
    lines = [HEADER_WS]
    for i, t in enumerate(pd.date_range(start, periods=periods, freq='15min')):
        for name, v in (('Solar', solar[i]), ('Wind Onshore', wind[i]), ('Wind Offshore', 0.0)):
            ida = '' if (intraday_missing_at == i and name == 'Solar') else v + 1
            lines.append(f'{t:%Y-%m-%d %H:%M:%S}\tPT15M\t{DE_LU}\tDE-LU\tBZN\tDE_LU\t{name}\t{v}\t{ida}\t\t2025-10-01 00:00:00\n')
    path.write_text(''.join(lines), encoding='utf-8')


def test_load_forecast_availability_rule_and_dst(tmp_path):
    path = tmp_path / '2025_03_DayAheadTotalLoadForecast_6.1.B_r3.csv'
    times = pd.date_range('2025-03-29 23:00', periods=4, freq='15min').append(pd.date_range('2025-03-30 22:00', periods=4, freq='15min'))
    _write_load(path, times, [50000.0] * 8)                          # 30.03. and 31.03. local (DST change on 30.03.)
    rec = read_load_forecast([path], 'load')
    assert set(rec['series_id']) == {'load'} and len(rec) == 8
    assert rec['availability_basis'].iloc[0].startswith('rule:')
    first = rec.iloc[0]                                               # delivery 30.03. 00:00 local (CET)
    assert first['available_at'] == pd.Timestamp('2025-03-29 09:00', tz='UTC')   # D-1 10:00 CET
    later = rec[rec['valid_from'] == pd.Timestamp('2025-03-30 22:00', tz='UTC')].iloc[0]  # 31.03. 00:00 CEST
    assert later['available_at'] == pd.Timestamp('2025-03-30 08:00', tz='UTC')           # D-1 10:00 CEST


def test_wind_solar_forecast_versions_and_missing(tmp_path):
    path = tmp_path / '2025_04_GenerationForecastsForWindAndSolar_14.1.D_r3.csv'
    _write_ws(path, '2025-04-09 22:00', 4, [0.0, 10.0, 20.0, 30.0], [100.0] * 4, intraday_missing_at=2)
    rec = read_wind_solar_forecast([path], 'ws', day_ahead='D-1 07:00')
    assert set(rec['series_id']) == {f'ws_{t}{s}' for t in ('solar', 'wind_onshore', 'wind_offshore') for s in ('', '_intraday')}
    solar = rec[rec['series_id'] == 'ws_solar']
    assert solar['available_at'].iloc[0] == pd.Timestamp('2025-04-09 05:00', tz='UTC')    # D-1 07:00 CEST
    assert solar['availability_basis'].iloc[0].startswith('assumption:')
    intraday = rec[rec['series_id'] == 'ws_solar_intraday']
    assert len(intraday) == 3                                          # the empty cell stays missing, not 0
    assert intraday['available_at'].iloc[0] == pd.Timestamp('2025-04-10 06:00', tz='UTC')  # D 08:00 CEST
    assert intraday['availability_basis'].iloc[0].startswith('rule:')


def _records(series_id, starts, values, available):
    return pd.DataFrame({'series_id': series_id, 'valid_from': starts, 'valid_to': starts + pd.Timedelta(minutes=15),
                         'published_at': available, 'available_at': available, 'ingested_at': available,
                         'value': values, 'unit': 'x', 'revision_id': 1, 'availability_basis': 'synthetic'})


def _store(days=30, known_until_offset_h=-17):
    """Synthetic market where price = 10 + 4 * RL(GW) + 0.05 * RL^2 exactly; forecasts published D-1 07:00."""
    rng = np.random.default_rng(1)
    qh = pd.date_range('2025-03-01', periods=96 * days, freq='15min', tz='UTC')
    load = 50_000 + 8_000 * np.sin(np.arange(len(qh)) / 96 * 2 * np.pi) + rng.normal(0, 3_000, len(qh))
    solar = np.clip(20_000 * np.sin((qh.hour - 6) / 12 * np.pi), 0, None) * rng.uniform(0.3, 1.0, len(qh))
    wind = rng.uniform(2_000, 40_000, len(qh))
    rl = (load - solar - wind) / 1000
    price = 10 + 4 * rl + 0.05 * rl ** 2
    day_start = qh.tz_convert('Europe/Berlin').normalize().tz_convert('UTC')
    fc_avail = day_start - pd.Timedelta(hours=17)                     # D-1 07:00 local
    price_avail = day_start - pd.Timedelta(hours=11)                  # published after the D-1 auction
    parts = [_records('load', qh, load, fc_avail), _records('ws_solar', qh, solar, fc_avail),
             _records('ws_wind_onshore', qh, wind, fc_avail), _records('ws_wind_offshore', qh, 0.0, fc_avail),
             _records('da', qh, price, price_avail)]
    return SeriesStore(pd.concat(parts, ignore_index=True)), qh, price


def test_residual_load_regression_fits_known_relation():
    store, qh, price = _store()
    now = pd.Timestamp('2025-03-26 10:45', tz='UTC')                  # D-1 11:45 local for delivery 27.03.
    targets = pd.date_range('2025-03-26 23:00', periods=96, freq='15min', tz='UTC')
    fc = ResidualLoadRegressionForecast('da', 'load', 'ws', lookback_days=21, min_days=14)
    pred = fc.predict(store.as_of(now), targets)
    truth = pd.Series(price, index=qh).reindex(targets)
    assert fc.last_source == 'residual_load_regression'
    assert np.abs(pred - truth).max() < 1e-6


def test_residual_load_regression_is_causal_and_falls_back():
    store, qh, _ = _store()
    targets = pd.date_range('2025-03-26 23:00', periods=96, freq='15min', tz='UTC')
    fc = ResidualLoadRegressionForecast('da', 'load', 'ws', lookback_days=21, min_days=14)
    before_publication = pd.Timestamp('2025-03-26 05:00', tz='UTC')    # 06:00 local, forecasts for 27.03. not yet out
    fc.predict(store.as_of(before_publication), targets)
    assert fc.last_source == 'fallback_same_slot_mean'
    few_days = pd.Timestamp('2025-03-08 10:45', tz='UTC')              # only a week of history
    fc.predict(store.as_of(few_days), pd.date_range('2025-03-08 23:00', periods=96, freq='15min', tz='UTC'))
    assert fc.last_source == 'fallback_same_slot_mean'
    # start of a run: price history (warm-up) but no load or wind/solar forecast published at all yet
    prices_only = SeriesStore(store.truth('da', qh[0], qh[-1] + pd.Timedelta(minutes=15)).reset_index()
                              .assign(series_id='da', published_at=lambda f: f['available_at'], ingested_at=lambda f: f['available_at']))
    pred = fc.predict(prices_only.as_of(pd.Timestamp('2025-03-26 10:45', tz='UTC')), targets)
    assert fc.last_source == 'fallback_same_slot_mean' and np.isfinite(pred).all()

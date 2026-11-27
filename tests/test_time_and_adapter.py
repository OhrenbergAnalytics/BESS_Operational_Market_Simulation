"""DST-aware local days and the EPEX wide-file mapping (synthetic sample content only)."""
from datetime import date

import pandas as pd
import pytest

from besslab.adapters.epex import read_auction_wide
from besslab.core.time import day_intervals, local_day_bounds


@pytest.mark.parametrize('day, hours', [(date(2025, 3, 30), 23), (date(2025, 6, 1), 24), (date(2025, 10, 26), 25)])
def test_local_day_length(day, hours):
    start, end = local_day_bounds(day)
    assert end - start == pd.Timedelta(hours=hours)
    assert len(day_intervals(day)) == hours * 4


def _write_hourly(tmp_path, rows):
    cols = ['Delivery day'] + [f'Hour {h}' for h in ['1', '2', '3A', '3B'] + [str(i) for i in range(4, 25)]] + ['Baseload']
    lines = ['# synthetic test file in EPEX layout', ','.join(cols)]
    for day, values in rows:
        lines.append(','.join([day] + [('' if v is None else str(v)) for v in values] + ['0']))
    path = tmp_path / 'auction_spot_prices_test.csv'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def test_epex_hourly_mapping_across_dst(tmp_path):
    normal = [1, 2, 3, None] + list(range(4, 25))          # 3B empty
    spring = [1, 2, None, None] + list(range(4, 25))       # hour 02-03 does not exist
    autumn = [1, 2, 31, 32] + list(range(4, 25))           # 02-03 twice (hourly DA products still in 2024)
    path = _write_hourly(tmp_path, [('29/03/2025', normal), ('30/03/2025', spring), ('27/10/2024', autumn)])
    rec = read_auction_wide(path, 'test').set_index('valid_from')['value']
    assert len(rec) == 24 + 23 + 25
    utc = lambda s: pd.Timestamp(s, tz='UTC')
    assert rec[utc('2025-03-29 23:00')] == 1 and rec[utc('2025-03-30 01:00')] == 4      # 03:00 CEST
    assert rec[utc('2024-10-27 00:00')] == 31 and rec[utc('2024-10-27 01:00')] == 32    # 02:00 CEST / CET
    assert rec[utc('2024-10-27 02:00')] == 4


def test_resolution_must_match_rules(tmp_path):
    path = _write_hourly(tmp_path, [('26/10/2025', [1, 2, 31, 32] + list(range(4, 25)))])   # DA is 15-min from 01.10.2025
    with pytest.raises(ValueError, match='rules say 15 min'):
        read_auction_wide(path, 'test')


def test_ida3_covers_noon_to_midnight(tmp_path):
    cols = ['Delivery day'] + [f'Hour {h} Q{q}' for h in range(13, 25) for q in range(1, 5)]
    path = tmp_path / 'ida3.csv'
    path.write_text('# synthetic test file in EPEX layout\n' + ','.join(cols) + '\n'
                    + '15/06/2025,' + ','.join(str(v) for v in range(48)) + '\n', encoding='utf-8')
    rec = read_auction_wide(path, 'test', 'ida3')
    assert len(rec) == 48
    assert rec['valid_from'].min() == pd.Timestamp('2025-06-15 10:00', tz='UTC')           # 12:00 CEST
    assert (rec['available_at'] == pd.Timestamp('2025-06-15 08:30', tz='UTC')).all()       # 10:30 CEST, same day


def test_epex_availability_is_explicit_assumption(tmp_path):
    path = _write_hourly(tmp_path, [('29/03/2025', [1, 2, 3, None] + list(range(4, 25)))])
    records = read_auction_wide(path, 'test')
    assert (records['available_at'] == pd.Timestamp('2025-03-28 11:45', tz='UTC')).all()   # 12:45 CET on D-1
    assert records['availability_basis'].str.startswith('assumption_based').all()


def test_epex_wrong_value_count_raises(tmp_path):
    path = _write_hourly(tmp_path, [('29/03/2025', [1, 2, 3, 3] + list(range(4, 25)))])   # 25 values on a 24 h day
    with pytest.raises(ValueError, match='local intervals'):
        read_auction_wide(path, 'test')

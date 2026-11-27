"""AsOfView: no future values, no later revisions in earlier decisions."""
import pandas as pd
import pytest

from besslab.data.store import SeriesStore


def _record(value, available, revision):
    return dict(series_id='s', valid_from=pd.Timestamp('2025-01-02 00:00', tz='UTC'), valid_to=pd.Timestamp('2025-01-02 01:00', tz='UTC'),
                published_at=available, available_at=pd.Timestamp(available, tz='UTC'), ingested_at=pd.Timestamp('2026-01-01', tz='UTC'),
                value=value, unit='EUR/MWh', revision_id=revision, availability_basis='test')


@pytest.fixture
def store():
    return SeriesStore(pd.DataFrame([_record(50.0, '2025-01-01 12:00', 1), _record(70.0, '2025-01-03 12:00', 2)]))


START, END = pd.Timestamp('2025-01-01', tz='UTC'), pd.Timestamp('2025-01-03', tz='UTC')


def test_future_values_are_invisible(store):
    early = store.as_of(pd.Timestamp('2025-01-01 11:59', tz='UTC')).series('s', START, END)
    assert early.empty


def test_later_revision_invisible_to_earlier_decision(store):
    at_delivery = store.as_of(pd.Timestamp('2025-01-02 00:00', tz='UTC')).series('s', START, END)
    later = store.as_of(pd.Timestamp('2025-01-04', tz='UTC')).series('s', START, END)
    assert at_delivery['value'].tolist() == [50.0]
    assert later['value'].tolist() == [70.0]
    assert store.truth('s', START, END)['value'].tolist() == [70.0]


def test_naive_timestamps_are_rejected(store):
    with pytest.raises(ValueError, match='without timezone'):
        store.truth('s', '2025-01-01', '2025-01-03')


def test_view_clock_cannot_be_moved(store):
    view = store.as_of(pd.Timestamp('2025-01-01', tz='UTC'))
    with pytest.raises(AttributeError):
        view.now = pd.Timestamp('2030-01-01', tz='UTC')

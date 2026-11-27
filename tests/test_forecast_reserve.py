"""Joint reserve price forecast: recovers a known relation, stays causal, falls back without history;
aFRR capacity bid rule 'forecast'. Synthetic data only."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from besslab.core.time import BERLIN, local_day_bounds, local_time
from besslab.data.store import SeriesStore
from besslab.forecasting.afrr import AfrrCapacityBidForecast
from besslab.forecasting.reserve import BLOCK_HOURS, ReserveFeatures, ReservePriceRegression

FIRST, LAST = date(2025, 3, 1), date(2025, 4, 10)
DAYS = [FIRST + timedelta(days=k) for k in range((LAST - FIRST).days + 1)]
COEF = dict(a=0.5, lag=0.6, share=2.0, spread=0.01)


def _records(series_id, starts, ends, values, available):
    return pd.DataFrame({'series_id': series_id, 'valid_from': starts, 'valid_to': ends, 'published_at': available,
                         'available_at': available, 'ingested_at': available, 'value': values, 'unit': 'x',
                         'revision_id': 1, 'availability_basis': 'synthetic'})


class StubDayAhead:
    """Deterministic day-ahead 'forecast': daily sine whose amplitude changes from day to day."""
    uses_future_information = False

    def predict(self, view, targets):
        local = targets.tz_convert(BERLIN)
        amp = np.array([1 + (d.toordinal() % 5) for d in local.date])
        return pd.Series(60 + 20 * amp * np.sin(local.hour.to_numpy() / 24 * 2 * np.pi), index=targets)


def _inputs():
    rng = np.random.default_rng(3)
    qh = pd.date_range(local_day_bounds(FIRST - timedelta(days=8))[0], local_day_bounds(LAST)[1], freq='15min', inclusive='left')
    day_start = qh.tz_convert(BERLIN).normalize()
    load = 50_000 + rng.normal(0, 4_000, len(qh))
    parts = [_records('load', qh, qh + pd.Timedelta(minutes=15), load,
                      (day_start - pd.Timedelta(hours=14)).tz_convert('UTC'))]                    # D-1 10:00
    for g in ('solar', 'wind_onshore', 'wind_offshore'):
        parts.append(_records(f'ws_{g}', qh, qh + pd.Timedelta(minutes=15), rng.uniform(1_000, 12_000, len(qh)),
                              (day_start - pd.Timedelta(hours=17)).tz_convert('UTC')))            # D-1 07:00
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope='module')
def market():
    """Store with load / wind / solar forecasts and a reserve price that follows the rule exactly."""
    inputs = _inputs()
    features = ReserveFeatures(StubDayAhead(), 'load', 'ws')
    late = SeriesStore(inputs).as_of(local_day_bounds(LAST)[1])
    y = {FIRST: np.full(len(BLOCK_HOURS), 20.0)}
    for day in DAYS[1:]:
        share, spread = features.get(late, day)
        prev = y[day - timedelta(days=1)]
        y[day] = np.expm1(COEF['a'] + COEF['lag'] * np.log1p(prev) + COEF['share'] * share + COEF['spread'] * spread
                          + 0.1 * np.arange(len(BLOCK_HOURS)))
    rows = []
    for day, values in y.items():
        starts = [local_time(day, pd.Timestamp(f'{h}:00').time()) for h in BLOCK_HOURS]
        ends = starts[1:] + [local_day_bounds(day)[1]]
        rows.append(_records('res', pd.DatetimeIndex(starts), pd.DatetimeIndex(ends), values,
                             local_time(day, pd.Timestamp('08:30').time(), -1)))                  # D-1 08:30
    store = SeriesStore(pd.concat([inputs] + rows, ignore_index=True))
    return store, y


def test_reserve_regression_recovers_known_relation(market):
    store, y = market
    fc = ReservePriceRegression('res', ReserveFeatures(StubDayAhead(), 'load', 'ws'), lookback_days=21, min_days=14)
    day = date(2025, 4, 5)
    pred = fc.predict_blocks(store.as_of(local_time(day, pd.Timestamp('07:45').time(), -1)), day)
    assert fc.last_source == 'regression'
    np.testing.assert_allclose(pred, y[day], rtol=1e-4)


def test_reserve_regression_is_causal_and_falls_back(market):
    store, y = market
    day = date(2025, 4, 5)
    now = local_time(day, pd.Timestamp('07:45').time(), -1)
    fc = ReservePriceRegression('res', ReserveFeatures(StubDayAhead(), 'load', 'ws'), lookback_days=21, min_days=14)
    a = fc.predict_blocks(store.as_of(now), day)
    changed = store.records('res').copy()
    changed.loc[changed['available_at'] > now, 'value'] = 1e6                   # results published after the gate
    other = SeriesStore(pd.concat([_inputs(), changed.reset_index()], ignore_index=True))
    b = ReservePriceRegression('res', ReserveFeatures(StubDayAhead(), 'load', 'ws'), 21, 14).predict_blocks(other.as_of(now), day)
    np.testing.assert_allclose(a, b)
    with pytest.raises(ValueError):
        store.as_of(now).earlier(now + pd.Timedelta(minutes=1))                  # no view into the future
    early = date(2025, 3, 8)                                                     # one week of history only
    short = ReservePriceRegression('res', ReserveFeatures(StubDayAhead(), 'load', 'ws'), 21, 14)
    pred = short.predict_blocks(store.as_of(local_time(early, pd.Timestamp('07:45').time(), -1)), early)
    assert short.last_source == 'previous_day'
    np.testing.assert_allclose(pred, y[early - timedelta(days=1)])


def test_afrr_capacity_bid_from_forecast(market):
    from besslab.markets.capacity import CapacityProducts
    store, y = market
    day = date(2025, 4, 10)
    features = ReserveFeatures(StubDayAhead(), 'load', 'ws')
    fcs = {d: ReservePriceRegression('res', features, 21, 14) for d in ('pos', 'neg')}
    rule = AfrrCapacityBidForecast('unused', lookback_days=7, rule='forecast', factor=0.7, min_pairs=3, price_forecasts=fcs)
    starts = pd.DatetimeIndex([local_time(day, pd.Timestamp(f'{h}:00').time()) for h in BLOCK_HOURS])
    prod = CapacityProducts('afrr', day, starts, starts[1:].append(pd.DatetimeIndex([local_day_bounds(day)[1]])),
                            local_time(day, pd.Timestamp('09:00').time(), -1), local_time(day, pd.Timestamp('09:30').time(), -1), 0.1, None)
    view = store.as_of(local_time(day, pd.Timestamp('08:45').time(), -1))
    price, accept = rule.bids(view, prod)['pos']
    assert rule.last_source['pos'] == 'forecast'
    np.testing.assert_allclose(price, 0.7 * y[day], rtol=1e-4)                  # exact relation: forecast = truth
    assert accept == pytest.approx(np.ones(len(BLOCK_HOURS)))                   # 0.7 x exact forecast is always accepted
    with pytest.raises(ValueError):
        AfrrCapacityBidForecast('x', rule='forecast')

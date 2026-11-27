"""aFRR: capacity adapter and pay-as-bid market, CBMP preparation, activation and settlement signs,
shared headroom with FCR, causal activation forecast, end-to-end replay. Synthetic content only."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from besslab.adapters.afrr import CbmpSeries, prepare_cbmp, read_afrr_capacity_results
from besslab.adapters.synthetic import (synthetic_afrr_capacity, synthetic_cbmp, synthetic_day_ahead, synthetic_fcr_prices,
                                        synthetic_frequency)
from besslab.data.store import SeriesStore
from besslab.forecasting.afrr import AfrrActivationForecast, AfrrCapacityBidForecast, AfrrEnergyRule
from besslab.markets.capacity import AfrrCapacityMarket, ReserveBid

START, END = date(2025, 3, 1), date(2025, 3, 16)
DAY = date(2025, 3, 12)


def test_capacity_adapter_reads_provider_layout(tmp_path):
    cols = ['DATE_FROM', 'DATE_TO', 'TYPE_OF_RESERVES', 'PRODUCT', 'GERMANY_MIN_CAPACITY_PRICE_[(EUR/MW)/h]',
            'GERMANY_AVERAGE_CAPACITY_PRICE_[(EUR/MW)/h]', 'GERMANY_MARGINAL_CAPACITY_PRICE_[(EUR/MW)/h]']
    frame = pd.DataFrame([['2025-03-12', '2025-03-12', 'aFRR', 'POS_00_04', 1.0, 5.0, 7.5],
                          ['2025-03-12', '2025-03-12', 'aFRR', 'NEG_20_24', 2.0, 9.0, 12.25]], columns=cols)
    path = tmp_path / 'RESULT_OVERVIEW_CAPACITY_MARKET_aFRR_synthetic.xlsx'
    frame.to_excel(path, index=False)
    rec = read_afrr_capacity_results(path, 'afrr_cap').set_index('series_id')
    pos = rec.loc['afrr_cap_marginal_pos']
    assert pos['value'] == 7.5 and pos['unit'] == 'EUR/MW/h'
    assert pos['valid_from'] == pd.Timestamp('2025-03-12 00:00', tz='Europe/Berlin')
    assert pos['available_at'] == pd.Timestamp('2025-03-11 09:30', tz='Europe/Berlin')     # allocation D-1 09:30
    neg = rec.loc['afrr_cap_average_neg']
    assert neg['value'] == 9.0 and neg['valid_to'] == pd.Timestamp('2025-03-13 00:00', tz='Europe/Berlin')


def test_prepare_cbmp_maps_cycles_and_keeps_gaps(tmp_path):
    header = 'OptimizationCycleStart(UTC)\tOptimizationCycleEnd(UTC)\tResolutionCode\tAreaCode\tAreaDisplayName\tAreaTypeCode\tAreaMapCode\tUpPrice\tDownPrice\tCurrency\tUpdateTime(UTC)\n'
    lines = ['2025-01-01 00:00:00\t2025-01-01 00:00:04\tPT4S\tX\tDE(TenneT GER)\tLFA/SCA\tDE_TenneT_GER\t150.5\t\tEUR\t2025-03-10 10:00:00\n',
             '2025-01-01 00:00:04\t2025-01-01 00:00:08\tPT4S\tX\tDE(TenneT GER)\tLFA/SCA\tDE_TenneT_GER\t\t-20\tEUR\t2025-03-10 10:00:00\n',
             '2025-01-01 00:00:04\t2025-01-01 00:00:08\tPT4S\tY\tAustria (AT)\tIPA/LFA/SCA\tAT\t999\t999\tEUR\t2025-03-10 10:00:00\n']
    folder = tmp_path / 'cbmp'
    folder.mkdir()
    (folder / '2025_01_01_CrossBorderMarginalPriceForAfrrCs_IF_aFRR3.16_r3.1.csv').write_text(header + ''.join(lines), encoding='utf-8')
    meta = prepare_cbmp(folder, tmp_path / 'cbmp.npy', 2025, 'DE_TenneT_GER')
    assert meta['rows'] == 2 and meta['t0_utc'].startswith('2024-12-31T23:00')
    series = CbmpSeries.load(tmp_path / 'cbmp.npy')
    up, dn = series.window(pd.Timestamp('2025-01-01 00:00', tz='UTC'), 12)
    assert list(up[:4]) == [150.5] * 4 and np.isnan(up[4:8]).all()          # 4-s cycle repeated per second; empty = NaN
    assert np.isnan(dn[:4]).all() and list(dn[4:8]) == [-20.0] * 4 and np.isnan(dn[8:]).all()


def test_prepare_cbmp_range_over_year_end_from_several_folders(tmp_path):
    header = 'OptimizationCycleStart(UTC)\tResolutionCode\tAreaMapCode\tUpPrice\tDownPrice\n'
    for folder, day, ts, up in (('y2024', '2024_12_31', '2024-12-31 22:59:56', 10.0), ('y2025', '2025_01_01', '2025-01-01 00:00:00', 20.0)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / f'{day}_CrossBorderMarginalPriceForAfrrCs_IF_aFRR3.16_r3.1.csv').write_text(
            header + f'{ts}\tPT4S\tDE_TenneT_GER\t{up}\t\n', encoding='utf-8')
    meta = prepare_cbmp([tmp_path / 'y2024', tmp_path / 'y2025'], tmp_path / 'cbmp.npy', start='2024-12-31', end='2026-01-01')
    assert meta['rows'] == 2 and meta['t0_utc'].startswith('2024-12-30T23:00') and meta['t1_utc'].startswith('2025-12-31T23:00')
    series = CbmpSeries.load(tmp_path / 'cbmp.npy')
    assert series.window(pd.Timestamp('2024-12-31 22:59:56', tz='UTC'), 4)[0][0] == 10.0      # local 31 Dec, previous year
    assert series.window(pd.Timestamp('2025-01-01 00:00', tz='UTC'), 4)[0][0] == 20.0
    with pytest.raises(ValueError):
        prepare_cbmp(tmp_path / 'y2024', tmp_path / 'x.npy', 2025, start='2024-12-01')


def test_prepare_frequency_range_from_several_files(tmp_path):
    from besslab.adapters.frequency import FrequencySeries, prepare_frequency
    (tmp_path / 'dec.csv').write_text('DATE;TIME;FREQUENCY_[HZ]\n31.12.2024;23:59:59;50,010\n', encoding='utf-8')
    (tmp_path / 'year.csv').write_text('DATE;TIME;FREQUENCY_[HZ]\n01.01.2025;00:00:00;49,990\n', encoding='utf-8')
    meta = prepare_frequency([tmp_path / 'dec.csv', tmp_path / 'year.csv'], tmp_path / 'f.npy', start='2024-12-01', end='2026-01-01')
    assert meta['rows_in_source'] == 2 and meta['duplicate_seconds'] == 0 and meta['t0_utc'].startswith('2024-11-30T23:00')
    f = FrequencySeries.load(tmp_path / 'f.npy').window(pd.Timestamp('2024-12-31 22:59:59', tz='UTC'), 2)
    assert np.allclose(f, [50.01, 49.99])                                                   # local midnight crossing


def _capacity_store(marginal_pos=12.0, marginal_neg=8.0, day=DAY):
    from besslab.core.time import local_day_bounds, local_time
    from datetime import time
    rows = []
    starts = [local_time(day, time(h)) for h in range(0, 24, 4)]
    ends = starts[1:] + [local_day_bounds(day)[1]]
    pub = local_time(day, time(9, 30), -1)
    for s, e in zip(starts, ends):
        for d, v in (('pos', marginal_pos), ('neg', marginal_neg)):
            rows.append((f'cap_marginal_{d}', s, e, pub, pub, pub, v, 'EUR/MW/h', 1, 'synthetic'))
    return SeriesStore(pd.DataFrame(rows, columns=['series_id', 'valid_from', 'valid_to', 'published_at', 'available_at',
                                                   'ingested_at', 'value', 'unit', 'revision_id', 'availability_basis']))


def test_capacity_market_is_pay_as_bid_against_the_marginal_price():
    market = AfrrCapacityMarket(_capacity_store(), 'cap', increment_mw=0.1)
    prod = market.products(DAY)
    now = prod.gate - pd.Timedelta(minutes=15)
    s, e = prod.starts[1], prod.ends[1]
    result = market.submit(DAY, [ReserveBid('afrr', s, e, 0.3, 10.0, now, 'pos'),         # below marginal 12: awarded at own price
                                 ReserveBid('afrr', s, e, 0.2, 9.0, now, 'neg'),          # above marginal 8: not awarded
                                 ReserveBid('afrr', s, e, 0.2, 5.0, now, 'sym')], now)    # no direction: rejected
    assert len(result.accepted) == 2 and len(result.rejected) == 1
    late = market.submit(DAY, [ReserveBid('afrr', s, e, 0.1, 1.0, prod.gate + pd.Timedelta(minutes=1), 'pos')], prod.gate + pd.Timedelta(minutes=1))
    assert late.rejected
    awards = market.clear(DAY, prod.publication)
    assert len(awards) == 1 and awards[0].direction == 'pos'
    assert awards[0].amount_eur == pytest.approx(0.3 * 10.0 * 4)                          # own price x MW x 4 h


def test_capacity_block_across_dst_change_is_paid_for_its_real_hours():
    dst = date(2025, 3, 30)
    market = AfrrCapacityMarket(_capacity_store(day=dst), 'cap', increment_mw=0.1)
    prod = market.products(dst)
    now = prod.gate - pd.Timedelta(minutes=15)
    market.submit(dst, [ReserveBid('afrr', prod.starts[0], prod.ends[0], 1.0, 10.0, now, 'pos')], now)
    award = market.clear(dst, prod.publication)[0]
    assert award.amount_eur == pytest.approx(10.0 * 3)                                    # 00-04 local has 3 hours


class _Rule:
    name = 'rule'

    def __init__(self, bids):
        self._bids = bids

    def afrr_energy_bids(self, view, start, state=None):
        return self._bids

    def decide(self, ctx):
        raise AssertionError('not used')


def test_activation_follows_cbmp_and_settlement_signs(asset, spec):
    from besslab.controllers.reserve import ControllerSettings, QuarterHour, StandardController
    from besslab.plant.model import SimplePlant
    t = pd.Timestamp('2025-03-12 10:00', tz='UTC')
    t0 = t - pd.Timedelta(hours=1)
    data = np.full((2, 3600), np.nan, dtype=np.float32)
    i = 900                                                     # cycle index of t
    data[0, i:i + 75] = 150.0                                   # first 300 s: up price 150 >= positive bid 120
    data[0, i + 75:i + 150] = 100.0                             # next 300 s: up price 100 < 120, not activated
    data[1, i + 150:i + 225] = -50.0                            # last 300 s: down price -50 <= negative bid 40 (paid to charge)
    ideal = StandardController(asset, ControllerSettings('pro_rata', 0.0), cbmp=CbmpSeries(data, t0))   # instantaneous aFRR
    plant = SimplePlant(asset)
    e0 = plant.energy_mwh
    row = ideal.step(plant, QuarterHour(t, 0.0, 0.0, 0.6, 0.4, (120.0, 40.0)))
    assert row['afrr_request_pos_mwh'] == pytest.approx(0.6 * 300 / 3600)
    assert row['afrr_request_neg_mwh'] == pytest.approx(0.4 * 300 / 3600)
    assert row['afrr_shortfall_mwh'] == pytest.approx(0.0)
    # positive energy sold at 150, negative energy bought at -50 (provider receives money for both)
    assert row['afrr_energy_eur'] == pytest.approx(0.6 * 300 / 3600 * 150 + 0.4 * 300 / 3600 * 50)
    # the balancing group is corrected by the requested aFRR energy: no imbalance from following the setpoint
    assert row['imbalance_mwh'] == pytest.approx(0.0, abs=1e-9)
    assert plant.energy_mwh < e0                                # more discharged (0.6 MW) than charged (0.4 MW)


def test_activation_forecast_uses_only_past_days():
    data, t0 = synthetic_cbmp(START, END, seed=1)
    store = SeriesStore(synthetic_day_ahead('syn', START, END, 60, seed=3))
    rule = AfrrEnergyRule('syn', 10.0, 10.0)
    now = pd.Timestamp('2025-03-12 08:45', tz='Europe/Berlin')
    before = AfrrActivationForecast(CbmpSeries(data.copy(), t0), rule).stats(store.as_of(now))
    changed = data.copy()
    i = int((pd.Timestamp('2025-03-11 00:00', tz='Europe/Berlin') - t0).total_seconds()) // 4
    changed[:, i:] = 9999.0                                     # prices from 11 March on (not yet known with a 1-day lag)
    after = AfrrActivationForecast(CbmpSeries(changed, t0), rule).stats(store.as_of(now))
    assert before == after and before['source'] == 'history'
    assert 0 < before['k_pos'] < 1 and 0 < before['k_neg'] < 1


def test_capacity_bid_forecast_uses_quantile_of_published_marginals():
    rec = synthetic_afrr_capacity('cap', START, END, seed=2)
    store = SeriesStore(rec)
    market = AfrrCapacityMarket(store, 'cap', 0.1)
    prod = market.products(DAY)
    view = store.as_of(prod.gate - pd.Timedelta(minutes=15))
    bids = AfrrCapacityBidForecast('cap', quantile=0.3, lookback_days=7).bids(view, prod)
    hist = view.series('cap_marginal_pos', pd.Timestamp('2025-02-20', tz='UTC'), prod.gate)
    assert hist.index.max() < prod.starts[0]                     # the delivery day's own result is not visible
    first_block = hist['value'][hist.index.tz_convert('Europe/Berlin').hour == 0].iloc[-7:]
    assert bids['pos'][0][0] == pytest.approx(np.quantile(first_block, 0.3))
    assert bids['pos'][1][0] == pytest.approx(np.mean(first_block >= bids['pos'][0][0]))


def test_capacity_truth_bids_realised_marginal_or_average_price_and_is_always_awarded():
    from besslab.forecasting.afrr import AfrrCapacityTruth
    store = SeriesStore(synthetic_afrr_capacity('cap', START, END, seed=2))
    market = AfrrCapacityMarket(store, 'cap', 0.1)
    prod = market.products(DAY)
    view = store.as_of(prod.gate - pd.Timedelta(minutes=15))
    for kind in ('marginal', 'average'):
        bids = AfrrCapacityTruth(store, 'cap', kind).bids(view, prod)
        for d in ('pos', 'neg'):
            truth = store.truth(f'cap_{kind}_{d}', prod.starts[0], prod.end)['value'].reindex(prod.starts).to_numpy()
            price, accept = bids[d]
            assert price == pytest.approx(truth) and np.all(accept == 1.0)
            marginal = store.truth(f'cap_marginal_{d}', prod.starts[0], prod.end)['value'].reindex(prod.starts).to_numpy()
            assert np.all(price <= marginal + 1e-9)                # never above the marginal price: always awarded
    with pytest.raises(ValueError, match='marginal'):
        AfrrCapacityTruth(store, 'cap', 'median')


def test_acceptance_oracle_keeps_own_bid_but_never_above_the_marginal_price():
    from besslab.forecasting.afrr import AfrrAcceptanceOracle
    store = SeriesStore(synthetic_afrr_capacity('cap', START, END, seed=2))
    prod = AfrrCapacityMarket(store, 'cap', 0.1).products(DAY)
    view = store.as_of(prod.gate - pd.Timedelta(minutes=15))
    causal = AfrrCapacityBidForecast('cap', quantile=0.9, lookback_days=7)       # high quantile: often above the marginal
    own = causal.bids(view, prod)
    oracle = AfrrAcceptanceOracle(causal, store, 'cap')
    assert oracle.uses_future_information
    bids = oracle.bids(view, prod)
    for d in ('pos', 'neg'):
        marginal = store.truth(f'cap_marginal_{d}', prod.starts[0], prod.end)['value'].reindex(prod.starts).to_numpy()
        price, accept = bids[d]
        assert price == pytest.approx(np.minimum(own[d][0], marginal))
        assert np.all(accept == 1.0)
    assert any((own[d][0] > bids[d][0] + 1e-9).any() for d in ('pos', 'neg'))   # some bids were lowered


def test_single_reserve_foresight_groups():
    from besslab.experiments import afrr_foresight, foresight_groups
    cfg = {'strategy': {'foresight': ['afrr']}}
    assert afrr_foresight(cfg) and foresight_groups(cfg) == {'afrr'}
    assert not afrr_foresight({'strategy': {'foresight': ['fcr']}})
    assert afrr_foresight({'strategy': {'foresight': ['reserve']}})
    with pytest.raises(ValueError, match='allowed'):
        foresight_groups({'strategy': {'foresight': ['weather']}})


def test_capacity_bid_persistence_uses_latest_published_day_and_consistent_acceptance():
    rec = synthetic_afrr_capacity('cap', START, END, seed=2)
    store = SeriesStore(rec)
    prod = AfrrCapacityMarket(store, 'cap', 0.1).products(DAY)
    view = store.as_of(prod.gate - pd.Timedelta(minutes=15))
    hist = view.series('cap_marginal_neg', pd.Timestamp('2025-02-01', tz='UTC'), prod.end)   # the view hides unpublished days
    local = hist.index.tz_convert('Europe/Berlin')
    table = pd.DataFrame({'d': local.date, 'h': local.hour, 'v': hist['value'].to_numpy()}).pivot(index='d', columns='h', values='v')
    assert table.index[-1].toordinal() == DAY.toordinal() - 1     # latest visible result: the day before delivery
    prev, cur = table.shift(1).to_numpy()[-7:], table.to_numpy()[-7:]
    ok = ~np.isnan(prev)
    prev, cur = prev[ok], cur[ok]
    forecast = AfrrCapacityBidForecast('cap', lookback_days=7, rule='persistence', factor=0.6, cap_multiple=None)
    price, accept = forecast.bids(view, prod)['neg']
    assert price == pytest.approx(0.6 * table.iloc[-1].to_numpy())
    # revenue-weighted acceptance: share of the bid volume that would have been accepted
    assert accept == pytest.approx(np.full(6, np.sum(prev * (0.6 * prev <= cur + 1e-9)) / np.sum(prev)))
    # adaptive factor: the grid value with the highest pay-as-bid revenue over the same day pairs
    grid = [0.4, 0.6, 0.8, 1.0]
    adaptive = AfrrCapacityBidForecast('cap', lookback_days=7, rule='persistence', factor_grid=grid, min_pairs=1, cap_multiple=None)
    price, _ = adaptive.bids(view, prod)['neg']
    best = grid[int(np.argmax([np.sum(np.where(f * prev <= cur + 1e-9, f * prev, 0.0)) for f in grid]))]
    assert adaptive.last_factor['neg'] == best
    assert price == pytest.approx(best * table.iloc[-1].to_numpy())
    # cap: a spike on the latest day is limited to a multiple of the median of the preceding days
    capped = AfrrCapacityBidForecast('cap', lookback_days=7, rule='persistence', factor=0.6, cap_multiple=0.5, cap_days=5)
    price, _ = capped.bids(view, prod)['neg']
    assert price == pytest.approx(0.6 * np.minimum(table.iloc[-1], 0.5 * table.iloc[-5:].median()).to_numpy())
    with pytest.raises(ValueError):
        AfrrCapacityBidForecast('cap', rule='revenue_max')


def test_merit_order_threshold_counts_strictly_better_bids_per_direction():
    from besslab.adapters.afrr import MeritOrder, merit_order_arrays
    t0 = pd.Timestamp('2025-03-12 00:00', tz='UTC')
    # quarter hour 0: POS bids paid 50 (5 MW), 80 (5 MW), 80 (2 MW), 200 (10 MW); NEG: provider pays 30 (4 MW),
    # provider is paid 10 (6 MW); quarter hour 1 has no bids
    q = np.array([0, 0, 0, 0, 0, 0])
    direction = np.array(['POS', 'POS', 'POS', 'POS', 'NEG', 'NEG'])
    price = np.array([200.0, 50.0, 80.0, 80.0, 30.0, 10.0])
    pay = np.array(['GRID_TO_PROVIDER'] * 4 + ['PROVIDER_TO_GRID', 'GRID_TO_PROVIDER'])
    mw = np.array([10.0, 5.0, 5.0, 2.0, 4.0, 6.0])
    mo = MeritOrder(t0, merit_order_arrays(q, direction, price, pay, mw, 2))
    assert mo.threshold(t0, 'pos', 40.0) == 0.0                     # cheaper than every bid: first in the merit order
    assert mo.threshold(t0, 'pos', 80.0) == 5.0                     # ties are not ahead of us
    assert mo.threshold(t0, 'pos', 100.0) == 12.0
    assert mo.threshold(t0, 'pos', np.inf) == np.inf                # no bid: never activated
    # NEG key = price paid to the provider: provider paying 30 (key -30) comes before provider paid 10 (key +10)
    assert mo.threshold(t0, 'neg', -40.0) == 0.0                    # we pay 40: ahead of everybody
    assert mo.threshold(t0, 'neg', 0.0) == 4.0                      # we pay 0: behind the provider paying 30
    assert mo.threshold(t0, 'neg', 20.0) == 10.0
    assert np.isnan(mo.threshold(t0 + pd.Timedelta(minutes=15), 'pos', 40.0))   # no merit order: unknown


def test_setpoint_activation_is_partial_capped_and_delayed():
    from besslab.adapters.afrr import AfrrSetpoint, MeritOrder, merit_order_arrays
    t0 = pd.Timestamp('2025-03-12 00:00', tz='UTC')
    mo = MeritOrder(t0, merit_order_arrays(np.array([0, 0]), np.array(['POS', 'NEG']), np.array([100.0, 0.0]),
                                           np.array(['GRID_TO_PROVIDER', 'GRID_TO_PROVIDER']), np.array([20.0, 20.0]), 1))
    setpoint = np.zeros(900, dtype=np.float32)
    setpoint[:300] = 20.5                                           # 0.5 MW above the 20 MW of better bids
    setpoint[300:600] = 30.0                                        # 10 MW above: capped at our 1 MW
    setpoint[600:] = -25.0                                          # negative activation
    s = AfrrSetpoint(setpoint, t0, mo)
    up, dn = s.activation(t0, t0, 900, 150.0, -10.0, 1.0, 1.0)      # up: paid 150 (behind 100); down: we pay -10 = paid 10 (behind 0)
    assert np.allclose(up[:300], 0.5) and np.allclose(up[300:600], 1.0) and np.allclose(up[600:], 0.0)
    assert np.allclose(dn[600:], 1.0) and np.allclose(dn[:600], 0.0)
    up, _ = s.activation(t0, t0, 900, 50.0, -10.0, 1.0, 0.0)       # cheapest bid: activated with any positive setpoint
    assert np.allclose(up[:600], 1.0)
    late, _ = s.activation(t0, t0 + pd.Timedelta(seconds=2), 900, 150.0, -10.0, 1.0, 1.0)   # 2 s response delay
    assert np.allclose(late[:298], 0.5) and np.allclose(late[298:300], 1.0) and np.allclose(late[-2:], 0.0)   # outside data: none


def test_prepare_setpoint_checks_consecutive_seconds(tmp_path):
    from besslab.adapters.afrr import AfrrSetpoint, prepare_setpoint
    rows = [f'31.12.2024;23:59:5{i};{v}\n' for i, v in ((8, '1,5'), (9, '-2,25'))] + ['01.01.2025;00:00:00;3,000\n']
    (tmp_path / 'srl.csv').write_text('DATE;TIME;GERMANY_aFRR_SETPOINT_[MW]\n' + ''.join(rows), encoding='utf-8')
    meta = prepare_setpoint(tmp_path / 'srl.csv', tmp_path / 'srl.npy', pd.Timestamp('2024-12-31 22:59:58', tz='UTC'))
    assert meta['n'] == 3 and meta['missing'] == 0
    assert np.allclose(np.load(tmp_path / 'srl.npy'), [1.5, -2.25, 3.0])
    (tmp_path / 'gap.csv').write_text('DATE;TIME;GERMANY_aFRR_SETPOINT_[MW]\n' + rows[0] + rows[2], encoding='utf-8')
    with pytest.raises(ValueError, match='consecutive'):
        prepare_setpoint(tmp_path / 'gap.csv', tmp_path / 'gap.npy', pd.Timestamp('2024-12-31 22:59:58', tz='UTC'))


def test_prepare_merit_order_maps_local_products_across_dst(tmp_path):
    from besslab.adapters.afrr import MeritOrder, prepare_merit_order
    # 30 March 2025 has 92 quarter hours: POS_009 is 02:00 UTC... local 03:00 (after the clock change)
    frame = pd.DataFrame({'date': pd.to_datetime(['2025-03-30', '2025-03-30', '2025-03-31']),
                          'product': ['POS_009', 'NEG_092', 'POS_001'], 'price': [70.0, 5.0, 90.0],
                          'pay_dir': ['GRID_TO_PROVIDER', 'PROVIDER_TO_GRID', 'GRID_TO_PROVIDER'],
                          'offered_mw': [5.0, 3.0, 7.0], 'allocated_mw': [5.0, 3.0, 7.0], 'country': ['DE'] * 3})
    (tmp_path / 'bids').mkdir()
    frame.to_parquet(tmp_path / 'bids' / 'bids_001.parquet', index=False)
    meta = prepare_merit_order(tmp_path / 'bids', tmp_path / 'mo', '2025-03-30', '2025-04-01')
    assert meta['n_qh'] == 92 + 96 and meta['bids'] == 3
    mo = MeritOrder.load(tmp_path / 'mo')
    assert mo.threshold(pd.Timestamp('2025-03-30 03:00', tz='Europe/Berlin'), 'pos', 100.0) == 5.0
    assert mo.threshold(pd.Timestamp('2025-03-30 23:45', tz='Europe/Berlin'), 'neg', 0.0) == 3.0     # provider pays 5: ahead of 0
    assert mo.threshold(pd.Timestamp('2025-03-31 00:00', tz='Europe/Berlin'), 'pos', 100.0) == 7.0
    assert np.isnan(mo.threshold(pd.Timestamp('2025-03-30 00:00', tz='Europe/Berlin'), 'pos', 100.0))


def test_setpoint_activation_forecast_uses_only_past_days():
    from besslab.adapters.afrr import AfrrSetpoint
    from besslab.adapters.synthetic import synthetic_afrr_setpoint
    data, t0 = synthetic_cbmp(START, END, seed=1)
    setpoint, s0, mo = synthetic_afrr_setpoint(START, END, seed=2)
    store = SeriesStore(synthetic_day_ahead('syn', START, END, 60, seed=3))
    rule = AfrrEnergyRule('syn', 10.0, 10.0)
    now = pd.Timestamp('2025-03-12 08:45', tz='Europe/Berlin')
    before = AfrrActivationForecast(CbmpSeries(data, t0), rule, setpoint=AfrrSetpoint(setpoint.copy(), s0, mo)).stats(store.as_of(now))
    changed = setpoint.copy()
    changed[int((pd.Timestamp('2025-03-11 00:00', tz='Europe/Berlin') - s0).total_seconds()):] = 5000.0   # not yet known
    after = AfrrActivationForecast(CbmpSeries(data, t0), rule, setpoint=AfrrSetpoint(changed, s0, mo)).stats(store.as_of(now))
    assert before == after and before['source'] == 'history'
    cbmp_rule = AfrrActivationForecast(CbmpSeries(data, t0), rule).stats(store.as_of(now))
    assert 0 < before['k_pos'] < 1 and 0 < before['k_neg'] < 1 and before['k_pos'] != cbmp_rule['k_pos']


def _afrr_setup(asset, spec, days=(date(2025, 3, 10), date(2025, 3, 12)), setpoint: bool = False):
    from besslab.adapters.frequency import FrequencySeries, daily_activation_records
    from besslab.engine.simulator import AfrrPhysics, FcrPhysics, Simulation
    from besslab.forecasting.naive import ActivationRatioForecast, SameSlotMeanForecast
    from besslab.markets.auction import AuctionMarket
    from besslab.markets.capacity import CapacityAuctionMarket
    from besslab.strategies.milp import AfrrInputs, AuctionMilpStrategy, MilpSettings
    values, t0 = synthetic_frequency(START, END, seed=5)
    freq = FrequencySeries(values, t0)
    data, c0 = synthetic_cbmp(START, END, seed=6)
    cbmp = CbmpSeries(data, c0)
    store = SeriesStore(pd.concat([synthetic_day_ahead('syn', START, END, 60, seed=3), synthetic_fcr_prices('fcr', START, END, seed=2),
                                   synthetic_afrr_capacity('cap', START, END, seed=4),
                                   daily_activation_records(freq, START, END, 200.0)], ignore_index=True))
    rule = AfrrEnergyRule('syn', 10.0, 10.0)
    sp = None
    if setpoint:
        from besslab.adapters.afrr import AfrrSetpoint
        from besslab.adapters.synthetic import synthetic_afrr_setpoint
        sp = AfrrSetpoint(*synthetic_afrr_setpoint(START, END, seed=7))
    strategy = AuctionMilpStrategy({'day_ahead': SameSlotMeanForecast('syn'), 'fcr': SameSlotMeanForecast('fcr')},
                                   MilpSettings(time_limit_s=10, mip_rel_gap=1e-2), activation=ActivationRatioForecast(),
                                   afrr=AfrrInputs(AfrrCapacityBidForecast('cap', 0.3, 7), AfrrActivationForecast(cbmp, rule, setpoint=sp), rule))
    markets = [CapacityAuctionMarket('fcr', store, 'fcr', increment_mw=0.1), AfrrCapacityMarket(store, 'cap', 0.1),
               AuctionMarket('day_ahead', store, 'syn')]
    sim = Simulation(asset, spec, store, markets, strategy, *days, fcr=FcrPhysics(freq), afrr=AfrrPhysics(cbmp, sp))
    return sim, store, strategy


def test_milp_does_not_sell_the_same_headroom_twice(asset, spec):
    pytest.importorskip('highspy')
    from besslab.markets.auction import AuctionMarket
    from besslab.plant.throughput import ThroughputCounter
    from besslab.strategies.base import DecisionContext
    _, store, strategy = _afrr_setup(asset, spec)
    prod = AfrrCapacityMarket(store, 'cap', 0.1).products(DAY)
    now = prod.gate - pd.Timedelta(minutes=15)
    horizon = pd.date_range(now, prod.end, freq='15min', inclusive='left')
    fcr = pd.Series(np.where(horizon >= prod.starts[0], 0.4, 0.0), index=horizon)       # 0.4 MW FCR already awarded for the day
    ctx = DecisionContext(now, store.as_of(now), asset, spec, asset.e_initial, ThroughputCounter(asset, spec),
                          pd.Series(0.0, index=horizon), prod, fixed_reserve_mw=fcr,
                          upcoming={'day_ahead': AuctionMarket('day_ahead', store, 'syn').products(DAY)})
    decision = strategy.decide(ctx)
    assert decision.info['status'] in ('optimal', 'feasible')
    assert any(b.direction == 'pos' for b in decision.bids) or any(b.direction == 'neg' for b in decision.bids)
    plan = decision.plan
    in_day = plan.index >= prod.starts[0]
    assert decision.info['plan_afrr_pos_mw'] == pytest.approx(plan['afrr_pos_mw'][in_day].mean())
    assert decision.info['plan_fcr_mw'] == pytest.approx(0.4)
    assert decision.info['plan_afrr_capacity_eur'] > 0 and decision.info['plan_fcr_eur'] == 0   # FCR fixed, not decided here
    bat = plan['p_discharge_mw'] - plan['p_charge_mw']
    tol = 1e-6
    assert (bat + plan['reserve_mw'] + plan['afrr_pos_mw'] <= asset.power_discharge_mw + tol).all()
    assert (bat - plan['reserve_mw'] - plan['afrr_neg_mw'] >= -asset.power_charge_mw - tol).all()
    grid = bat - asset.aux_power_mw
    assert (grid + 1.25 * plan['reserve_mw'] + plan['afrr_pos_mw'] <= asset.power_discharge_mw + tol).all()
    assert (grid - 1.25 * plan['reserve_mw'] - plan['afrr_neg_mw'] >= -asset.power_charge_mw - tol).all()


def test_water_value_energy_bids_follow_soc_and_stay_causal(asset, spec):
    """Energy bids from the plan's marginal value of stored energy: a nearly empty store asks more for positive
    energy and pays more for negative energy than a nearly full one; before the decision the rule applies."""
    pytest.importorskip('highspy')
    from dataclasses import replace
    from besslab.markets.auction import AuctionMarket
    from besslab.plant.throughput import ThroughputCounter
    from besslab.strategies.base import DecisionContext
    _, store, strategy = _afrr_setup(asset, spec)
    strategy.afrr = replace(strategy.afrr, energy_bidding='water_value')
    prod = AuctionMarket('day_ahead', store, 'syn').products(DAY)
    now = prod.gate - pd.Timedelta(minutes=15)
    horizon = pd.date_range(now, prod.end, freq='15min', inclusive='left')
    awarded = pd.Series(np.where(horizon >= prod.starts[0], 0.1, 0.0), index=horizon)   # expected activation within the budget
    q = horizon[8]                                                       # a quarter hour two hours ahead
    bids = {}
    for label, energy in (('empty', asset.e_min + 0.05), ('full', asset.e_max - 0.05)):
        ctx = DecisionContext(now, store.as_of(now), asset, spec, energy, ThroughputCounter(asset, spec),
                              pd.Series(0.0, index=horizon), prod, fixed_afrr_mw=(awarded, awarded))
        decision = strategy.decide(ctx)
        assert decision.info['afrr_energy_values'] == 'ok'
        bids[label] = strategy.afrr_energy_bids(store.as_of(q - pd.Timedelta(minutes=25)), q)
        assert bids[label][0] > bids[label][1]                           # never buys back its own activation cheaper
        frame = strategy._energy_values[-1][1]
        assert (frame['cycle_value'][frame.index >= prod.starts[0]] > 0).all()   # the daily budget binds: EFC have a price
    assert bids['empty'][0] > bids['full'][0] and bids['empty'][1] > bids['full'][1]
    early = store.as_of(now - pd.Timedelta(minutes=1))                   # no plan decided yet at that time: the rule
    assert strategy.afrr_energy_bids(early, q) == strategy.afrr.rule.bids(early, q)


def test_soc_guard_prices_out_the_direction_that_would_leave_the_soc_window(asset, spec):
    """With the measured energy plus the plan's change until the end of the quarter hour, a direction whose full
    activation for soc_guard_h would leave the SOC window is bid at the cap; otherwise the bids are unchanged."""
    pytest.importorskip('highspy')
    from dataclasses import replace
    from besslab.markets.auction import AuctionMarket
    from besslab.plant.throughput import ThroughputCounter
    from besslab.strategies.base import DecisionContext, EnergyGateState
    _, store, strategy = _afrr_setup(asset, spec)
    strategy.afrr = replace(strategy.afrr, soc_guard_h=0.5)
    prod = AuctionMarket('day_ahead', store, 'syn').products(DAY)
    now = prod.gate - pd.Timedelta(minutes=15)
    horizon = pd.date_range(now, prod.end, freq='15min', inclusive='left')
    ctx = DecisionContext(now, store.as_of(now), asset, spec, asset.e_initial, ThroughputCounter(asset, spec),
                          pd.Series(0.0, index=horizon), prod)
    strategy.decide(ctx)
    q = horizon[8]
    gate = q - pd.Timedelta(minutes=25)
    measured = gate.floor('15min')
    view = store.as_of(gate)
    rule, cap = strategy.afrr.rule.bids(view, q), strategy.afrr.energy_bid_cap_eur_per_mwh
    change = strategy._planned_change(gate, measured, q + pd.Timedelta(minutes=15))
    state = lambda e: EnergyGateState(e - change, measured, 0.5, 0.5)     # stored energy e at the end of the quarter hour
    assert strategy.afrr_energy_bids(view, q, state((asset.e_min + asset.e_max) / 2)) == rule
    assert strategy.afrr_energy_bids(view, q, state(asset.e_max)) == (rule[0], -cap)
    assert strategy.afrr_energy_bids(view, q, state(asset.e_min)) == (cap, rule[1])
    assert strategy.afrr_energy_bids(view, q, EnergyGateState(None, measured, 0.5, 0.5)) == rule


def test_committed_reserve_without_headroom_keeps_later_decisions_solvable(asset, spec):
    """Fixed quarter hours whose schedule leaves no headroom for the committed reserve (e.g. a partly filled
    intraday buy) must not make the next decision infeasible: headroom is soft and reported."""
    pytest.importorskip('highspy')
    from besslab.markets.auction import AuctionMarket
    from besslab.plant.throughput import ThroughputCounter
    from besslab.strategies.base import DecisionContext
    _, store, strategy = _afrr_setup(asset, spec)
    prod = AuctionMarket('day_ahead', store, 'syn').products(DAY)
    now = prod.gate - pd.Timedelta(minutes=15)
    horizon = pd.date_range(now, prod.starts[-1] + pd.Timedelta(hours=1), freq='15min', inclusive='left')
    today = (horizon >= now + pd.Timedelta(hours=1)) & (horizon < now + pd.Timedelta(hours=2))
    fcr = pd.Series(np.where(today, 0.5, 0.0), index=horizon)       # 1.25 x 0.5 + 0.5 aFRR+ > 1 MW at schedule 0
    pos = pd.Series(np.where(today, 0.5, 0.0), index=horizon)
    ctx = DecisionContext(now, store.as_of(now), asset, spec, asset.e_initial, ThroughputCounter(asset, spec),
                          pd.Series(0.0, index=horizon), prod, fixed_reserve_mw=fcr,
                          fixed_afrr_mw=(pos, pd.Series(0.0, index=horizon)))
    decision = strategy.decide(ctx)
    assert decision.info['status'] in ('optimal', 'feasible')
    assert decision.info['planned_headroom_violation_mwh'] > 0
    assert decision.bids                                                 # tomorrow is still traded


def test_replay_with_fcr_afrr_and_day_ahead(asset, spec):
    pytest.importorskip('highspy')
    from besslab.evaluation.kpis import compute_kpis
    from besslab.settlement.book import afrr_energy_cashflows, fill_cashflows, reserve_cashflows
    sim, _, _ = _afrr_setup(asset, spec)
    res = sim.run()
    tel = res.telemetry[res.telemetry['in_period']]
    cash = pd.concat([fill_cashflows(res.fills, {}), reserve_cashflows(res.awards, {}), afrr_energy_cashflows(tel)], ignore_index=True)
    kpis = compute_kpis(res, asset, spec, cash)
    assert kpis['energy_balance_error_mwh'] == pytest.approx(0.0, abs=1e-6)
    assert kpis['bids_rejected'] == 0
    assert set(res.decisions['market']) == {'fcr', 'afrr', 'day_ahead'}
    assert (res.awards['market'] == 'afrr').any()
    assert kpis['afrr_pos_mwh'] + kpis['afrr_neg_mwh'] > 0
    assert kpis['net_result_eur'] == pytest.approx(cash[cash['delivery_start'] >= res.period_start]['amount_eur'].sum(), abs=0.05)
    # physical delivery keeps FCR and aFRR within the power limit on top of the schedule
    assert kpis['afrr_shortfall_mwh'] <= 0.05 * (kpis['afrr_request_pos_mwh'] + kpis['afrr_request_neg_mwh'])


def test_replay_with_setpoint_activation_requests_what_the_merit_order_gives(asset, spec):
    pytest.importorskip('highspy')
    sim, _, _ = _afrr_setup(asset, spec, setpoint=True)
    res = sim.run()
    tel = res.telemetry[res.telemetry['in_period'] & (res.telemetry['afrr_pos_reserved_mw'] + res.telemetry['afrr_neg_reserved_mw'] > 0)]
    assert len(tel) and tel[['afrr_request_pos_mwh', 'afrr_request_neg_mwh']].to_numpy().sum() > 0
    sp = sim.afrr.setpoint
    for _, r in tel.head(40).iterrows():                            # no extra ramp: the request is the merit-order activation
        up, dn = sp.activation(r['start'], r['start'], 900, r['afrr_bid_pos_eur_per_mwh'], r['afrr_bid_neg_eur_per_mwh'],
                               r['afrr_pos_reserved_mw'], r['afrr_neg_reserved_mw'])
        assert r['afrr_request_pos_mwh'] == pytest.approx(up.sum() / 3600)
        assert r['afrr_request_neg_mwh'] == pytest.approx(dn.sum() / 3600)

from datetime import date

import pandas as pd
import pytest

from besslab.adapters.synthetic import synthetic_day_ahead
from besslab.core.config import AssetSpec, ThroughputSpec
from besslab.data.store import SeriesStore
from besslab.markets.auction import DayAheadMarket
from besslab.plant.throughput import ThroughputCounter
from besslab.strategies.base import DecisionContext


@pytest.fixture
def asset():
    return AssetSpec(energy_nominal_mwh=2.0, soc_min=0.1, soc_max=0.9, initial_soc=0.5, power_charge_mw=1.0,
                     power_discharge_mw=1.0, grid_import_limit_mw=1.0, grid_export_limit_mw=1.0,
                     eta_conv=0.975, eta_cell=0.975, aux_power_mw=0.005)


@pytest.fixture
def spec():
    return ThroughputSpec()


@pytest.fixture
def synthetic_store():
    return SeriesStore(synthetic_day_ahead('syn', date(2025, 3, 1), date(2025, 3, 20), 60, seed=3))


def make_context(store, asset, spec, day, fixed=None, energy=None, counter=None):
    """Decision context as the simulator builds it: 15 min before the day-ahead gate of `day`."""
    market = DayAheadMarket(store, 'syn')
    products = market.products(day)
    now = products.gate - pd.Timedelta(minutes=15)
    horizon = pd.date_range(now, products.starts[-1] + pd.Timedelta(minutes=products.minutes), freq='15min', inclusive='left')
    fixed = pd.Series(0.0, index=horizon) if fixed is None else fixed.reindex(horizon, fill_value=0.0)
    return DecisionContext(now, store.as_of(now), asset, spec, asset.e_initial if energy is None else energy,
                           counter or ThroughputCounter(asset, spec), fixed, products)

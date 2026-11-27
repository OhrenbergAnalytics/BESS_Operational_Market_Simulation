"""Run experiments: load data once, expand the sweep, simulate each variant, write comparable results.

Each run directory contains the resolved configuration, a manifest (assumptions, data availability
bases, market rule status, solver, diagnostic flags), telemetry, fills, cashflows, decisions and KPIs.
summary.csv lines up all variants with their overrides for direct comparison.
"""
from __future__ import annotations

import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from besslab import __version__
from besslab.adapters.epex import read_auctions
from besslab.adapters.frequency import FrequencySeries, daily_activation_records
from besslab.adapters.afrr import AfrrSetpoint, CbmpSeries, read_afrr_capacity_results
from besslab.adapters.entsoe import (DE_LU, INTRADAY_RULE, LOAD_RULE, WIND_SOLAR_RULE, read_load_forecast,
                                     read_wind_solar_forecast)
from besslab.adapters.netztransparenz import read_rebap
from besslab.adapters.regelleistung import read_fcr_results
from besslab.adapters.synthetic import (synthetic_afrr_capacity, synthetic_afrr_setpoint, synthetic_cbmp, synthetic_day_ahead, synthetic_fcr_prices,
                                        synthetic_frequency, synthetic_intraday_auction, synthetic_rebap)
from besslab.core.config import build_asset, build_throughput, expand_sweep, load_experiment, spec_dict
from besslab.data.store import SeriesStore
from besslab.controllers.reserve import ControllerSettings, StandardController
from besslab.engine.simulator import AfrrPhysics, FcrPhysics, Simulation
from besslab.evaluation.kpis import cash_kpis, compute_kpis
from besslab.forecasting.fundamental import ResidualLoadRegressionForecast
from besslab.forecasting.reserve import ReserveFeatures, ReservePriceRegression
from besslab.forecasting.naive import (ActivationRatioForecast, FcrActivationTruth, SameSlotMeanForecast,
                                       SpreadToReferenceForecast, TruthForecast)
from besslab.markets.auction import AuctionMarket
from besslab.forecasting.afrr import (AfrrAcceptanceOracle, AfrrActivationForecast, AfrrActivationTruth,
                                     AfrrCapacityBidForecast, AfrrCapacityTruth, AfrrEnergyBidOracle, AfrrEnergyRule)
from besslab.markets.capacity import AfrrCapacityMarket, CapacityAuctionMarket
from besslab.markets.continuous import ContinuousMarket, ContinuousPriceForecast, ContinuousPriceTruth, ContinuousSettings
from besslab.adapters.epex_trades import TradeTape
from dataclasses import fields as dataclass_fields
from besslab.markets.rules import MARKET_ORDER, auction_rules, capacity_rules
from besslab.settlement.book import afrr_energy_cashflows, fill_cashflows, imbalance_cashflows, reserve_cashflows
from besslab.strategies.budget import AllocationSettings
from besslab.strategies.milp import AfrrInputs, AuctionMilpStrategy, MilpSettings
from besslab.strategies.threshold import DayAheadThresholdStrategy, ThresholdSettings


def load_store(cfg: dict) -> tuple[SeriesStore, list[dict]]:
    """Build the data store from cfg['data']; returns store and data-source descriptions."""
    base = Path(cfg['_config_path']).parent
    store, sources = SeriesStore(), []
    for name, spec in cfg['data'].items():
        adapter = spec['adapter']
        if adapter == 'series_parquet':
            # prepared series in the canonical store layout (e.g. the public demo data); optional series_ids filter
            path = (base / spec['path']).resolve()
            records = pd.read_parquet(path)
            if spec.get('series_ids'):
                records = records[records['series_id'].isin(spec['series_ids'])]
                missing = sorted(set(spec['series_ids']) - set(records['series_id']))
                if missing:
                    raise ValueError(f'{name}: series {missing} not in {path.name}')
            store.add(records)
            sources.append(dict(name=name, adapter=adapter, path=path.as_posix(), note=spec.get('note', 'prepared series'),
                                series_id=sorted(records['series_id'].unique()), rows=len(records),
                                availability_basis=sorted(records['availability_basis'].dropna().unique())))
            continue
        elif adapter in ('epex_day_ahead', 'epex_auction'):
            market = spec.get('market', 'day_ahead')
            paths = [(base / p).resolve() for p in spec['paths']]
            records = read_auctions(paths, spec['series_id'], market)
            sources.append(dict(name=name, adapter='epex_auction', market=market, paths=[p.as_posix() for p in paths]))
        elif adapter == 'synthetic':
            records = synthetic_day_ahead(spec['series_id'], spec['start'], spec['end'],
                                          spec.get('resolution_minutes', 60), spec.get('seed', 0))
            sources.append(dict(name=name, adapter='synthetic', note='synthetic prices, not market data'))
        elif adapter == 'synthetic_intraday_auction':
            records = synthetic_intraday_auction(spec['market'], spec['series_id'], spec['start'], spec['end'],
                                                 spec.get('seed', 0), spec.get('base_seed', 0))
            sources.append(dict(name=name, adapter=adapter, market=spec['market'], note='synthetic prices, not market data'))
        elif adapter == 'regelleistung_fcr':
            paths = [(base / p).resolve() for p in spec['paths']]
            records = pd.concat([read_fcr_results(p, spec['series_id']) for p in paths], ignore_index=True)
            sources.append(dict(name=name, adapter=adapter, paths=[p.as_posix() for p in paths]))
        elif adapter == 'regelleistung_afrr':
            paths = [(base / p).resolve() for p in spec['paths']]
            records = pd.concat([read_afrr_capacity_results(p, spec['series_id']) for p in paths], ignore_index=True)
            sources.append(dict(name=name, adapter=adapter, paths=[p.as_posix() for p in paths]))
        elif adapter == 'synthetic_afrr_capacity':
            records = synthetic_afrr_capacity(spec['series_id'], spec['start'], spec['end'], spec.get('seed', 0))
            sources.append(dict(name=name, adapter=adapter, note='synthetic prices, not market data'))
        elif adapter in ('cbmp_npy', 'synthetic_cbmp'):
            sources.append(dict(name=name, adapter=adapter, path=spec.get('path'),
                                note='aFRR cross-border marginal prices (4 s), used by the activation model and forecast'))
            continue
        elif adapter in SETPOINT_ADAPTERS:
            sources.append(dict(name=name, adapter=adapter, path=spec.get('path'),
                                note={'afrr_setpoint_npy': 'German aFRR setpoint (1 s), activation model and forecast',
                                      'afrr_merit_order': 'German aFRR energy-bid merit order per quarter hour (D12), activation model and forecast',
                                      'synthetic_afrr_setpoint': 'synthetic aFRR setpoint and merit order, not market data'}[adapter]))
            continue
        elif adapter == 'netztransparenz_rebap':
            path = (base / spec['path']).resolve()
            records = read_rebap(path, spec['series_id'])
            sources.append(dict(name=name, adapter=adapter, path=path.as_posix(),
                                note='imbalance price (reBAP), used only for settlement'))
        elif adapter in ('entsoe_load_forecast', 'entsoe_wind_solar_forecast'):
            paths = sorted({p.resolve() for pattern in spec['paths'] for p in base.glob(pattern)})
            if not paths:
                raise ValueError(f'{name}: no files match {spec["paths"]}')
            area = spec.get('area_code', DE_LU)
            if adapter == 'entsoe_load_forecast':
                records = read_load_forecast(paths, spec['series_id'], area, spec.get('available', LOAD_RULE))
            else:
                records = read_wind_solar_forecast(paths, spec['series_id'], area, spec.get('day_ahead_available', WIND_SOLAR_RULE),
                                                   spec.get('intraday_available', INTRADAY_RULE))
            sources.append(dict(name=name, adapter=adapter, area_code=area, paths=[p.as_posix() for p in paths],
                                note='ENTSO-E forecast used as price-forecast input'))
        elif adapter == 'synthetic_rebap':
            records = synthetic_rebap(spec['series_id'], spec['start'], spec['end'], spec.get('seed', 0))
            sources.append(dict(name=name, adapter=adapter, note='synthetic imbalance prices, not market data'))
        elif adapter == 'synthetic_fcr':
            records = synthetic_fcr_prices(spec['series_id'], spec['start'], spec['end'], spec.get('seed', 0))
            sources.append(dict(name=name, adapter=adapter, note='synthetic prices, not market data'))
        elif adapter in ('frequency_npy', 'synthetic_frequency'):
            freq = load_frequency(cfg)
            warmup_start = pd.Timestamp(cfg['period']['start']) - pd.Timedelta(days=10)   # days outside the data are skipped
            records = daily_activation_records(freq, warmup_start, cfg['period']['end'], spec.get('full_activation_mhz', 200.0))
            sources.append(dict(name=name, adapter=adapter, path=spec.get('path'), series_id='fcr_activation_abs/net',
                                note='daily FCR activation statistics derived from one-second frequency'))
            store.add(records)
            sources[-1].update(rows=len(records), availability_basis=sorted(records['availability_basis'].unique()))
            continue
        else:
            raise ValueError(f'Unknown adapter {adapter!r}')
        store.add(records)
        sources[-1].update(series_id=spec['series_id'], rows=len(records),
                           availability_basis=sorted(records['availability_basis'].unique()))
    return store, sources


IMBALANCE_ADAPTERS = ('netztransparenz_rebap', 'synthetic_rebap')
IMBALANCE_NOTE = ('deviation of the delivered grid power from the schedule (FCR activation excluded) settled per quarter hour '
                  'at reBAP, single price: long positions are credited, short ones pay; the strategy does not see reBAP; '
                  'FCR non-delivery is reported but not penalised')


def is_imbalance_source(spec: dict) -> bool:
    """reBAP adapters, or prepared series (adapter series_parquet) marked with role: imbalance_price."""
    return spec['adapter'] in IMBALANCE_ADAPTERS or spec.get('role') == 'imbalance_price'


def imbalance_prices(cfg: dict, store: SeriesStore) -> tuple[pd.Series, pd.Series] | None:
    """(long, short) imbalance price per quarter-hour start from the configured reBAP source, or None."""
    spec = next((s for s in cfg['data'].values() if is_imbalance_source(s)), None)
    if spec is None:
        return None
    start = pd.Timestamp(cfg['period']['start']).tz_localize('Europe/Berlin')
    end = pd.Timestamp(cfg['period']['end']).tz_localize('Europe/Berlin')
    return tuple(store.truth(f"{spec['series_id']}_{side}", start, end)['value'] for side in ('long', 'short'))


def load_frequency(cfg: dict) -> FrequencySeries | None:
    """One-second frequency for the FCR physics: memory-mapped derived file or deterministic synthetic series."""
    spec = next((s for s in cfg['data'].values() if s['adapter'] in ('frequency_npy', 'synthetic_frequency')), None)
    if spec is None:
        return None
    if spec['adapter'] == 'frequency_npy':
        return FrequencySeries.load((Path(cfg['_config_path']).parent / spec['path']).resolve())
    values, t0 = synthetic_frequency(spec['start'], spec['end'], spec.get('seed', 0))
    return FrequencySeries(values, t0)


_CBMP: dict[str, CbmpSeries] = {}


def load_cbmp(cfg: dict) -> CbmpSeries | None:
    """aFRR cross-border marginal prices: memory-mapped derived file or deterministic synthetic series."""
    spec = next((s for s in cfg['data'].values() if s['adapter'] in ('cbmp_npy', 'synthetic_cbmp')), None)
    if spec is None:
        return None
    if spec['adapter'] == 'cbmp_npy':
        path = (Path(cfg['_config_path']).parent / spec['path']).resolve()
        return _CBMP.setdefault(path.as_posix(), CbmpSeries.load(path))
    data, t0 = synthetic_cbmp(spec['start'], spec['end'], spec.get('seed', 0))
    return CbmpSeries(data, t0)


SETPOINT_ADAPTERS = ('afrr_setpoint_npy', 'afrr_merit_order', 'synthetic_afrr_setpoint')
AFRR_ACTIVATION_MODELS = ('cbmp', 'setpoint_merit_order')
_SETPOINT: dict[str, AfrrSetpoint] = {}


def afrr_activation_model(cfg: dict) -> str:
    """market.afrr.activation: 'cbmp' (default; bid activated while the CBMP beats it) or 'setpoint_merit_order'
    (German setpoint above the MW of better bids in the German merit order)."""
    model = (cfg['market'].get('afrr') or {}).get('activation', 'cbmp')
    if model not in AFRR_ACTIVATION_MODELS:
        raise ValueError(f'market.afrr.activation={model!r}; allowed: {AFRR_ACTIVATION_MODELS}')
    return model


def load_afrr_setpoint(cfg: dict) -> AfrrSetpoint | None:
    """German setpoint and merit order for the setpoint activation model (None for the CBMP model)."""
    if 'afrr' not in cfg['market'] or afrr_activation_model(cfg) != 'setpoint_merit_order':
        return None
    specs = {s['adapter']: s for s in cfg['data'].values() if s['adapter'] in SETPOINT_ADAPTERS}
    if 'synthetic_afrr_setpoint' in specs:
        s = specs['synthetic_afrr_setpoint']
        return AfrrSetpoint(*synthetic_afrr_setpoint(s['start'], s['end'], s.get('seed', 0)))
    if not {'afrr_setpoint_npy', 'afrr_merit_order'} <= set(specs):
        raise ValueError("market.afrr.activation 'setpoint_merit_order' needs data entries with adapters afrr_setpoint_npy "
                         "and afrr_merit_order (or synthetic_afrr_setpoint)")
    base = Path(cfg['_config_path']).parent
    setpoint = (base / specs['afrr_setpoint_npy']['path']).resolve()
    merit = (base / specs['afrr_merit_order']['path']).resolve()
    key = f'{setpoint.as_posix()}|{merit.as_posix()}'
    if key not in _SETPOINT:
        _SETPOINT[key] = AfrrSetpoint.load(setpoint, merit)
    return _SETPOINT[key]


def configured_markets(cfg: dict) -> list[str]:
    unknown = set(cfg['market']) - set(MARKET_ORDER)
    if unknown:
        raise ValueError(f'Unknown markets {sorted(unknown)}; known: {MARKET_ORDER}')
    return [m for m in MARKET_ORDER if m in cfg['market']]


_TAPES: dict[str, TradeTape] = {}


def continuous_setup(cfg: dict) -> tuple[TradeTape, ContinuousSettings] | None:
    """Trade tape (shared per process) and execution settings of the continuous intraday market."""
    mc = cfg['market'].get('idc')
    if not mc:
        return None
    path = (Path(cfg['_config_path']).parent / mc['trades']).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f'Trade tape folder not found: {path} (prepare it with besslab.adapters.epex_trades.prepare_trades)')
    # A missing day file would read as a day without trades (missing != zero): require one per delivery day.
    days = pd.date_range(pd.Timestamp(str(cfg['period']['start'])), pd.Timestamp(str(cfg['period']['end'])), freq='D', inclusive='left')
    missing = [f'{d:%Y%m%d}' for d in days if not (path / f'qh_cont_{d:%Y%m%d}.parquet').exists()]
    if missing:
        raise FileNotFoundError(f'Trade tape {path} lacks {len(missing)} delivery days of the period '
                                f'({missing[0]} .. {missing[-1]}); prepare them with besslab.adapters.epex_trades.prepare_trades')
    tape =_TAPES.setdefault(path.as_posix(), TradeTape(path))
    names = {f.name for f in dataclass_fields(ContinuousSettings)}
    return tape, ContinuousSettings(**{k: v for k, v in mc.items() if k in names})


FORECAST_TYPES = ('same_slot_mean', 'residual_load')


def build_forecasts(cfg: dict, store: SeriesStore, perfect: bool) -> dict:
    """Day-ahead: same-slot mean, or with forecast type 'residual_load' a regression on the ENTSO-E residual
    load forecast. FCR: same-slot mean. IDA1-3: spread to the latest earlier energy auction already
    published, before any is published the day-ahead forecast plus the spread to the day-ahead.
    Continuous intraday: VWAP of recently observed trades (also for perfect foresight)."""
    markets = configured_markets(cfg)
    series = {m: cfg['market'][m]['series_id'] for m in markets if m not in ('idc', 'afrr')}
    idc = continuous_setup(cfg)
    idc_forecast = ContinuousPriceTruth if 'idc' in foresight_groups(cfg) else ContinuousPriceForecast
    extra = {'idc': idc_forecast(*idc)} if idc else {}
    if perfect:
        return {**{m: TruthForecast(store, sid) for m, sid in series.items()}, **extra}
    fc_cfg = cfg['strategy'].get('forecast', {})
    lookback = fc_cfg.get('lookback_days', 7)
    energy = [m for m in markets if m not in ('fcr', 'afrr', 'idc')]
    forecasts = {}
    for market in series:
        if market == 'day_ahead' and fc_cfg.get('type') == 'residual_load':
            forecasts[market] = ResidualLoadRegressionForecast(series[market], fc_cfg['load_series'], fc_cfg['wind_solar_series'],
                                                               fc_cfg.get('regression_days', 28), fc_cfg.get('min_days', 14), lookback)
        elif market in ('day_ahead', 'fcr'):
            forecasts[market] = SameSlotMeanForecast(series[market], lookback)
    for market in series:
        if market not in forecasts:
            # before the earlier auctions are published (capacity gates), the day-ahead forecast stands in for them
            earlier = [series[m] for m in reversed(energy[:energy.index(market)])]
            forecasts[market] = SpreadToReferenceForecast(series[market], earlier, lookback, forecasts.get(energy[0]))
    if fc_cfg.get('reserve', 'same_slot_mean') == 'regression':
        # one set of daily features (renewable share, day-ahead spread forecast) for all reserve prices
        features = ReserveFeatures(forecasts['day_ahead'], fc_cfg['load_series'], fc_cfg['wind_solar_series'])
        days = fc_cfg.get('regression_days', 28), fc_cfg.get('min_days', 14)
        if 'fcr' in series:
            forecasts['fcr'] = ReservePriceRegression(series['fcr'], features, *days)
        if 'afrr' in markets:
            for d in ('pos', 'neg'):
                forecasts[f'afrr_capacity_{d}'] = ReservePriceRegression(f"{cfg['market']['afrr']['series_id']}_marginal_{d}", features, *days)
    groups = foresight_groups(cfg)
    truth = [m for m in series if FORESIGHT_GROUP.get(m) in groups or m in groups]
    return {**forecasts, **{m: TruthForecast(store, series[m]) for m in truth}, **extra}


FORESIGHT_GROUP = {'fcr': 'reserve', 'afrr': 'reserve', 'day_ahead': 'energy_auctions', 'ida1': 'energy_auctions',
                   'ida2': 'energy_auctions', 'ida3': 'energy_auctions'}
FORESIGHT_SINGLE = ('fcr', 'afrr')          # reserve markets that can also be given foresight one at a time
# beyond prices: realised aFRR activation and CBMP (plan and energy bids at the gate), realised IDC trade prices,
# realised FCR activation (plan); with strategy.type perfect_foresight these make the foresight complete
FORESIGHT_EXTRA = ('afrr_energy', 'idc', 'fcr_activation')


def foresight_groups(cfg: dict) -> set[str]:
    """Diagnostic partial foresight (`strategy.foresight`): realised prices for one market group only, for the
    waterfall. 'reserve' = FCR price and aFRR capacity bid at the realised price (`strategy.afrr.truth_price`);
    'fcr' or 'afrr' = only that reserve market; 'energy_auctions' = DA and IDA1-3; 'afrr_energy' = realised aFRR
    activation and CBMP (activation profile in the plan, energy bids at the gate by AfrrEnergyBidOracle); 'idc' =
    VWAP of the trades that will execute while an order lives (ContinuousPriceTruth); 'fcr_activation' = realised FCR
    activation per quarter hour in the plan. Without 'idc' the IDC keeps its causal VWAP feed.
    Any group marks the strategy as using future information."""
    groups = set(cfg['strategy'].get('foresight') or [])
    allowed = set(FORESIGHT_GROUP.values()) | set(FORESIGHT_SINGLE) | set(FORESIGHT_EXTRA)
    unknown = groups - allowed
    if unknown:
        raise ValueError(f'Unknown strategy.foresight {sorted(unknown)}; allowed: {sorted(allowed)}')
    return groups


def afrr_foresight(cfg: dict) -> bool:
    groups = foresight_groups(cfg)
    return 'reserve' in groups or 'afrr' in groups


def build_strategy(cfg: dict, store: SeriesStore):
    strat = cfg['strategy']
    kind = strat['type']
    forecast_cfg = strat.get('forecast', {'type': 'same_slot_mean', 'lookback_days': 7})
    if forecast_cfg.get('type', 'same_slot_mean') not in FORECAST_TYPES:
        raise ValueError(f'Unknown forecast {forecast_cfg["type"]!r}; expected one of {FORECAST_TYPES}')
    fee = cfg['market']['day_ahead'].get('fee_eur_per_mwh', 0.0)
    if kind in ('milp', 'perfect_foresight'):
        milp_cfg = dict(strat.get('milp', {}))
        allocation = AllocationSettings(**milp_cfg.pop('annual_allocation', {}))
        if 'anticipate' in milp_cfg:
            milp_cfg['anticipate'] = tuple(milp_cfg['anticipate'])
        fcr_cfg = cfg['market'].get('fcr', {})
        activation = ActivationRatioForecast(lookback_days=forecast_cfg.get('lookback_days', 7)) if fcr_cfg else None
        if fcr_cfg and 'fcr_activation' in foresight_groups(cfg):
            activation = FcrActivationTruth(load_frequency(cfg), fcr_full_activation_mhz(cfg))
        forecasts = build_forecasts(cfg, store, kind == 'perfect_foresight')
        strategy = AuctionMilpStrategy(forecasts,
                                       MilpSettings(fee_eur_per_mwh=fee, annual_allocation=allocation,
                                                    fcr_pool_fee_share=fcr_pool_fee(cfg), afrr_pool_fee_share=pool_fee(cfg, 'afrr'),
                                                    fcr_bid_price_eur_per_mw=fcr_cfg.get('bid_price_eur_per_mw'), **milp_cfg),
                                       activation=activation,
                                       afrr=build_afrr_inputs(cfg, store, kind == 'perfect_foresight' or afrr_foresight(cfg),
                                                              forecasts))
        if kind == 'perfect_foresight':
            strategy.name = 'perfect_foresight'
        return strategy
    if kind == 'threshold':
        return DayAheadThresholdStrategy(build_forecasts(cfg, store, False)['day_ahead'], ThresholdSettings(**strat.get('threshold', {})))
    raise ValueError(f'Unknown strategy {kind!r}')


def fcr_full_activation_mhz(cfg: dict) -> float:
    """Frequency deviation of full FCR activation, as used for the daily activation statistics."""
    spec = next((s for s in cfg['data'].values() if s['adapter'] in ('frequency_npy', 'synthetic_frequency')), {})
    return float(spec.get('full_activation_mhz', 200.0))


def controller_settings(cfg: dict) -> ControllerSettings:
    """Technical controller from the `controller` block (priority, afrr_full_activation_s); defaults = realistic."""
    cc = dict(cfg.get('controller') or {})
    names = {f.name for f in dataclass_fields(ControllerSettings)}
    unknown = set(cc) - names
    if unknown:
        raise ValueError(f'Unknown controller keys {sorted(unknown)}; allowed: {sorted(names)}')
    return ControllerSettings(**cc)


def afrr_full_activation_s(cfg: dict) -> float:
    """Ramp of the requested aFRR setpoint; default: market rule for the CBMP model, 0 for the setpoint model (the
    measured German setpoint carries the dynamics), as in StandardController.full_activation_s."""
    fat = controller_settings(cfg).afrr_full_activation_s
    if fat is not None:
        return float(fat)
    if 'afrr' in cfg['market'] and afrr_activation_model(cfg) == 'setpoint_merit_order':
        return 0.0
    return capacity_rules('afrr', pd.Timestamp(cfg['period']['start']).date()).full_activation_time_s


AFRR_STRATEGY_KEYS = {'capacity_bid_rule', 'capacity_quantile', 'capacity_lookback_days', 'capacity_factor',
                      'capacity_factor_grid', 'capacity_cap_multiple', 'capacity_cap_days', 'energy_pos_margin',
                      'energy_neg_margin', 'energy_bidding', 'energy_bid_cap_eur_per_mwh', 'soc_guard_h',
                      'activation_lookback_days', 'truth_price'}


TRUTH_PRICES = ('marginal', 'average', 'own_bid_capped')   # diagnostic aFRR capacity bid under foresight


def build_afrr_inputs(cfg: dict, store: SeriesStore, perfect: bool, forecasts: dict | None = None) -> AfrrInputs | None:
    """aFRR bidding inputs from strategy.afrr: capacity bid from past marginal prices, quantile or persistence
    rule (perfect foresight: the realised marginal price), energy bids = day-ahead price +- margin, activation forecast from past CBMP."""
    if 'afrr' not in cfg['market']:
        return None
    sc = dict(cfg['strategy'].get('afrr') or {})
    unknown = set(sc) - AFRR_STRATEGY_KEYS
    if unknown:
        raise ValueError(f'Unknown strategy.afrr keys {sorted(unknown)}; allowed: {sorted(AFRR_STRATEGY_KEYS)}')
    cbmp = load_cbmp(cfg)
    if cbmp is None:
        raise ValueError('aFRR market configured without a cbmp data entry (adapter cbmp_npy)')
    series = cfg['market']['afrr']['series_id']
    rule = AfrrEnergyRule(cfg['market']['day_ahead']['series_id'], sc.get('energy_pos_margin', 20.0), sc.get('energy_neg_margin', 20.0))
    rule_name = sc.get('capacity_bid_rule', 'quantile')
    price_forecasts = {d: (forecasts or {}).get(f'afrr_capacity_{d}') for d in ('pos', 'neg')}
    if rule_name == 'forecast' and not perfect and None in price_forecasts.values():
        raise ValueError("strategy.afrr.capacity_bid_rule 'forecast' needs strategy.forecast.reserve: regression")
    causal = AfrrCapacityBidForecast(series, sc.get('capacity_quantile', 0.3), sc.get('capacity_lookback_days', 14),
                                     rule=rule_name, factor=sc.get('capacity_factor', 0.7),
                                     factor_grid=sc.get('capacity_factor_grid'),
                                     cap_multiple=sc.get('capacity_cap_multiple', 1.5), cap_days=sc.get('capacity_cap_days', 14),
                                     price_forecasts=price_forecasts if rule_name == 'forecast' else None)
    truth_price = sc.get('truth_price', 'marginal')
    if truth_price not in TRUTH_PRICES:
        raise ValueError(f'strategy.afrr.truth_price {truth_price!r}; allowed: {TRUTH_PRICES}')
    if not perfect:
        capacity = causal
    elif truth_price == 'own_bid_capped':
        capacity = AfrrAcceptanceOracle(causal, store, series)
    else:
        capacity = AfrrCapacityTruth(store, series, truth_price)
    setpoint = load_afrr_setpoint(cfg)
    cap = sc.get('energy_bid_cap_eur_per_mwh', 10_000.0)
    oracle = None
    if 'afrr_energy' in foresight_groups(cfg):
        activation = AfrrActivationTruth(cbmp, rule, store, afrr_full_activation_s(cfg), setpoint)
        oracle = AfrrEnergyBidOracle(setpoint, cbmp, cap)
    else:
        activation = AfrrActivationForecast(cbmp, rule, sc.get('activation_lookback_days', 7), full_activation_s=afrr_full_activation_s(cfg),
                                            setpoint=setpoint)
    return AfrrInputs(capacity, activation, rule, sc.get('energy_bidding', 'rule'), cap, sc.get('soc_guard_h'), oracle)


def pool_fee(cfg: dict, market: str) -> float:
    mc = cfg['market'].get(market, {})
    return float(mc.get('pool_fee_share', 0.0)) if mc.get('participation', 'pool') == 'pool' else 0.0


def fcr_pool_fee(cfg: dict) -> float:
    return pool_fee(cfg, 'fcr')


def build_markets(cfg: dict, store: SeriesStore) -> list:
    markets = []
    for m in configured_markets(cfg):
        mc = cfg['market'][m]
        if m == 'fcr':
            participation = mc.get('participation', 'pool')
            if participation not in ('pool', 'direct'):
                raise ValueError(f'market.fcr.participation={participation!r}; allowed: pool, direct')
            markets.append(CapacityAuctionMarket('fcr', store, mc['series_id'],
                                                 mc.get('increment_mw', 0.1) if participation == 'pool' else None))
        elif m == 'afrr':
            participation = mc.get('participation', 'pool')
            if participation not in ('pool', 'direct'):
                raise ValueError(f'market.afrr.participation={participation!r}; allowed: pool, direct')
            markets.append(AfrrCapacityMarket(store, mc['series_id'], mc.get('increment_mw', 0.1) if participation == 'pool' else None))
        elif m == 'idc':
            markets.append(ContinuousMarket(*continuous_setup(cfg)))
        else:
            markets.append(AuctionMarket(m, store, mc['series_id']))
    return markets


class RunProgress:
    """progress.json in the run folder (status, simulated share, elapsed and remaining time), rewritten at every
    simulated local midnight, so a display can follow runs in other processes (`besslab progress`, run_packed.ps1)."""

    def __init__(self, out_dir: Path, run_id: str):
        self.path, self.run_id, self.started = Path(out_dir) / 'progress.json', run_id, time.time()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, status: str, day=None, fraction: float = 0.0, error: str | None = None):
        elapsed = time.time() - self.started
        remaining = elapsed / fraction * (1 - fraction) if 0.005 < fraction < 1 else (0.0 if status == 'done' else None)
        record = dict(run_id=self.run_id, status=status, day=str(day) if day else None, fraction=round(fraction, 4),
                      started_at=datetime.fromtimestamp(self.started, timezone.utc).isoformat(),
                      updated_at=datetime.now(timezone.utc).isoformat(), elapsed_s=round(elapsed),
                      remaining_s=None if remaining is None else round(remaining), error=error)
        # readers never see a half-written file; on Windows the replace fails while a reader (progress display, virus
        # scanner) has the file open, so retry briefly and otherwise skip this update: progress must never stop a run
        tmp = self.path.with_suffix('.tmp')
        for attempt in range(5):
            try:
                tmp.write_text(json.dumps(record), encoding='utf-8')
                tmp.replace(self.path)
                return
            except OSError:
                time.sleep(0.2 * (attempt + 1))

    def on_day(self, day, fraction: float):
        self.write('running', day, float(fraction))


def progress_table(experiment_dir) -> pd.DataFrame:
    """One row per run folder with a progress.json: status, share done, elapsed, remaining, expected end (local)."""
    rows = []
    for path in sorted(Path(experiment_dir).glob('*/progress.json')):
        try:
            rec = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue                               # being replaced right now; next poll reads it
        rows.append(rec)
    return pd.DataFrame(rows)


def run_variant(variant: dict, store: SeriesStore, sources: list[dict], out_dir: Path, progress=None) -> dict:
    tracker = RunProgress(out_dir, variant['run_id'])
    tracker.write('starting')
    try:
        row = _run_variant(variant, store, sources, out_dir, progress, tracker)
    except Exception as exc:
        tracker.write('failed', error=f'{type(exc).__name__}: {exc}')
        raise
    tracker.write('done', fraction=1.0)
    return row


def _run_variant(variant: dict, store: SeriesStore, sources: list[dict], out_dir: Path, progress, tracker: RunProgress) -> dict:
    cfg = variant['config']
    asset, spec = build_asset(cfg), build_throughput(cfg)
    strategy = build_strategy(cfg, store)
    markets = build_markets(cfg, store)
    fcr = FcrPhysics(load_frequency(cfg), cfg['market']['fcr'].get('deadband_mhz', 0.0)) if 'fcr' in cfg['market'] else None
    afrr = AfrrPhysics(load_cbmp(cfg), load_afrr_setpoint(cfg)) if 'afrr' in cfg['market'] else None
    ctrl_settings = controller_settings(cfg)
    controller = StandardController(asset, ctrl_settings, fcr.frequency if fcr else None, fcr.deadband_mhz if fcr else 0.0,
                                    afrr.cbmp if afrr else None, afrr.setpoint if afrr else None)
    sim = Simulation(asset, spec, store, markets, strategy, cfg['period']['start'], cfg['period']['end'], fcr=fcr, afrr=afrr,
                     controller=controller)
    result = sim.run(progress=progress, on_day=tracker.on_day)
    tracker.write('writing results', fraction=0.999)
    fees = {m: cfg['market'][m].get('fee_eur_per_mwh', 0.0) for m in configured_markets(cfg) if m not in ('fcr', 'afrr')}
    parts = [fill_cashflows(result.fills, fees),
             reserve_cashflows(result.awards, {'fcr': fcr_pool_fee(cfg), 'afrr': pool_fee(cfg, 'afrr')}),
             afrr_energy_cashflows(result.telemetry[result.telemetry['in_period']])]
    prices = imbalance_prices(cfg, store)
    if prices:
        parts.append(imbalance_cashflows(result.telemetry, *prices))
    cashflows = pd.concat(parts, ignore_index=True)
    kpis = compute_kpis(result, asset, spec, cashflows, imbalance_priced=prices is not None)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.awards.to_csv(out_dir / 'reserve_awards.csv', index=False)
    result.telemetry.to_csv(out_dir / 'telemetry.csv', index=False)
    result.fills.to_csv(out_dir / 'fills.csv', index=False)
    cashflows.to_csv(out_dir / 'cashflows.csv', index=False)
    result.decisions.to_csv(out_dir / 'decisions.csv', index=False)
    result.rejected.to_csv(out_dir / 'rejected_bids.csv', index=False)
    result.counter.per_local_day().rename('efc').to_csv(out_dir / 'efc_per_day.csv', index_label='day')
    (out_dir / 'config.resolved.yaml').write_text(yaml.safe_dump(_plain(cfg), sort_keys=False, allow_unicode=True), encoding='utf-8')
    rules = {r.source: r.status for r in {(capacity_rules(m, d) if m in ('fcr', 'afrr') else auction_rules(m, d))
                                            for m in configured_markets(cfg) if m != 'idc' for d in result.days}}
    if afrr:
        sc = cfg['strategy'].get('afrr') or {}
        energy_bids = ('marginal cost of delivery from the latest plan decided before the energy gate (value of stored '
                       'energy and of the cycle budget)' if sc.get('energy_bidding') == 'water_value'
                       else 'day-ahead price of the quarter hour +- margin')
        if getattr(strategy, 'afrr', None) is not None and strategy.afrr.energy_oracle is not None:
            energy_bids = (f'DIAGNOSTIC: position in the realised German merit order that maximises the realised margin over '
                           f'the CBMP, from the marginal cost of {energy_bids} (aFRR energy foresight)')
        if sc.get('soc_guard_h') is not None:
            energy_bids += (f'; SOC guard: a direction whose full activation for {sc["soc_guard_h"]:g} h would leave the SOC window '
                            '(energy measured at the gate + planned change) is bid at the cap')
        capacity_bid = {'persistence': 'factor x latest published German marginal price of the block, capped at a multiple of its recent median',
                        'forecast': 'factor x forecast of the German marginal price of the block (joint reserve price regression)'
                        }.get(sc.get('capacity_bid_rule'), 'quantile of past German marginal prices')
        if getattr(strategy, 'afrr', None) is not None and isinstance(strategy.afrr.capacity, AfrrAcceptanceOracle):
            capacity_bid = (f'DIAGNOSTIC: {capacity_bid}, lowered to the realised German marginal price where it would have '
                            'been rejected (acceptance foresight, always accepted)')
        elif getattr(strategy, 'afrr', None) is not None and isinstance(strategy.afrr.capacity, AfrrCapacityTruth):
            capacity_bid = (f'DIAGNOSTIC: realised German {strategy.afrr.capacity.price} capacity price of the block '
                            '(foresight, always accepted)')
        if afrr_activation_model(cfg) == 'setpoint_merit_order':
            activation = ('German aFRR setpoint (1 s, D14) and German energy-bid merit order per quarter hour (D12): our bid '
                          'is activated with min(awarded capacity, setpoint level - MW of strictly better bids); small bidder '
                          'inserted into the published merit order. Setpoint and bid list of past days assumed known one day '
                          'after the day (assumption) for the activation forecast')
        else:
            activation = ('merit-order approximation from cross-border marginal prices (4 s): a positive energy bid is '
                          'activated when the up price reaches it, a negative bid when the down price is at or below it')
        rules['aFRR activation model'] = (
            f'{activation}; the requested setpoint ramps to its target within {afrr_full_activation_s(cfg):g} s (0 = at once); '
            f'paid at the CBMP on delivered energy (last price held while no CBMP is published); energy bids = {energy_bids} '
            f'(strategy.afrr); capacity bid = {capacity_bid}')
    rules['technical controller'] = (
        f'{controller.name}: {ctrl_settings}; asset ramp {asset.ramp_mw_per_s} MW/s (None = within 1 s), response delay '
        f'{asset.response_delay_s} s; reserve measured against the operating point; reserve_first moves the operating point '
        'away from the schedule (balancing-group deviation) to keep delivering reserve, pro_rata clips the total')
    idc_market = next((mk for mk in markets if isinstance(mk, ContinuousMarket)), None)
    if idc_market:
        rules['continuous intraday execution model'] = (
            f'assumptions: {idc_market.settings}; fills only against real trades after order placement, at the limit price, '
            f'capped by participation; quarter-hour products only; trading from local midnight of the delivery day')
        kpis |= {f'idc_{k}': (round(v, 3) if isinstance(v, float) else v) for k, v in idc_market.stats.items()}
    manifest = dict(
        run_id=variant['run_id'], variant=variant.get('variant'), experiment=cfg.get('name'),
        created_at=datetime.now(timezone.utc).isoformat(),
        besslab_version=__version__, python=platform.python_version(),
        overrides=_plain(variant['overrides']), asset=spec_dict(asset), throughput=spec_dict(spec),
        strategy=dict(name=strategy.name, uses_future_information=strategy.uses_future_information,
                      diagnostic_only=strategy.uses_future_information),
        assumptions={k: _plain(v) for k, v in variant['provenance'].items() if v.get('status') in ('assumption', 'sweep')},
        data_sources=_plain(sources), market_rules=rules,
        markets=configured_markets(cfg),
        imbalance_settlement=IMBALANCE_NOTE if prices else None,
        not_modelled=[*([] if prices else ['imbalance settlement price (imbalance energy reported, not priced)']), 'degradation / ageing cost',
                      *(['intraday auctions IDA1-3'] if 'ida1' not in cfg['market'] else []),
                      *(['FCR'] if 'fcr' not in cfg['market'] else
                        ['FCR non-delivery penalties (shortfall reported, not priced)',
                         'FCR activation energy is not treated as balancing-group deviation (assumption)']),
                      *(['continuous intraday'] if 'idc' not in cfg['market'] else
                        ['continuous intraday: hourly/half-hour products, trading before midnight of the delivery day, order-book queue position']),
                      *(['aFRR markets'] if 'afrr' not in cfg['market'] else
                        ['aFRR free energy bids without capacity award', 'aFRR tolerance band of the TSO settlement',
                         'aFRR non-delivery penalties (shortfall reported and settled as imbalance, not penalised)',
                         'effect of our own bids on aFRR capacity and energy clearing (small bidder at the margin)']),
                      'exchange fees unless configured',
                      'bid prices: energy auction bids are price-independent (volume only)'],
        kpis=kpis,
    )
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    return dict(run_id=variant['run_id'], variant=variant.get('variant'), strategy=strategy.name,
                diagnostic_only=strategy.uses_future_information,
                **{f'param.{k}': v for k, v in variant['overrides'].items()}, **kpis)


def run_experiment(path, out_root='results', only: list[str] | None = None, progress=None, workers: int = 1) -> pd.DataFrame:
    """Run all (or selected) sweep variants; workers > 1 runs variants in separate processes. A failed run does not stop
    the others; summary.csv keeps the finished ones (a re-run with `only` updates their rows) and the error is raised at
    the end."""
    experiment = load_experiment(path)
    all_variants = expand_sweep(experiment)
    variants = all_variants
    if only:
        variants = [v for v in variants if v['run_id'] in only]
        if not variants:
            raise ValueError(f'No run matches {only}')
    out = Path(out_root) / experiment['config'].get('name', Path(path).stem)
    rows, failed = [], {}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(_run_in_worker, v, out / v['run_id']): v['run_id'] for v in variants}
            for job in as_completed(jobs):
                try:
                    rows.append(job.result())
                    print(f'done {jobs[job]} ({len(rows) + len(failed)}/{len(variants)})', flush=True)
                except Exception as exc:              # one failed run must not discard the others
                    failed[jobs[job]] = f'{type(exc).__name__}: {exc}'
                    print(f'FAILED {jobs[job]}: {failed[jobs[job]]}', flush=True)
    else:
        store, sources = load_store(experiment['config'])
        for variant in variants:
            started = time.perf_counter()
            print(f'run {variant["run_id"]}', flush=True)
            try:
                rows.append(run_variant(variant, store, sources, out / variant['run_id'], progress))
                print(f'done {variant["run_id"]} in {time.perf_counter() - started:.0f} s', flush=True)
            except Exception as exc:
                failed[variant['run_id']] = f'{type(exc).__name__}: {exc}'
                print(f'FAILED {variant["run_id"]}: {failed[variant["run_id"]]}', flush=True)
    summary = pd.DataFrame(rows)
    previous = out / 'summary.csv'
    if only and previous.exists():                # a re-run of selected variants updates their rows, keeps the rest
        kept = pd.read_csv(previous)
        summary = pd.concat([kept[~kept['run_id'].isin(summary.get('run_id', pd.Series(dtype=str)))], summary], ignore_index=True)
    if not summary.empty:
        order = {v['run_id']: k for k, v in enumerate(all_variants)}
        summary = summary.sort_values('run_id', key=lambda ids: ids.map(order))
        out.mkdir(parents=True, exist_ok=True)
        summary.to_csv(previous, index=False)
    if failed:
        raise RuntimeError(f'{len(failed)} of {len(variants)} runs failed: {failed}')
    return summary


def settle_imbalance(experiment_dir, config_path) -> pd.DataFrame:
    """Price the deviations of finished runs at the configured imbalance price without re-simulating
    (strategies never see it). Rewrites cashflows.csv, the result KPIs in manifest.json and summary.csv;
    running it again gives the same result."""
    cfg = load_experiment(config_path)['config']
    price_data = {k: v for k, v in cfg['data'].items() if is_imbalance_source(v)}
    if not price_data:
        raise ValueError(f'{config_path}: no imbalance price source (adapter {IMBALANCE_ADAPTERS[0]}) under data')
    store, sources = load_store({**cfg, 'data': price_data})
    root = Path(experiment_dir)
    summary = pd.read_csv(root / 'summary.csv')
    for k, run_id in enumerate(summary['run_id']):
        run_dir = root / run_id
        run_cfg = yaml.safe_load((run_dir / 'config.resolved.yaml').read_text(encoding='utf-8'))
        prices = imbalance_prices({**cfg, 'period': run_cfg['period']}, store)
        tel = pd.read_csv(run_dir / 'telemetry.csv', usecols=['start', 'imbalance_mwh', 'in_period'])
        cash = pd.read_csv(run_dir / 'cashflows.csv')
        cash = pd.concat([cash[cash['category'] != 'imbalance'], imbalance_cashflows(tel, *prices)], ignore_index=True)
        cash.to_csv(run_dir / 'cashflows.csv', index=False)
        manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
        start, end = (pd.Timestamp(run_cfg['period'][b]).tz_localize('Europe/Berlin') for b in ('start', 'end'))
        result = cash_kpis(cash, start, end, manifest['kpis']['days'], True)
        manifest['kpis'].update(result)
        manifest['imbalance_settlement'] = IMBALANCE_NOTE
        manifest['not_modelled'] = [n for n in manifest['not_modelled'] if not n.startswith('imbalance settlement price')]
        manifest['data_sources'] = [s for s in manifest['data_sources'] if s['name'] not in price_data] + _plain(sources)
        (run_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
        run_cfg['data'] = {**run_cfg['data'], **price_data}
        (run_dir / 'config.resolved.yaml').write_text(yaml.safe_dump(_plain(run_cfg), sort_keys=False, allow_unicode=True), encoding='utf-8')
        for key, value in result.items():
            if key not in summary:
                summary[key] = pd.Series([None] * len(summary), dtype=object)
            summary.loc[k, key] = value
    summary.to_csv(root / 'summary.csv', index=False)
    return summary


def _run_in_worker(variant: dict, out_dir: Path) -> dict:
    """Process entry point: each worker builds its own store (read-only inputs, no shared state)."""
    RunProgress(out_dir, variant['run_id']).write('loading data')
    store, sources = load_store(variant['config'])
    return run_variant(variant, store, sources, out_dir)


def _plain(value):
    """YAML/JSON-friendly copy (dates -> ISO strings)."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, 'isoformat'):
        return value.isoformat()
    return value

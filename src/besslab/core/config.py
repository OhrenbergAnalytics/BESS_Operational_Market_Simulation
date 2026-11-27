"""Experiment configuration: asset and warranty specs as sweepable, provenance-tracked parameters.

YAML values are either plain or {value, status, source, note}. Unwrapping keeps the plain tree for
the model and a provenance table for the result manifest, so every assumption stays visible.
"""
from __future__ import annotations

import copy
import itertools
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

PROVENANCE_KEYS = {'value', 'status', 'source', 'note'}


@dataclass(frozen=True)
class AssetSpec:
    """Energy/power model at the grid connection point; P_grid = P_bat - P_aux, P_bat > 0 discharging."""
    energy_nominal_mwh: float
    soc_min: float
    soc_max: float
    initial_soc: float
    power_charge_mw: float
    power_discharge_mw: float
    grid_import_limit_mw: float
    grid_export_limit_mw: float
    eta_conv: float
    eta_cell: float
    aux_power_mw: float = 0.0
    self_discharge_per_h: float = 0.0
    ramp_mw_per_s: float | None = None     # converter power gradient limit; None = within one second
    response_delay_s: int = 0              # measurement + actuation latency for frequency and reserve signals

    def __post_init__(self):
        if self.ramp_mw_per_s is not None and self.ramp_mw_per_s <= 0:
            raise ValueError('ramp_mw_per_s must be positive or None')
        if self.response_delay_s < 0 or int(self.response_delay_s) != self.response_delay_s:
            raise ValueError('response_delay_s must be a non-negative whole number of seconds')
        if not 0 <= self.soc_min < self.soc_max <= 1:
            raise ValueError('Require 0 <= soc_min < soc_max <= 1')
        if not self.soc_min <= self.initial_soc <= self.soc_max:
            raise ValueError('initial_soc outside SOC window')
        for name in ['eta_conv', 'eta_cell']:
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in (0, 1]')
        for name in ['energy_nominal_mwh', 'power_charge_mw', 'power_discharge_mw', 'grid_import_limit_mw', 'grid_export_limit_mw']:
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        if self.aux_power_mw < 0 or self.self_discharge_per_h < 0:
            raise ValueError('aux_power_mw and self_discharge_per_h must be non-negative')

    @property
    def e_min(self) -> float:
        return self.soc_min * self.energy_nominal_mwh

    @property
    def e_max(self) -> float:
        return self.soc_max * self.energy_nominal_mwh

    @property
    def e_initial(self) -> float:
        return self.initial_soc * self.energy_nominal_mwh

    @property
    def eta_charge(self) -> float:
        """AC charge power -> stored energy."""
        return self.eta_conv * self.eta_cell

    @property
    def eta_discharge(self) -> float:
        """Stored energy -> AC discharge power."""
        return self.eta_conv * self.eta_cell


@dataclass(frozen=True)
class ThroughputSpec:
    """Warranty definition of equivalent full cycles (EFC) and their budget window."""
    counting_point: str = 'dc'
    counting_mode: str = 'average'
    reference_energy: str = 'nominal'
    budget: str = 'calendar_day'
    limit_efc_per_day: float | None = 1.0

    def __post_init__(self):
        allowed = dict(counting_point={'dc', 'ac'}, counting_mode={'average', 'discharge', 'charge'},
                       reference_energy={'nominal', 'usable'}, budget={'none', 'calendar_day', 'rolling_24h', 'annual'})
        for name, options in allowed.items():
            if getattr(self, name) not in options:
                raise ValueError(f'{name}={getattr(self, name)!r}; allowed: {sorted(options)}')
        if self.limit_efc_per_day is not None and self.limit_efc_per_day < 0:
            raise ValueError('limit_efc_per_day must be non-negative or null')

    @property
    def limited(self) -> bool:
        return self.budget != 'none' and self.limit_efc_per_day is not None

    def reference_energy_mwh(self, asset: AssetSpec) -> float:
        return asset.energy_nominal_mwh if self.reference_energy == 'nominal' else asset.e_max - asset.e_min

    def efc_coefficients(self, asset: AssetSpec) -> tuple[float, float]:
        """EFC per MWh of AC charge and AC discharge energy; shared by plant counter and optimizer."""
        ch, dis = (asset.eta_conv, 1 / asset.eta_conv) if self.counting_point == 'dc' else (1.0, 1.0)
        weight = {'average': (0.5, 0.5), 'discharge': (0.0, 1.0), 'charge': (1.0, 0.0)}[self.counting_mode]
        e_ref = self.reference_energy_mwh(asset)
        return weight[0] * ch / e_ref, weight[1] * dis / e_ref


def unwrap(tree, prefix: str = '', provenance: dict | None = None):
    """Replace {value, ...} leaves by their value; collect status/source/note per dotted path."""
    provenance = {} if provenance is None else provenance
    if isinstance(tree, dict):
        if 'value' in tree and set(tree) <= PROVENANCE_KEYS:
            provenance[prefix] = {k: tree[k] for k in tree}
            return tree['value'], provenance
        out = {}
        for key, val in tree.items():
            out[key], _ = unwrap(val, f'{prefix}.{key}' if prefix else key, provenance)
        return out, provenance
    return tree, provenance


def set_path(tree: dict, path: str, value) -> None:
    node = tree
    keys = path.split('.')
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def get_path(tree: dict, path: str):
    node = tree
    for key in path.split('.'):
        node = node[key]
    return node


def _is_leaf(node) -> bool:
    return isinstance(node, dict) and 'value' in node and set(node) <= PROVENANCE_KEYS


def _merge(base, override):
    """Deep merge of two config trees; {value, ...} leaves, lists and scalars of the override replace the base."""
    if not isinstance(base, dict) or not isinstance(override, dict) or _is_leaf(override) or _is_leaf(base):
        return copy.deepcopy(override)
    out = copy.deepcopy(base)
    for key, val in override.items():
        out[key] = _merge(base[key], val) if key in base else copy.deepcopy(val)
    return out


def _read_raw(path: Path, seen: tuple = ()) -> dict:
    """Raw YAML tree with `extends: <file>` resolved: the file deep-overrides its base. The base must sit in the same
    folder, so relative data, asset and warranty paths keep their meaning. `sweep` and `variants` replace the base's."""
    if path in seen:
        raise ValueError(f'circular extends: {path}')
    raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    base_name = raw.pop('extends', None)
    if base_name is None:
        return raw
    base_path = (path.parent / base_name).resolve()
    if base_path.parent != path.parent:
        raise ValueError(f'{path.name}: extends {base_name!r} must be in the same folder')
    base = _read_raw(base_path, seen + (path,))
    merged = _merge(base, {k: v for k, v in raw.items() if k not in ('sweep', 'variants')})
    for key in ('sweep', 'variants'):
        if key in raw:
            merged[key] = raw[key]
    merged.setdefault('_sources', {})['extends'] = base_path.as_posix()
    return merged


def load_experiment(path) -> dict:
    """Load an experiment YAML; asset/warranty may be file references relative to the YAML; `extends` names a base
    experiment in the same folder that this file overrides."""
    path = Path(path).resolve()
    raw = _read_raw(path)
    if isinstance(raw.get('data'), dict):          # `<entry>: null` in an extending file removes a data entry of its base
        raw['data'] = {k: v for k, v in raw['data'].items() if v is not None}
    for part in ['asset', 'warranty']:
        if isinstance(raw.get(part), str):
            ref = (path.parent / raw[part]).resolve()
            raw[part] = yaml.safe_load(ref.read_text(encoding='utf-8'))
            raw.setdefault('_sources', {})[part] = ref.as_posix()
    sweep = raw.pop('sweep', {}) or {}
    variants = raw.pop('variants', []) or []
    for variant in variants:
        if not variant.get('name'):
            raise ValueError('Every entry in variants needs a name')
    tree, provenance = unwrap(raw)
    tree['_config_path'] = path.as_posix()
    return {'config': tree, 'provenance': provenance, 'sweep': sweep, 'variants': variants}


def expand_sweep(experiment: dict) -> list[dict]:
    """Named `variants` (each a dict of dotted overrides plus `name`) x Cartesian product of `sweep`.

    Without variants this is the plain sweep. Each run records all its overrides as provenance.
    """
    sweep = experiment['sweep']
    keys = list(sweep)
    named = experiment.get('variants') or [{'name': None}]
    runs = []
    for variant in named:
        fixed = {k: v for k, v in variant.items() if k != 'name'}
        for combo in itertools.product(*(sweep[k] for k in keys)) if keys else [()]:
            cfg = copy.deepcopy(experiment['config'])
            prov = copy.deepcopy(experiment['provenance'])
            swept = dict(zip(keys, combo))
            overrides = {**fixed, **swept}
            for key, value in overrides.items():
                set_path(cfg, key, value)
                prov[key] = {**prov.get(key, {}), 'value': value, 'status': 'sweep'}
            parts = ([variant['name']] if variant['name'] else []) + [f'{k.split(".")[-1]}={_label(v)}' for k, v in swept.items()]
            run_id = '__'.join(parts) or 'base'
            runs.append({'run_id': run_id, 'variant': variant['name'], 'overrides': overrides, 'config': cfg, 'provenance': prov})
    if len({r['run_id'] for r in runs}) != len(runs):
        raise ValueError('Run ids are not unique; give each variant a distinct name')
    return runs


def _label(value) -> str:
    """File-system-safe label of a sweep value (dicts/lists joined, e.g. a period -> 2025-01-08_2025-01-29)."""
    if isinstance(value, dict):
        return '_'.join(_label(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return '_'.join(_label(v) for v in value)
    text = value.isoformat() if hasattr(value, 'isoformat') else str(value)
    return re.sub(r'[^A-Za-z0-9._+-]', '-', text)


def build_asset(cfg: dict) -> AssetSpec:
    names = {f.name for f in fields(AssetSpec)}
    unknown = set(cfg['asset']) - names
    if unknown:
        raise ValueError(f'Unknown asset parameters: {sorted(unknown)}')
    return AssetSpec(**cfg['asset'])


def build_throughput(cfg: dict) -> ThroughputSpec:
    names = {f.name for f in fields(ThroughputSpec)}
    unknown = set(cfg['warranty']) - names
    if unknown:
        raise ValueError(f'Unknown warranty parameters: {sorted(unknown)}')
    return ThroughputSpec(**cfg['warranty'])


def spec_dict(spec) -> dict:
    return asdict(spec)

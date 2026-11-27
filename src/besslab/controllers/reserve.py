"""Technical second-level controller (spec §10.5), exchangeable.

The simulator calls `controller.step(plant, quarter_hour)` once per quarter hour and records the
returned telemetry row. A controller turns the committed schedule, the reserve commitments and the
real-time signals into converter power, lets the plant deliver what it can, and accounts for the
result. Any object with `name` and `step` can replace `StandardController`.

StandardController, per second s of a quarter hour:
  requested reserve  R_req(s) = FCR characteristic of the measured frequency
                                + aFRR setpoint per direction, from one of two activation models:
                                  CBMP rule: a ramp towards the awarded capacity while the cross-border marginal
                                  price beats our energy bid, full after the full activation time (0 = instant);
                                  setpoint rule: min(capacity, German setpoint level - MW of better bids in the
                                  German merit order), no extra ramp by default (the setpoint has its own dynamics)
  command            R_cmd(s) = the same from signals delayed by the asset's response delay
  dispatch           operating point OP(s) and converter power P(s) = OP(s) + R_cmd(s) within the plant's
                     power, grid, SOC and ramp limits.
                     'pro_rata': OP = schedule + auxiliary supply; P is clipped, so reserve is short.
                     'reserve_first': OP moves away from the schedule as far as needed (within limits) to
                     keep delivering reserve; the schedule is missed instead (balancing-group deviation).
  accounting         delivered reserve = P - OP; shortfall = requested reserve not delivered in its
                     direction, split pro rata between FCR and aFRR; aFRR paid on delivered energy at the
                     CBMP (last price held during a ramp-down); imbalance = grid energy - schedule -
                     requested reserve energy (the TSO corrects the balancing group by the request).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from besslab.adapters.afrr import AfrrSetpoint, CbmpSeries
from besslab.adapters.frequency import FrequencySeries, fcr_response
from besslab.core.config import AssetSpec
from besslab.core.time import BERLIN, DT_QH_H
from besslab.markets.rules import capacity_rules
from besslab.plant.model import SimplePlant

N_S = 900                   # seconds per quarter hour
DT_S = 1 / 3600
PRIORITIES = ('reserve_first', 'pro_rata')
AFRR_ZERO = dict(afrr_pos_reserved_mw=0.0, afrr_neg_reserved_mw=0.0, afrr_bid_pos_eur_per_mwh=np.nan,
                 afrr_bid_neg_eur_per_mwh=np.nan, afrr_request_pos_mwh=0.0, afrr_request_neg_mwh=0.0,
                 afrr_pos_mwh=0.0, afrr_neg_mwh=0.0, afrr_shortfall_mwh=0.0, afrr_energy_eur=0.0)


@dataclass(frozen=True)
class ControllerSettings:
    priority: str = 'reserve_first'                 # which obligation gives way when limits bind
    afrr_full_activation_s: float | None = None     # None = market rule (aFRR 2025: 300 s); 0 = instantaneous

    def __post_init__(self):
        if self.priority not in PRIORITIES:
            raise ValueError(f'controller priority {self.priority!r}; allowed: {PRIORITIES}')
        if self.afrr_full_activation_s is not None and self.afrr_full_activation_s < 0:
            raise ValueError('afrr_full_activation_s must be non-negative')


@dataclass(frozen=True)
class QuarterHour:
    """What the simulator hands the controller for one quarter hour."""
    start: pd.Timestamp
    scheduled_mw: float                         # committed net grid power (+ = export)
    fcr_mw: float = 0.0                         # committed symmetric FCR
    afrr_pos_mw: float = 0.0                    # committed positive aFRR
    afrr_neg_mw: float = 0.0                    # committed negative aFRR
    afrr_bids: tuple[float, float] | None = None   # energy bid prices (positive, negative), EUR/MWh


class Controller(Protocol):
    name: str

    def step(self, plant: SimplePlant, q: QuarterHour) -> dict: ...


def ramp_track(target: np.ndarray, rate: float, y0: float = 0.0) -> np.ndarray:
    """Follow a piecewise-constant target with at most `rate` change per step, starting from y0.
    Vectorised per constant segment of the target (few segments per quarter hour)."""
    target = np.asarray(target, dtype=float)
    if not np.isfinite(rate):
        return target.copy()
    out = np.empty_like(target)
    edges = np.flatnonzero(np.diff(target)) + 1
    starts = np.concatenate(([0], edges))
    ends = np.concatenate((edges, [len(target)]))
    y = y0
    for s, e in zip(starts, ends):
        goal = target[s]
        steps = np.arange(1, e - s + 1)
        seg = y + np.sign(goal - y) * np.minimum(rate * steps, abs(goal - y))
        out[s:e] = seg
        y = float(seg[-1])
    return out


def _hold(prices: np.ndarray, last: float) -> np.ndarray:
    """Forward-fill missing prices with the last known one (for energy delivered during a ramp-down)."""
    p = pd.Series(prices, dtype=float)
    if np.isnan(p.iloc[0]):
        p.iloc[0] = last
    return p.ffill().to_numpy()


class StandardController:
    name = 'standard'

    def __init__(self, asset: AssetSpec, settings: ControllerSettings = ControllerSettings(),
                 frequency: FrequencySeries | None = None, deadband_mhz: float = 0.0, cbmp: CbmpSeries | None = None,
                 setpoint: AfrrSetpoint | None = None):
        """setpoint: activation from the German aFRR setpoint and merit order instead of the CBMP rule (the CBMP
        still prices the energy)."""
        self.asset, self.settings = asset, settings
        self.frequency, self.deadband_mhz, self.cbmp, self.setpoint = frequency, deadband_mhz, cbmp, setpoint
        self._reset()

    def full_activation_s(self, day) -> float:
        """Ramp of the requested aFRR setpoint: configured value; default = market rule for the CBMP activation, 0 for
        the setpoint activation (the measured German setpoint already carries the system's dynamics)."""
        fat = self.settings.afrr_full_activation_s
        if fat is not None:
            return float(fat)
        return 0.0 if self.setpoint is not None else capacity_rules('afrr', day).full_activation_time_s

    def _reset(self) -> None:
        self._y = dict(req_up=0.0, req_dn=0.0, cmd_up=0.0, cmd_dn=0.0)
        self._price = dict(up=np.nan, dn=np.nan)

    # ------------------------------------------------------------------ signals
    def _fcr(self, q: QuarterHour, delay_s: int) -> np.ndarray:
        rules = capacity_rules('fcr', q.start.tz_convert(BERLIN).date())
        freq = self.frequency.window(q.start - pd.Timedelta(seconds=delay_s), N_S)
        return q.fcr_mw * fcr_response(freq, rules.full_activation_mhz, self.deadband_mhz), freq

    def _afrr(self, q: QuarterHour, delay_s: int, kind: str, rate_up: float, rate_dn: float):
        level_start = q.start - pd.Timedelta(seconds=delay_s)
        up, dn = (np.asarray(x, dtype=float) for x in self.cbmp.window(level_start, N_S))
        if self.setpoint is not None:
            t_up, t_dn = self.setpoint.activation(q.start, level_start, N_S, q.afrr_bids[0], q.afrr_bids[1],
                                                  q.afrr_pos_mw, q.afrr_neg_mw)
        else:
            with np.errstate(invalid='ignore'):
                t_up = q.afrr_pos_mw * (~np.isnan(up) & (up >= q.afrr_bids[0]))
                t_dn = q.afrr_neg_mw * (~np.isnan(dn) & (dn <= q.afrr_bids[1]))
        y_up = ramp_track(t_up, rate_up, self._y[f'{kind}_up'])
        y_dn = ramp_track(t_dn, rate_dn, self._y[f'{kind}_dn'])
        self._y[f'{kind}_up'], self._y[f'{kind}_dn'] = float(y_up[-1]), float(y_dn[-1])
        return y_up, y_dn, up, dn

    # ------------------------------------------------------------------ dispatch
    def _binds(self, plant: SimplePlant, request: np.ndarray) -> bool:
        a = self.asset
        low = max(-a.power_charge_mw, a.aux_power_mw - a.grid_import_limit_mw)
        high = min(a.power_discharge_mw, a.grid_export_limit_mw + a.aux_power_mw)
        if request.min() < low - 1e-9 or request.max() > high + 1e-9:
            return True
        delta = np.where(request < 0, -request * DT_S * a.eta_charge, -request * DT_S / a.eta_discharge)
        path = plant.energy_mwh + np.cumsum(delta)
        return bool(path.min() < a.e_min - 1e-9 or path.max() > a.e_max + 1e-9)

    def _dispatch(self, plant: SimplePlant, base: float, reserve: np.ndarray):
        """Converter power P and operating point OP per second; books the profile in the plant."""
        a, ramp = self.asset, self.asset.ramp_mw_per_s
        request = base + reserve
        if ramp is None and (self.settings.priority == 'pro_rata' or not self._binds(plant, request)):
            prof = plant.step_profile(request, DT_S)
            return prof, np.full(N_S, base)
        e, p_prev = plant.energy_mwh, plant.last_p_mw
        p_out, op_out, path = np.empty(N_S), np.empty(N_S), np.empty(N_S)
        power_limited = soc_limited = 0
        reserve_first = self.settings.priority == 'reserve_first'
        for s in range(N_S):
            lo_phys, hi_phys = plant.power_bounds(e, DT_S)
            lo, hi = lo_phys, hi_phys
            if ramp is not None:
                lo, hi = max(lo, p_prev - ramp), min(hi, p_prev + ramp)
                if lo > hi:                               # ramp and SOC disagree: the physical limit wins
                    lo = hi = min(max(p_prev, lo_phys), hi_phys)
            r = float(reserve[s])
            if reserve_first:
                op_lo, op_hi = max(lo, lo - r), min(hi, hi - r)
                if op_lo <= op_hi:
                    op = min(max(base, op_lo), op_hi)
                    p = op + r
                else:                                     # reserve exceeds the whole feasible range
                    p, op = (hi, lo) if r > 0 else (lo, hi)
            else:
                op = base
                p = min(max(base + r, lo), hi)
            if abs(p - (base + r)) > 1e-9 or abs(op - base) > 1e-9:
                soc_bound = hi_phys < min(a.power_discharge_mw, a.grid_export_limit_mw + a.aux_power_mw) - 1e-9 or \
                    lo_phys > max(-a.power_charge_mw, a.aux_power_mw - a.grid_import_limit_mw) + 1e-9
                if soc_bound:
                    soc_limited += 1
                else:
                    power_limited += 1
            e = plant.energy_after(e, p, DT_S)
            p_out[s], op_out[s], path[s], p_prev = p, op, e, p
        return plant.commit_profile(p_out, path, DT_S, power_limited, soc_limited), op_out

    # ------------------------------------------------------------------ one quarter hour
    def step(self, plant: SimplePlant, q: QuarterHour) -> dict:
        a = self.asset
        base = q.scheduled_mw + a.aux_power_mw
        afrr_on = self.cbmp is not None
        if q.fcr_mw <= 0 and q.afrr_pos_mw <= 0 and q.afrr_neg_mw <= 0:
            self._reset()
            st = plant.step(base, DT_QH_H)
            return dict(p_bat_request_mw=st.p_bat_request_mw, p_bat_mw=st.p_bat_mw, p_grid_mw=st.p_grid_mw,
                        energy_start_mwh=st.energy_start_mwh, energy_end_mwh=st.energy_end_mwh,
                        energy_min_mwh=min(st.energy_start_mwh, st.energy_end_mwh),
                        energy_max_mwh=max(st.energy_start_mwh, st.energy_end_mwh),
                        charge_ac_mwh=st.charge_ac_mwh, discharge_ac_mwh=st.discharge_ac_mwh,
                        self_discharge_mwh=st.self_discharge_mwh,
                        imbalance_mwh=(st.p_grid_mw - q.scheduled_mw) * DT_QH_H, limited_by=st.limited_by,
                        fcr_reserved_mw=0.0, fcr_request_net_mwh=0.0, fcr_request_abs_mwh=0.0, fcr_shortfall_mwh=0.0,
                        fcr_missing_seconds=0, op_shift_mwh=0.0, **(AFRR_ZERO if afrr_on else {}))
        delay = int(a.response_delay_s)
        zeros = np.zeros(N_S)
        p_fcr_req, p_fcr_cmd, freq_missing = zeros, zeros, 0
        if q.fcr_mw > 0:
            p_fcr_req, freq = self._fcr(q, 0)
            freq_missing = int(np.isnan(freq).sum())
            p_fcr_cmd = p_fcr_req if delay == 0 else self._fcr(q, delay)[0]
        y_up_req = y_dn_req = y_up_cmd = y_dn_cmd = zeros
        price_up = price_dn = zeros
        if q.afrr_pos_mw > 0 or q.afrr_neg_mw > 0:
            fat = self.full_activation_s(q.start.tz_convert(BERLIN).date())
            # full capacity after `fat` seconds; a direction without commitment drops to zero at once
            rate_up = q.afrr_pos_mw / fat if fat > 0 and q.afrr_pos_mw > 0 else np.inf
            rate_dn = q.afrr_neg_mw / fat if fat > 0 and q.afrr_neg_mw > 0 else np.inf
            y_up_req, y_dn_req, up, dn = self._afrr(q, 0, 'req', rate_up, rate_dn)
            if delay:
                y_up_cmd, y_dn_cmd, _, _ = self._afrr(q, delay, 'cmd', rate_up, rate_dn)
            else:
                y_up_cmd, y_dn_cmd = y_up_req, y_dn_req
            price_up, price_dn = _hold(up, self._price['up']), _hold(dn, self._price['dn'])
            self._price['up'], self._price['dn'] = float(price_up[-1]), float(price_dn[-1])
        p_afrr_req, p_afrr_cmd = y_up_req - y_dn_req, y_up_cmd - y_dn_cmd
        r_req, r_cmd = p_fcr_req + p_afrr_req, p_fcr_cmd + p_afrr_cmd
        prof, op = self._dispatch(plant, base, r_cmd)

        delivered = prof.p_bat_mw - op
        short = np.minimum(np.abs(r_req), np.maximum(0.0, -np.sign(r_req) * (delivered - r_req)))
        total = np.abs(p_fcr_req) + np.abs(p_afrr_req)
        with np.errstate(invalid='ignore', divide='ignore'):
            afrr_short = np.where(total > 0, short * np.abs(p_afrr_req) / total, 0.0)
        fcr_short = short - afrr_short
        up_del = np.maximum(y_up_req - np.where(p_afrr_req > 0, afrr_short, 0.0), 0.0)
        dn_del = np.maximum(y_dn_req - np.where(p_afrr_req < 0, afrr_short, 0.0), 0.0)
        delivered_grid_mwh = float(np.sum(prof.p_bat_mw)) * DT_S - a.aux_power_mw * DT_QH_H
        row = dict(p_bat_request_mw=float(np.mean(base + r_cmd)), p_bat_mw=float(np.mean(prof.p_bat_mw)),
                   p_grid_mw=float(np.mean(prof.p_bat_mw)) - a.aux_power_mw, energy_start_mwh=prof.energy_start_mwh,
                   energy_end_mwh=prof.energy_end_mwh, energy_min_mwh=prof.energy_min_mwh, energy_max_mwh=prof.energy_max_mwh,
                   charge_ac_mwh=prof.charge_ac_mwh, discharge_ac_mwh=prof.discharge_ac_mwh,
                   self_discharge_mwh=prof.self_discharge_mwh,
                   imbalance_mwh=delivered_grid_mwh - q.scheduled_mw * DT_QH_H - float(np.sum(r_req)) * DT_S,
                   fcr_reserved_mw=q.fcr_mw, fcr_request_net_mwh=float(np.sum(p_fcr_req)) * DT_S,
                   fcr_request_abs_mwh=float(np.sum(np.abs(p_fcr_req))) * DT_S,
                   fcr_shortfall_mwh=float(np.sum(fcr_short)) * DT_S, fcr_missing_seconds=freq_missing,
                   op_shift_mwh=float(np.sum(op - base)) * DT_S,
                   limited_by=','.join(f'{r}:{n}s' for r, n in (('power', prof.power_limited_steps), ('soc', prof.soc_limited_steps)) if n) or None)
        if afrr_on:
            b = q.afrr_bids or (np.nan, np.nan)
            row |= dict(afrr_pos_reserved_mw=q.afrr_pos_mw, afrr_neg_reserved_mw=q.afrr_neg_mw,
                        afrr_bid_pos_eur_per_mwh=b[0], afrr_bid_neg_eur_per_mwh=b[1],
                        afrr_request_pos_mwh=float(np.sum(y_up_req)) * DT_S, afrr_request_neg_mwh=float(np.sum(y_dn_req)) * DT_S,
                        afrr_pos_mwh=float(np.sum(up_del)) * DT_S, afrr_neg_mwh=float(np.sum(dn_del)) * DT_S,
                        afrr_shortfall_mwh=float(np.sum(afrr_short)) * DT_S,
                        afrr_energy_eur=float(np.sum(up_del * np.nan_to_num(price_up) - dn_del * np.nan_to_num(price_dn))) * DT_S)
        return row

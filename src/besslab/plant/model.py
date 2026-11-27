"""Simple energy/power plant model (spec §9.1), independent of the optimizer.

P_bat is the converter AC power (+ = discharge); P_grid = P_bat - P_aux. Requests that violate
power, grid or SOC limits are curtailed; the reason is recorded, never hidden.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from besslab.core.config import AssetSpec

TOL = 1e-9


@dataclass(frozen=True)
class PlantStep:
    p_bat_request_mw: float
    p_bat_mw: float
    p_grid_mw: float
    p_aux_mw: float
    energy_start_mwh: float
    energy_end_mwh: float
    charge_ac_mwh: float
    discharge_ac_mwh: float
    self_discharge_mwh: float
    limited_by: str | None


class SimplePlant:
    def __init__(self, asset: AssetSpec, energy_mwh: float | None = None):
        self.asset = asset
        self.energy_mwh = asset.e_initial if energy_mwh is None else energy_mwh
        self.last_p_mw = 0.0             # converter power of the last sub-step (for ramp limits)

    # primitives for controllers that dispatch sub-step by sub-step
    def power_bounds(self, e_mwh: float, dt_h: float) -> tuple[float, float]:
        """Feasible converter power range [low, high] for one sub-step from energy e: power, grid and SOC limits."""
        a = self.asset
        low = max(-a.power_charge_mw, a.aux_power_mw - a.grid_import_limit_mw, -max(a.e_max - e_mwh, 0.0) / (a.eta_charge * dt_h))
        high = min(a.power_discharge_mw, a.grid_export_limit_mw + a.aux_power_mw, max(e_mwh - a.e_min, 0.0) * a.eta_discharge / dt_h)
        return min(low, 0.0), max(high, 0.0)

    def energy_after(self, e_mwh: float, p_mw: float, dt_h: float) -> float:
        a = self.asset
        e = e_mwh + (-p_mw * dt_h * a.eta_charge if p_mw < 0 else -p_mw * dt_h / a.eta_discharge)
        return e * (1 - a.self_discharge_per_h * dt_h)

    def commit_profile(self, p_mw: np.ndarray, path_mwh: np.ndarray, dt_h: float, power_limited: int, soc_limited: int) -> 'ProfileStep':
        """Book a sub-step profile computed by a controller with power_bounds/energy_after."""
        a = self.asset
        e0 = self.energy_mwh
        charge = float(np.sum(np.clip(-p_mw, 0, None)) * dt_h)
        discharge = float(np.sum(np.clip(p_mw, 0, None)) * dt_h)
        e_end = float(path_mwh[-1])
        loss = e0 + a.eta_charge * charge - discharge / a.eta_discharge - e_end
        self.energy_mwh = e_end
        self.last_p_mw = float(p_mw[-1])
        return ProfileStep(p_mw, e0, e_end, float(min(path_mwh.min(), e0)), float(max(path_mwh.max(), e0)), charge, discharge,
                           max(loss, 0.0), power_limited, soc_limited)

    def step(self, p_bat_request_mw: float, dt_h: float) -> PlantStep:
        a = self.asset
        e0 = self.energy_mwh
        p = p_bat_request_mw
        reasons = []
        # (lower bound, upper bound, reason if lower hit, reason if upper hit) for P_bat
        bounds = [(-a.power_charge_mw, a.power_discharge_mw, 'charge_power', 'discharge_power'),
                  (a.aux_power_mw - a.grid_import_limit_mw, a.grid_export_limit_mw + a.aux_power_mw, 'grid_import', 'grid_export'),
                  (-max(a.e_max - e0, 0.0) / (a.eta_charge * dt_h), max(e0 - a.e_min, 0.0) * a.eta_discharge / dt_h, 'soc_max', 'soc_min')]
        for low, high, low_reason, high_reason in bounds:
            if p > high + TOL:
                p = high
                reasons.append(high_reason)
            elif p < low - TOL:
                p = low
                reasons.append(low_reason)
        charge = max(-p, 0.0) * dt_h
        discharge = max(p, 0.0) * dt_h
        e1 = e0 + a.eta_charge * charge - discharge / a.eta_discharge
        loss = e1 * a.self_discharge_per_h * dt_h
        self.energy_mwh = e1 - loss
        self.last_p_mw = p
        return PlantStep(p_bat_request_mw, p, p - a.aux_power_mw, a.aux_power_mw, e0, self.energy_mwh,
                         charge, discharge, loss, ','.join(reasons) or None)

    def step_profile(self, p_bat_request_mw: np.ndarray, dt_h: float) -> ProfileStep:
        """Follow a sub-step request profile (e.g. seconds of FCR response) with the same limits as
        step(). Power/grid limits are vectorised; SOC limits are resolved step by step only if the
        unclipped energy path would leave the SOC window. Self-discharge is applied per sub-step."""
        a = self.asset
        req = np.asarray(p_bat_request_mw, dtype=float)
        low = max(-a.power_charge_mw, a.aux_power_mw - a.grid_import_limit_mw)
        high = min(a.power_discharge_mw, a.grid_export_limit_mw + a.aux_power_mw)
        p = np.clip(req, low, high)
        power_limited = int(np.sum(np.abs(p - req) > TOL))
        keep = 1 - a.self_discharge_per_h * dt_h
        e0 = self.energy_mwh
        delta = np.where(p < 0, -p * dt_h * a.eta_charge, -p * dt_h / a.eta_discharge)
        if keep == 1.0:
            path = e0 + np.cumsum(delta)
        else:
            path = None
        soc_limited = 0
        if path is None or path.min() < a.e_min - TOL or path.max() > a.e_max + TOL:
            e, path_list = e0, []
            for k in range(len(p)):
                pk = p[k]
                if pk > 0:
                    pk = min(pk, max(e - a.e_min, 0.0) * a.eta_discharge / dt_h)
                elif pk < 0:
                    pk = max(pk, -max(a.e_max - e, 0.0) / (a.eta_charge * dt_h))
                if abs(pk - p[k]) > TOL:
                    soc_limited += 1
                p[k] = pk
                e = (e + (-pk * dt_h * a.eta_charge if pk < 0 else -pk * dt_h / a.eta_discharge)) * keep
                path_list.append(e)
            path = np.array(path_list)
        e_end = float(path[-1])
        charge = float(np.sum(np.clip(-p, 0, None)) * dt_h)
        discharge = float(np.sum(np.clip(p, 0, None)) * dt_h)
        loss = e0 + a.eta_charge * charge - discharge / a.eta_discharge - e_end
        self.energy_mwh = e_end
        self.last_p_mw = float(p[-1])
        return ProfileStep(p, e0, e_end, float(min(path.min(), e0)), float(max(path.max(), e0)), charge, discharge,
                           max(loss, 0.0), power_limited, soc_limited)


@dataclass(frozen=True)
class ProfileStep:
    p_bat_mw: np.ndarray            # delivered converter power per sub-step
    energy_start_mwh: float
    energy_end_mwh: float
    energy_min_mwh: float
    energy_max_mwh: float
    charge_ac_mwh: float
    discharge_ac_mwh: float
    self_discharge_mwh: float
    power_limited_steps: int
    soc_limited_steps: int

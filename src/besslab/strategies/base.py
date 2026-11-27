"""Strategy interface. A strategy sees only the DecisionContext (spec §8.3)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

import pandas as pd

from besslab.core.config import AssetSpec, ThroughputSpec
from besslab.core.time import DT_QH_H, local_day_bounds
from besslab.data.store import AsOfView
from besslab.markets.auction import AuctionProducts, Bid
from besslab.markets.capacity import CapacityProducts
from besslab.plant.throughput import ThroughputCounter, window_limit, year_days


@dataclass(frozen=True)
class DecisionContext:
    now: pd.Timestamp
    view: AsOfView
    asset: AssetSpec
    throughput: ThroughputSpec
    energy_mwh: float                   # telemetry at `now`
    counter: ThroughputCounter          # past physical throughput only
    fixed_position_mw: pd.Series        # committed net grid power per QH from now to horizon end
    auction: AuctionProducts | CapacityProducts   # auction that is open for this decision
    fixed_reserve_mw: pd.Series | None = None      # committed symmetric FCR capacity per QH
    upcoming: dict[str, AuctionProducts | CapacityProducts] = field(default_factory=dict)   # auctions of the same day, gate later than now
    fixed_afrr_mw: tuple[pd.Series, pd.Series] | None = None   # committed aFRR capacity per QH (positive, negative)

    def reserve(self, index: pd.DatetimeIndex) -> pd.Series:
        if self.fixed_reserve_mw is None:
            return pd.Series(0.0, index=index)
        return self.fixed_reserve_mw.reindex(index, fill_value=0.0)

    def afrr(self, index: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
        if self.fixed_afrr_mw is None:
            return pd.Series(0.0, index=index), pd.Series(0.0, index=index)
        return tuple(s.reindex(index, fill_value=0.0) for s in self.fixed_afrr_mw)


@dataclass(frozen=True)
class EnergyGateState:
    """What the operator knows about its own plant at the aFRR energy gate of a quarter hour (T-25 min):
    the stored energy measured at the start of the quarter hour that contains the gate, and the aFRR capacity
    committed for the quarter hour being bid."""
    energy_mwh: float | None
    measured_at: pd.Timestamp
    reserve_pos_mw: float
    reserve_neg_mw: float


@dataclass
class Decision:
    bids: list[Bid] = field(default_factory=list)
    plan: pd.DataFrame | None = None
    info: dict = field(default_factory=dict)


class TradingStrategy(Protocol):
    name: str
    uses_future_information: bool

    def decide(self, ctx: DecisionContext) -> Decision: ...


def annual_day_allowance(ctx: DecisionContext, day: date) -> float:
    """pro_rata_carryover: remaining yearly EFC (before `day`) spread evenly over the remaining days
    incl. `day`, minus what `day` has already used when deciding during the delivery day (IDA3)."""
    limit = window_limit(ctx.throughput, day)
    remaining_days = year_days(day.year) - day.timetuple().tm_yday + 1
    in_year = ctx.now >= local_day_bounds(date(day.year, 1, 1))[0]
    used_today = ctx.counter.used_calendar_day(day) if in_year else 0.0
    used_before = (ctx.counter.used_year(day.year) - used_today) if in_year else 0.0
    return max(max(limit - used_before, 0.0) / remaining_days - used_today, 0.0)


def project_energy(ctx: DecisionContext, grid_mw: pd.Series) -> float:
    """Stored energy after following grid_mw per QH from ctx.energy_mwh (same clipping as the plant)."""
    a = ctx.asset
    e = ctx.energy_mwh
    for value in grid_mw.to_numpy():
        p = min(max(value + a.aux_power_mw, -a.power_charge_mw), a.power_discharge_mw)
        if p >= 0:
            p = min(p, max(e - a.e_min, 0.0) * a.eta_discharge / DT_QH_H)
            e -= p * DT_QH_H / a.eta_discharge
        else:
            p = max(p, -max(a.e_max - e, 0.0) / (a.eta_charge * DT_QH_H))
            e -= p * DT_QH_H * a.eta_charge
        e -= e * a.self_discharge_per_h * DT_QH_H
    return e

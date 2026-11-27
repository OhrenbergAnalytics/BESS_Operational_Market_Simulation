"""Allocation of an annual throughput budget over the days (operator strategy, spec §9.4).

The day-ahead optimizer only sees one delivery day. An annual warranty budget therefore needs a
rule that decides how much throughput today may use.

pro_rata_carryover
    Hard daily allowance = remaining yearly EFC / remaining days. Simple, but it releases almost
    exactly the average every day, so an annual budget behaves nearly like a daily one.

shadow_price
    No hard daily allowance (only the remaining yearly budget as a safety cap). Each EFC costs a
    shadow price lambda in the objective, so the optimizer only cycles where a cycle earns more
    than lambda. lambda is the dual of the annual constraint and is steered causally from the
    budget path (online dual update):

        lambda = max(0, lambda_0 + gain * (used_to_date - target_to_date))

    target_to_date = limit_per_day * elapsed days of the local budget year. Overspending raises
    lambda, underspending lowers it. Only past physical throughput enters; no future prices.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from besslab.core.time import local_day_bounds
from besslab.plant.throughput import window_limit, year_days
from besslab.strategies.base import DecisionContext, annual_day_allowance


@dataclass(frozen=True)
class AllocationSettings:
    type: str = 'pro_rata_carryover'        # or 'shadow_price'
    initial_eur_per_efc: float = 0.0         # lambda_0
    gain_eur_per_efc2: float = 20.0          # EUR/EFC change per EFC of cumulative deviation

    def __post_init__(self):
        if self.type not in ('pro_rata_carryover', 'shadow_price'):
            raise ValueError(f'annual_allocation.type={self.type!r}; allowed: pro_rata_carryover, shadow_price')
        if self.initial_eur_per_efc < 0 or self.gain_eur_per_efc2 < 0:
            raise ValueError('initial_eur_per_efc and gain_eur_per_efc2 must be non-negative')


@dataclass(frozen=True)
class AnnualPlan:
    cap_efc: float               # hard limit for the delivery day (soft-penalized in the MILP)
    shadow_price_eur_per_efc: float
    used_to_date_efc: float
    target_to_date_efc: float


def annual_plan(ctx: DecisionContext, day: date, settings: AllocationSettings) -> AnnualPlan:
    limit = window_limit(ctx.throughput, day)
    year_start = local_day_bounds(date(day.year, 1, 1))[0]
    in_year = ctx.now >= year_start
    used = ctx.counter.used_year(day.year) if in_year else 0.0
    elapsed_days = (ctx.now - year_start) / pd.Timedelta(days=1) if in_year else 0.0
    target = limit * elapsed_days / year_days(day.year)
    if settings.type == 'pro_rata_carryover':
        return AnnualPlan(annual_day_allowance(ctx, day), 0.0, used, target)
    shadow = max(0.0, settings.initial_eur_per_efc + settings.gain_eur_per_efc2 * (used - target))
    return AnnualPlan(max(limit - used, 0.0), shadow, used, target)

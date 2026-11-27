"""Transparent causal baseline (spec §10.2 ThresholdStrategy).

Forecast product prices of the delivery day; buy in products at or below the low quantile, sell
at or above the high quantile, walking forward in time with energy, power, grid and EFC limits.
The auxiliary load is supplied from storage whenever no energy is bought. Rolling 24 h budgets are
approximated per delivery day; the plant and KPIs still count the exact physical throughput.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from besslab.core.time import QUARTER_HOUR, local_day_bounds
from besslab.data.store import DataUnavailable
from besslab.markets.auction import Bid
from besslab.plant.throughput import window_limit
from besslab.strategies.base import Decision, DecisionContext, annual_day_allowance, project_energy


@dataclass(frozen=True)
class ThresholdSettings:
    quantile_low: float = 0.25
    quantile_high: float = 0.75
    min_spread_eur_per_mwh: float = 0.0


def floor_to(value: float, increment: float) -> float:
    return max(math.floor(value / increment + 1e-9), 0) * increment


class DayAheadThresholdStrategy:
    name = 'threshold'

    def __init__(self, forecast, settings: ThresholdSettings = ThresholdSettings()):
        self.forecast = forecast
        self.settings = settings
        self.uses_future_information = forecast.uses_future_information

    def decide(self, ctx: DecisionContext) -> Decision:
        a, s, prod = ctx.asset, self.settings, ctx.auction
        if prod.market != 'day_ahead':
            return Decision(info={'status': 'heuristic', 'n_bids': 0, 'message': 'threshold baseline trades day-ahead only'})
        day_start, day_end = local_day_bounds(prod.day)
        day_qh = pd.date_range(day_start, day_end, freq=QUARTER_HOUR, inclusive='left')
        try:
            price_qh = self.forecast.predict(ctx.view, day_qh)
        except DataUnavailable as exc:
            return Decision(info={'status': 'no_forecast', 'message': str(exc)})
        product_of = prod.starts.get_indexer(day_qh, method='ffill')
        price_p = price_qh.groupby(product_of).mean().to_numpy()
        low, high = np.quantile(price_p, s.quantile_low), np.quantile(price_p, s.quantile_high)
        trade_spread = high * a.eta_charge * a.eta_discharge - low > s.min_spread_eur_per_mwh

        pre_day = pd.date_range(ctx.now, day_start, freq=QUARTER_HOUR, inclusive='left')
        e = project_energy(ctx, ctx.fixed_position_mw.reindex(pre_day, fill_value=0.0))
        allowance = self._allowance(ctx)
        a_ch, a_dis = ctx.throughput.efc_coefficients(a)
        dur, inc, aux = prod.minutes / 60, prod.volume_increment_mw, a.aux_power_mw
        used = 0.0
        bids = []
        for start, price in zip(prod.starts, price_p):
            quantity = 0.0
            if price <= low:
                room = (a.e_max - e) / (a.eta_charge * dur)
                budget = (allowance - used) / (a_ch * dur) if a_ch else math.inf
                quantity = -floor_to(min(a.power_charge_mw + aux, a.grid_import_limit_mw, room + aux, budget + aux), inc)
            elif price >= high and trade_spread:
                # keep enough energy to supply the auxiliary load until the end of the day
                rest_h = (day_end - start) / pd.Timedelta(hours=1) - dur
                reserve = aux * rest_h / a.eta_discharge
                available = (e - a.e_min - reserve) * a.eta_discharge / dur
                budget = (allowance - used) / (a_dis * dur) if a_dis else math.inf
                quantity = floor_to(min(a.power_discharge_mw - aux, a.grid_export_limit_mw, available - aux, budget - aux), inc)
            p_bat = quantity + aux
            if p_bat >= 0:
                p_bat = min(p_bat, max(e - a.e_min, 0.0) * a.eta_discharge / dur)
                e -= p_bat * dur / a.eta_discharge
                used += a_dis * p_bat * dur
            else:
                e += -p_bat * dur * a.eta_charge
                used += a_ch * -p_bat * dur
            if quantity:
                bids.append(Bid(prod.market, start, start + pd.Timedelta(minutes=prod.minutes), round(quantity, 6), None, ctx.now))
        return Decision(bids=bids, info={'status': 'heuristic', 'n_bids': len(bids), 'price_low': float(low),
                                         'price_high': float(high), 'planned_efc': used, 'allowance_efc': allowance})

    @staticmethod
    def _allowance(ctx: DecisionContext) -> float:
        spec, day = ctx.throughput, ctx.auction.day
        if not spec.limited:
            return math.inf
        if spec.budget == 'annual':
            return annual_day_allowance(ctx, day)
        return max(window_limit(spec, day) - ctx.counter.used_calendar_day(day), 0.0)

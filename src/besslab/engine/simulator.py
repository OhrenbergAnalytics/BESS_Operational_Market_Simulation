"""Deterministic event replay in quarter-hour steps (spec §8.4).

Order at each step start t:
  1. market publications / clearings due at t (fills enter the commitment book),
  2. strategy decisions due at t, in market order (AsOfView bound to t, so step-1 publications are
     visible and each decision sees the commitments of all earlier auctions),
  3. physics for [t, t + 15 min): the exchangeable controller (controllers/reserve.py) turns schedule and
     reserve signals into converter power second by second -> plant -> throughput counter.
The decision for an auction happens `decision_lead` before its gate (day-ahead and IDA1/IDA2 on
D-1, IDA3 on the delivery day itself).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date

import pandas as pd

from besslab.adapters.afrr import AfrrSetpoint, CbmpSeries
from besslab.adapters.frequency import FrequencySeries
from besslab.controllers.reserve import AFRR_ZERO, Controller, ControllerSettings, QuarterHour, StandardController
from besslab.core.config import AssetSpec, ThroughputSpec
from besslab.core.time import BERLIN, QUARTER_HOUR, delivery_days, local_day_bounds
from besslab.data.store import SeriesStore
from besslab.markets.auction import AuctionMarket
from besslab.markets.capacity import CapacityAuctionMarket
from besslab.markets.rules import AFRR_ENERGY_GATE_LEAD, MARKET_ORDER
from besslab.plant.model import SimplePlant
from besslab.plant.throughput import ThroughputCounter
from besslab.settlement.book import CommitmentBook
from besslab.strategies.base import DecisionContext, EnergyGateState

REJECTED_COLUMNS = ['market', 'day', 'decided_at', 'delivery_start', 'quantity_mw', 'reason']


@dataclass
class RunResult:
    telemetry: pd.DataFrame
    fills: pd.DataFrame
    decisions: pd.DataFrame
    rejected: pd.DataFrame
    counter: ThroughputCounter
    days: list[date]
    period_start: pd.Timestamp
    period_end: pd.Timestamp
    awards: pd.DataFrame | None = None


@dataclass(frozen=True)
class FcrPhysics:
    """Frequency input for FCR delivery: the controller adds reserve x per-unit response each second."""
    frequency: FrequencySeries
    deadband_mhz: float = 0.0


@dataclass(frozen=True)
class AfrrPhysics:
    """aFRR activation. Without `setpoint` (CBMP rule, merit-order approximation): in each 4-s cycle a positive energy
    bid is fully activated when the up price reaches its price, a negative bid when the down price is at or below its
    price; no price = no activation. With `setpoint`: activation = German setpoint level minus the MW of better bids
    in the German merit order, capped at the awarded capacity. Energy is paid at the CBMP in both cases."""
    cbmp: CbmpSeries
    setpoint: AfrrSetpoint | None = None


class Simulation:
    def __init__(self, asset: AssetSpec, throughput: ThroughputSpec, store: SeriesStore, markets,
                 strategy, start_day, end_day, decision_lead: pd.Timedelta = pd.Timedelta(minutes=15),
                 fcr: FcrPhysics | None = None, afrr: AfrrPhysics | None = None, controller: Controller | None = None):
        """controller: the technical second-level controller; default StandardController with default settings
        (reserve first, aFRR full activation time from the market rules) fed with the FCR and aFRR signals."""
        self.asset = asset
        self.throughput = throughput
        self.store = store
        markets = [markets] if isinstance(markets, (AuctionMarket, CapacityAuctionMarket)) else list(markets)
        self.markets = sorted(markets, key=lambda m: MARKET_ORDER.index(m.name))
        names = {m.name for m in self.markets}
        if 'fcr' in names and fcr is None:
            raise ValueError('FCR market configured without frequency data (FcrPhysics)')
        if 'afrr' in names and afrr is None:
            raise ValueError('aFRR market configured without cross-border marginal prices (AfrrPhysics)')
        if 'afrr' in names and not hasattr(strategy, 'afrr_energy_bids'):
            raise ValueError(f'strategy {strategy.name} cannot place aFRR energy bids')
        self.fcr = fcr
        self.afrr = afrr
        self.controller = controller or StandardController(
            asset, ControllerSettings(), fcr.frequency if fcr else None, fcr.deadband_mhz if fcr else 0.0,
            afrr.cbmp if afrr else None, afrr.setpoint if afrr else None)
        self.strategy = strategy
        self.days = delivery_days(start_day, end_day)
        if not self.days:
            raise ValueError('Empty simulation period')
        self.decision_lead = decision_lead

    def run(self, progress=None, on_day=None) -> RunResult:
        """`progress(day, info)` after every decision; `on_day(local_day, fraction)` at every local midnight of the
        period with the simulated share of the period (for progress displays)."""
        plant = SimplePlant(self.asset)
        counter = ThroughputCounter(self.asset, self.throughput)
        book = CommitmentBook()
        decide_at, clear_at = defaultdict(list), defaultdict(list)
        continuous = [m for m in self.markets if getattr(m, 'continuous', False)]
        for market in self.markets:
            for day in self.days:
                if market in continuous:
                    for when in market.decision_times(day):
                        decide_at[when].append((market, day))
                    continue
                products = market.products(day)
                decide_at[products.gate - self.decision_lead].append((market, day))
                clear_at[products.publication].append((market, day))
        period_start = local_day_bounds(self.days[0])[0]
        period_end = local_day_bounds(self.days[-1])[1]
        telemetry, decisions, rejected = [], [], []
        energy_at = {}                                   # stored energy at each quarter-hour start

        for t in pd.date_range(min(decide_at), period_end, freq=QUARTER_HOUR, inclusive='left'):
            if on_day and t >= period_start:
                local = t.tz_convert(BERLIN)
                if local.hour == 0 and local.minute == 0:
                    on_day(local.date(), (t - period_start) / (period_end - period_start))
            for market, day in clear_at.get(t, []):
                book.add(market.clear(day, t))
            for market in continuous:
                book.add(market.process(t))
            for market, day in decide_at.get(t, []):
                products = market.products(day, t) if market in continuous else market.products(day)
                horizon = pd.date_range(t, local_day_bounds(day)[1], freq=QUARTER_HOUR, inclusive='left')
                upcoming = {m.name: m.products(day) for m in self.markets
                            if m not in continuous and m.products(day).gate > t}
                ctx = DecisionContext(now=t, view=self.store.as_of(t), asset=self.asset, throughput=self.throughput,
                                      energy_mwh=plant.energy_mwh, counter=counter,
                                      fixed_position_mw=book.net_position_mw(horizon), auction=products,
                                      fixed_reserve_mw=book.reserve_mw(horizon), upcoming=upcoming,
                                      fixed_afrr_mw=((book.reserve_mw(horizon, 'afrr', 'pos'), book.reserve_mw(horizon, 'afrr', 'neg'))
                                                     if self.afrr else None))
                decision = self.strategy.decide(ctx)
                result = market.submit(day, decision.bids, t)
                rejected += [dict(market=market.name, day=day, decided_at=t, delivery_start=b.delivery_start,
                                  quantity_mw=getattr(b, 'quantity_mw', getattr(b, 'capacity_mw', None)), reason=r)
                             for b, r in result.rejected]
                decisions.append(dict(market=market.name, day=day, decided_at=t, energy_mwh=plant.energy_mwh,
                                      accepted_bids=len(result.accepted), rejected_bids=len(result.rejected), **decision.info))
                if progress:
                    progress(day, {**decision.info, 'market': market.name})
            scheduled = book.position_at(t)
            reserve = book.reserve_at(t)
            r_pos, r_neg = (book.reserve_at(t, 'afrr', 'pos'), book.reserve_at(t, 'afrr', 'neg')) if self.afrr else (0.0, 0.0)
            energy_at[t] = plant.energy_mwh
            # aFRR energy bids for this quarter hour, placed at the energy gate with the information known then
            # (market data as of the gate; own stored energy measured at the start of the quarter hour containing it)
            bids = None
            if r_pos > 0 or r_neg > 0:
                gate = t - pd.Timedelta(AFRR_ENERGY_GATE_LEAD)
                measured_at = gate.floor(QUARTER_HOUR)
                state = EnergyGateState(energy_at.get(measured_at), measured_at, r_pos, r_neg)
                bids = self.strategy.afrr_energy_bids(self.store.as_of(gate), t, state)
            row = self.controller.step(plant, QuarterHour(t, scheduled, reserve, r_pos, r_neg, bids))
            efc = counter.record(t, t + QUARTER_HOUR, row['charge_ac_mwh'], row['discharge_ac_mwh'])
            telemetry.append(dict(start=t, scheduled_mw=scheduled, p_aux_mw=self.asset.aux_power_mw, efc=efc,
                                  in_period=period_start <= t < period_end, **row))
        for market in self.markets:
            rejected += [dict(market=market.name, day=None, decided_at=None, delivery_start=b.delivery_start,
                              quantity_mw=getattr(b, 'quantity_mw', getattr(b, 'capacity_mw', None)), reason=r)
                         for b, r in market.lapsed]
        return RunResult(pd.DataFrame(telemetry), book.to_frame(), pd.DataFrame(decisions),
                         pd.DataFrame(rejected, columns=REJECTED_COLUMNS), counter, self.days, period_start, period_end,
                         book.awards_frame())

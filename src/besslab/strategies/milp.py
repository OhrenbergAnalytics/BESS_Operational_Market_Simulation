"""Rolling multi-market MILP (reference formulation, spec §10.3), solved with HiGHS via Pyomo.

Called at every gate: FCR capacity (D-1 08:00), aFRR capacity (D-1 09:00), day-ahead, IDA1, IDA2, IDA3,
continuous intraday. Horizon: from the decision time to the end of the delivery day. All committed
energy positions and reserve awards are fixed inputs; only the products of the auction now open are
free. At a capacity gate the later auctions of the same day (aFRR capacity, day-ahead) are
*anticipated* (planned with forecast prices and continuous quantities, not bid) so that reserve is
weighed against what it displaces. Deviations, budget overruns and terminal shortfall are soft with
large penalties, so the model stays feasible when the plant has drifted.

    balance   p_dis - p_ch - P_aux = x_fixed + sum_k inc_k (n_sell - n_buy)_k + u_pos - u_neg
    energy    e[t+1] = (e[t] + eta_ch p_ch dt - p_dis/eta_dis dt + (rho r_t + rho_pos a_pos + rho_neg a_neg) dt) (1 - sd dt)
              (rho: expected net energy of FCR activation per MW, from recent frequency; rho_pos/neg: expected
              aFRR activation share at our energy bid rule, from recent cross-border marginal prices)
    mode      direction binary y per free product (single uncommitted energy set: coupled to the bid
              sign) or per quarter hour; intervals that are not free take the committed direction
    reserve   FCR r (symmetric) and aFRR a_pos / a_neg share the headroom:
              grid + f r + f_a a_pos <= P_dis, grid - f r - f_a a_neg >= -P_ch (traded schedule margins),
              (p_dis - p_ch) + r + a_pos <= P_dis, (p_dis - p_ch) - r - a_neg >= -P_ch (full activation),
              e >= E_min + (tau r + tau_a a_pos) / eta_dis, e <= E_max - (tau r + tau_a a_neg) eta_ch  (from rules)
    value     FCR price x r; aFRR own bid x acceptance probability x hours (pay-as-bid); expected aFRR energy
              k_pos p_up a_pos - k_neg p_dn a_neg
    budget    used + sum efc_t (incl. expected FCR and aFRR activation throughput) <= limit + v
    terminal  e[T] + v_T >= E_target
    SOC window, power headroom, energy reserve, deviations, budget and terminal energy are soft with large penalties.

aFRR energy bids (AfrrInputs.energy_bidding): a fixed rule around the day-ahead price, or 'water_value': after each
decision the LP with the integer decisions fixed gives the marginal value of stored energy and of the cycle budget
per quarter hour; the energy bids at the gate (T-25 min) are the resulting marginal cost of delivery from the latest
plan decided before the gate, so a nearly empty (full) store bids positive (negative) energy expensively.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyomo.environ as pyo
from pyomo.contrib.solver.common.factory import SolverFactory
from pyomo.contrib.solver.common.results import SolutionStatus

from besslab.core.time import DT_QH_H, QUARTER_HOUR, local_dates, local_day_bounds
from besslab.data.store import DataUnavailable
from besslab.markets.auction import Bid
from besslab.markets.capacity import CapacityProducts, ReserveBid
from besslab.markets.rules import capacity_rules
from besslab.plant.throughput import window_limit
from besslab.strategies.base import Decision, DecisionContext
from besslab.strategies.budget import AllocationSettings, annual_plan


ENERGY_BIDDING = ('rule', 'water_value')


@dataclass(frozen=True)
class AfrrInputs:
    capacity: object            # AfrrCapacityBidForecast (or diagnostic AfrrCapacityTruth): bid price and acceptance per block
    activation: object          # AfrrActivationForecast: expected activation share and CBMP while activated
    rule: object                # AfrrEnergyRule: energy bid prices per quarter hour
    # 'rule': energy bids from `rule` (day-ahead +- margin). 'water_value': marginal cost of delivering from the latest
    # plan decided before the energy gate: the value of stored energy (dual of the energy balance with the integer
    # decisions fixed) and of the cycle budget (dual of the budget rows + cycle price), limited to +-bid_cap
    energy_bidding: str = 'rule'
    energy_bid_cap_eur_per_mwh: float = 10_000.0
    # SOC guard at the energy gate (None = off): with the stored energy measured at the gate plus the latest plan's
    # change until the end of the quarter hour, a direction whose full activation for soc_guard_h hours would leave
    # the SOC window is bid at the cap (not activated)
    soc_guard_h: float | None = None
    # diagnostic only (AfrrEnergyBidOracle): energy bids at the gate chosen with the quarter hour's realised setpoint,
    # merit order and CBMP, from the marginal cost of the rule or plan above; the SOC guard still applies
    energy_oracle: object | None = None


@dataclass(frozen=True)
class MilpSettings:
    # Integer 0.1 MW lots make the LP relaxation equal to the continuous-lot model, so proving
    # optimality is slow although good incumbents appear early; the achieved gap is logged per decision.
    time_limit_s: float = 20.0
    mip_rel_gap: float = 5e-3
    terminal_soc: float | None = None             # None -> asset.initial_soc
    cycle_cost_eur_per_efc: float = 0.0           # optional throughput price instead of / besides limits
    fee_eur_per_mwh: float = 0.0
    imbalance_penalty_eur_per_mwh: float = 10_000.0
    budget_penalty_eur_per_efc: float = 100_000.0
    terminal_penalty_eur_per_mwh: float = 10_000.0
    integer_lots: bool = True                     # False: continuous quantities, rounded when bidding
    annual_allocation: AllocationSettings = AllocationSettings()   # only used with budget 'annual'
    anticipate: tuple[str, ...] = ('afrr', 'day_ahead')   # later auctions planned (not bid) at a capacity gate
    anticipation_weight: float = 1.0              # weight of anticipated arbitrage value at capacity gates (1 = full
                                                  # forecast value); aFRR capacity keeps its expected value
    fcr_pool_fee_share: float = 0.0               # share of FCR capacity revenue kept by the pool
    afrr_pool_fee_share: float = 0.0              # share of aFRR capacity revenue kept by the pool
    fcr_bid_price_eur_per_mw: float | None = None # None = price-independent capacity bid
    continuous_time_limit_s: float = 5.0          # solver time limit for the frequent intraday decisions
    mip_heuristic_effort: float = 0.3             # HiGHS default 0.05; more effort finds penalty-free incumbents
                                                  # sooner when the time limit ends the search (e.g. on a loaded CPU)
    # Deterministic work limit instead of the wall clock: with mip_max_nodes set, the branch-and-bound search stops
    # after that many nodes (continuous_mip_max_nodes for the intraday decisions), so results do not depend on the
    # machine or its load; the time limits then only guard against single very slow decisions (node_limit_guard_s).
    mip_max_nodes: int | None = None
    continuous_mip_max_nodes: int | None = None
    node_limit_guard_s: float = 300.0


class AuctionMilpStrategy:
    name = 'milp'

    def __init__(self, forecast, settings: MilpSettings = MilpSettings(), activation=None, afrr: AfrrInputs | None = None):
        """forecast: one forecast (day-ahead only) or {market: forecast}; activation: FCR activation-ratio forecast;
        afrr: capacity bid forecast, activation forecast and energy bid rule for aFRR."""
        self.forecasts = forecast if isinstance(forecast, dict) else {'day_ahead': forecast}
        self.settings = settings
        self.activation = activation
        self.afrr = afrr
        self.uses_future_information = (any(f.uses_future_information for f in self.forecasts.values())
                                        or bool(afrr and (afrr.capacity.uses_future_information
                                                          or getattr(afrr.activation, 'uses_future_information', False)
                                                          or afrr.energy_oracle is not None))
                                        or bool(getattr(activation, 'uses_future_information', False)))
        if afrr is not None and afrr.energy_bidding not in ENERGY_BIDDING:
            raise ValueError(f'Unknown aFRR energy bidding {afrr.energy_bidding!r}; allowed: {ENERGY_BIDDING}')
        self._energy_values: list[tuple[pd.Timestamp, pd.DataFrame]] = []   # (decided at, pos/neg bid per quarter hour)
        self._planned_energy: list[tuple[pd.Timestamp, pd.Series]] = []     # (decided at, planned stored energy at QH starts)
        self._asset = None

    def afrr_energy_bids(self, view, start: pd.Timestamp, state=None) -> tuple[float, float]:
        """Energy bid prices (positive, negative) of the quarter hour starting at `start`, from `view` at the energy gate.
        water_value: from the latest plan decided at or before the gate that covers the quarter hour, else the rule.
        state (EnergyGateState): measured stored energy for the SOC guard."""
        bids = None
        if self.afrr.energy_bidding == 'water_value':
            for decided_at, frame in reversed(self._energy_values):
                if decided_at <= view.now and start in frame.index:
                    row = frame.loc[start]
                    bids = float(row['pos']), float(row['neg'])
                    break
        pos, neg = bids if bids is not None else self.afrr.rule.bids(view, start)
        if self.afrr.energy_oracle is not None and state is not None:
            delay = float(getattr(self._asset, 'response_delay_s', 0.0) or 0.0)
            pos, neg = self.afrr.energy_oracle.bids(start, pos, neg, state.reserve_pos_mw, state.reserve_neg_mw, delay)
        guard = self.afrr.soc_guard_h
        if guard is not None and state is not None and state.energy_mwh is not None and self._asset is not None:
            a, cap = self._asset, self.afrr.energy_bid_cap_eur_per_mwh
            e_end = state.energy_mwh + self._planned_change(view.now, state.measured_at, start + QUARTER_HOUR)
            if e_end - guard * state.reserve_pos_mw / a.eta_discharge < a.e_min:
                pos = max(pos, cap)
            if e_end + guard * state.reserve_neg_mw * a.eta_charge > a.e_max:
                neg = min(neg, -cap)
        return pos, neg

    def _planned_change(self, now: pd.Timestamp, start: pd.Timestamp, end: pd.Timestamp) -> float:
        """Planned change of stored energy from `start` to `end` in the latest plan decided at or before `now`
        that covers both (schedule, auxiliary supply and expected reserve drift); 0 without such a plan."""
        for decided_at, energy in reversed(self._planned_energy):
            if decided_at <= now and start in energy.index and end in energy.index:
                return float(energy[end] - energy[start])
        return 0.0

    def _store_energy_values(self, m, qh, keep: float, a, a_ch: float, a_dis: float, cycle_price: float,
                             budget_rows: list, now: pd.Timestamp, time_limit_s: float, prices: np.ndarray) -> str:
        """Marginal cost of aFRR energy per quarter hour of the plan, from the LP with the direction binaries and
        reserve lots fixed and the trade quantities continuous (fixing the trades too leaves an extra MWh no outlet
        but the penalties, so the duals degenerate to penalty values): an extra MWh stored in quarter hour t is
        worth w_t (dual of the energy balance, EUR/MWh); one EFC more is worth mu_t (duals of the budget rows
        containing t) plus the cycle price. Delivering 1 MWh up costs w_t / eta_dis + (mu_t + c) a_dis, taking
        1 MWh down is worth w_t eta_ch - (mu_t + c) a_ch.
        Where the plan carries soft violations (SOC window, budget, terminal state), the duals take penalty values
        that no market price supports; an extra MWh can still be traded later at the forecast prices. So w_t is
        bounded by eta_dis x the lowest / highest forecast price from t to the horizon end, and mu_t by the widest
        forecast price spread per EFC; the SOC guard, not the bid price, protects the physical limits."""
        for v in m.component_data_objects(pyo.Var):
            if not v.is_integer() or v.fixed:
                continue
            if v.parent_component() in (m.ns, m.nb):
                v.domain = pyo.NonNegativeReals             # bounds stay; direction still bound by the fixed binaries
            else:
                v.fix(round(v.value or 0.0))                # None: not in the solved model (e.g. bounds 0..0)
                v.domain = pyo.Reals
        res = SolverFactory('highs').solve(m, time_limit=time_limit_s, load_solutions=False,
                                           raise_exception_on_nonoptimal_result=False)
        if res.solution_status != SolutionStatus.optimal:
            return 'lp_failed'
        duals = res.solution_loader.get_duals()
        n = len(qh)
        w = np.array([duals.get(m.energy[t], 0.0) for t in range(n)]) * keep
        mu_dual = np.zeros(n)
        for i, (rows, _) in enumerate(budget_rows):
            mu_dual[rows] += max(0.0, duals.get(m.budget[i], 0.0))
        finite = np.isfinite(prices)
        if finite.any():
            lo, hi = np.full(n, np.nan), np.full(n, np.nan)       # lowest / highest forecast price from t on
            run_lo = run_hi = np.nan
            for t in range(n - 1, -1, -1):
                if finite[t]:
                    run_lo, run_hi = np.fmin(run_lo, prices[t]), np.fmax(run_hi, prices[t])
                lo[t], hi[t] = run_lo, run_hi
            lo, hi = pd.Series(lo).bfill().ffill().to_numpy(), pd.Series(hi).bfill().ffill().to_numpy()
            w = np.clip(w, a.eta_discharge * lo, a.eta_discharge * hi)
            if a_ch + a_dis > 0:
                mu_dual = np.minimum(mu_dual, (prices[finite].max() - prices[finite].min()) / (a_ch + a_dis))
        mu = mu_dual + cycle_price
        cap = self.afrr.energy_bid_cap_eur_per_mwh
        frame = pd.DataFrame({'pos': np.clip(w / a.eta_discharge + mu * a_dis, -cap, cap),
                              'neg': np.clip(w * a.eta_charge - mu * a_ch, -cap, cap),
                              'water_value': w, 'cycle_value': mu}, index=qh)
        self._energy_values = [(t, f) for t, f in self._energy_values if f.index[-1] >= now - pd.Timedelta(days=1)]
        self._energy_values.append((now, frame))
        return 'ok'

    # ------------------------------------------------------------------ helpers
    def _energy_set(self, ctx, prod, qh, bid: bool):
        """Free window, product mapping and prices of one energy product set. A forecast with
        predict_bid_ask (continuous intraday) gives separate buy/sell prices and limit orders;
        products without a price estimate are not tradeable."""
        forecast = self.forecasts.get(prod.market)
        if forecast is None:
            raise DataUnavailable(f'no forecast configured for {prod.market}')
        if len(prod.starts) == 0:
            raise DataUnavailable(f'no open {prod.market} products')
        free = np.asarray((qh >= prod.starts[0]) & (qh < prod.end))
        product_of = np.full(len(qh), -1)
        product_of[free] = prod.starts.get_indexer(qh[free], method='ffill')
        if hasattr(forecast, 'predict_bid_ask'):
            buy_qh, sell_qh = forecast.predict_bid_ask(ctx.view, qh[free])
            price_qh = (buy_qh + sell_qh) / 2
            buy_p = buy_qh.groupby(product_of[free]).mean().reindex(range(len(prod.starts))).to_numpy()
            sell_p = sell_qh.groupby(product_of[free]).mean().reindex(range(len(prod.starts))).to_numpy()
            limit_orders = True
        else:
            price_qh = forecast.predict(ctx.view, qh[free])
            buy_p = sell_p = price_qh.groupby(product_of[free]).mean().to_numpy()
            limit_orders = False
        tradeable = np.isfinite(buy_p) & np.isfinite(sell_p)
        if not tradeable.any():
            raise DataUnavailable(f'no {prod.market} product with a price estimate at {ctx.view.now}')
        return dict(prod=prod, bid=bid, free=free, product_of=product_of, price_qh=price_qh,
                    buy_p=np.nan_to_num(buy_p), sell_p=np.nan_to_num(sell_p), tradeable=tradeable, limit_orders=limit_orders,
                    weight=1.0 if bid else self.settings.anticipation_weight)

    # ------------------------------------------------------------------ decision
    def decide(self, ctx: DecisionContext) -> Decision:
        a, s, open_ = ctx.asset, self.settings, ctx.auction
        capacity_gate = isinstance(open_, CapacityProducts)
        day_start, day_end = local_day_bounds(open_.day)
        # horizon to the end of the delivery day; every plan returns to the terminal state at midnight, which is
        # also the state later auctions assume, so intraday decisions do not act against next-day positions
        qh = pd.date_range(ctx.now, day_end, freq=QUARTER_HOUR, inclusive='left')
        n, T = len(qh), range(len(qh))
        fixed = ctx.fixed_position_mw.reindex(qh, fill_value=0.0).to_numpy()
        fixed_res = ctx.reserve(qh).to_numpy()
        in_day = np.asarray(qh >= day_start)

        # energy product sets: the open energy auction (bid) or the anticipated ones (capacity gate)
        sets = []
        try:
            if capacity_gate:
                for market in s.anticipate:
                    prod = ctx.upcoming.get(market)
                    if prod is None or isinstance(prod, CapacityProducts):
                        continue
                    try:
                        sets.append(self._energy_set(ctx, prod, qh, bid=False))
                    except DataUnavailable:
                        continue
            else:
                sets.append(self._energy_set(ctx, open_, qh, bid=True))
        except DataUnavailable as exc:
            return Decision(info={'status': 'no_forecast', 'message': str(exc)})

        # reserves: FCR (symmetric) and aFRR (positive / negative) = fixed awards plus the free blocks of the open
        # capacity auction; at the FCR gate the later aFRR auction of the same day is anticipated (continuous)
        gate = open_.market if capacity_gate else None
        fixed_pos, fixed_neg = (x.to_numpy() for x in ctx.afrr(qh))
        afrr_prod = open_ if gate == 'afrr' else (ctx.upcoming.get('afrr') if capacity_gate and 'afrr' in s.anticipate else None)
        if not isinstance(afrr_prod, CapacityProducts) or (self.afrr is None and gate != 'afrr'):
            afrr_prod = None
        fcr_relevant = gate == 'fcr' or bool(np.any(fixed_res > 0))
        afrr_relevant = afrr_prod is not None or bool(np.any(fixed_pos > 0) or np.any(fixed_neg > 0))
        rules = capacity_rules('fcr', open_.day) if fcr_relevant else None
        rules_a = capacity_rules('afrr', open_.day) if afrr_relevant else None
        block_of = open_.block_of(qh) if gate == 'fcr' else np.full(n, -1)
        block_a = afrr_prod.block_of(qh) if afrr_prod is not None else np.full(n, -1)
        fcr_price_b = None
        if gate == 'fcr':
            fc = self.forecasts.get(open_.market)
            if fc is None:
                return Decision(info={'status': 'no_forecast', 'message': f'no forecast configured for {open_.market}'})
            try:
                in_blocks = block_of >= 0
                fcr_price_b = fc.predict(ctx.view, qh[in_blocks]).groupby(block_of[in_blocks]).mean().reindex(
                    range(len(open_.starts))).to_numpy()
            except DataUnavailable as exc:
                return Decision(info={'status': 'no_forecast', 'message': str(exc)})
        if afrr_relevant and self.afrr is None:
            return Decision(info={'status': 'no_forecast', 'message': 'no aFRR bidding inputs configured'})
        afrr_bid = self.afrr.capacity.bids(ctx.view, afrr_prod) if afrr_prod is not None else None
        # expected activation per MW reserved, per quarter hour of the horizon: a causal forecast gives one value for
        # the whole horizon; a diagnostic truth (`profile`) gives the realised value of every quarter hour
        if self.activation and fcr_relevant and hasattr(self.activation, 'profile'):
            k_abs, k_net = self.activation.profile(ctx.view, qh)
            k_src = 'truth'
        else:
            k_abs, k_net, k_src = (self.activation.ratios(ctx.view) if (self.activation and fcr_relevant) else (0.0, 0.0, 'none'))
        k_abs, k_net = np.broadcast_to(np.asarray(k_abs, dtype=float), (n,)), np.broadcast_to(np.asarray(k_net, dtype=float), (n,))
        ch_per_mw, dis_per_mw = (k_abs - k_net) / 2, (k_abs + k_net) / 2          # expected AC charge / discharge per MW reserved
        rho = a.eta_charge * ch_per_mw - dis_per_mw / a.eta_discharge            # stored-energy change per MW reserved and hour
        if afrr_relevant and hasattr(self.afrr.activation, 'profile'):
            ast = self.afrr.activation.profile(ctx.view, qh)
        else:
            ast = (self.afrr.activation.stats(ctx.view) if afrr_relevant
                   else dict(k_pos=0.0, k_neg=0.0, price_up=0.0, price_dn=0.0, source='none'))
        ast = {k: (v if k == 'source' else np.broadcast_to(np.asarray(v, dtype=float), (n,))) for k, v in ast.items()}
        rho_pos, rho_neg = -ast['k_pos'] / a.eta_discharge, ast['k_neg'] * a.eta_charge   # per MW of aFRR reserved and hour

        a_ch, a_dis = ctx.throughput.efc_coefficients(a)
        annual = (annual_plan(ctx, open_.day, s.annual_allocation)
                  if ctx.throughput.limited and ctx.throughput.budget == 'annual' else None)
        cycle_price = s.cycle_cost_eur_per_efc + (annual.shadow_price_eur_per_efc if annual else 0.0)

        # ---------------- model
        m = pyo.ConcreteModel()
        lots = pyo.NonNegativeIntegers if s.integer_lots else pyo.NonNegativeReals
        # anticipated sets are a value estimate, not bids: continuous lots and no direction binaries keep the
        # capacity-gate model small (only the reserve blocks stay integer)
        lot_domain = lambda _, k, p: lots if sets[k]['bid'] else pyo.NonNegativeReals
        n_sell = {k: math.ceil(a.grid_export_limit_mw / st['prod'].volume_increment_mw) for k, st in enumerate(sets)}
        n_buy = {k: math.ceil(a.grid_import_limit_mw / st['prod'].volume_increment_mw) for k, st in enumerate(sets)}
        KP = [(k, p) for k, st in enumerate(sets) for p in range(len(st['prod'].starts))]
        m.ns = pyo.Var(KP, within=lot_domain, bounds=lambda _, k, p: (0, n_sell[k] if sets[k]['tradeable'][p] else 0))
        m.nb = pyo.Var(KP, within=lot_domain, bounds=lambda _, k, p: (0, n_buy[k] if sets[k]['tradeable'][p] else 0))

        free_any = np.zeros(n, dtype=bool)
        free_bid = np.zeros(n, dtype=bool)
        for st in sets:
            free_any |= st['free']
            if st['bid']:
                free_bid |= st['free']
        committed = {(k, p): bool(np.any(fixed[st['product_of'] == p] != 0))
                     for k, st in enumerate(sets) for p in range(len(st['prod'].starts))}
        single = len(sets) == 1
        # direction block per free quarter hour of a bid set: per product if one uncommitted set, else per quarter hour
        dir_key = {}
        for t in T:
            if not free_bid[t]:
                continue
            p = sets[0]['product_of'][t] if single else -1
            dir_key[t] = ('p', int(p)) if single and not committed[(0, p)] else ('t', t)
        Y = sorted(set(dir_key.values()))
        m.y = pyo.Var(Y, within=pyo.Binary)
        charging_fixed = fixed + a.aux_power_mw < 0
        m.pch = pyo.Var(T, bounds=lambda _, t: (0, a.power_charge_mw if free_any[t] or charging_fixed[t] else 0))
        m.pdis = pyo.Var(T, bounds=lambda _, t: (0, a.power_discharge_mw if free_any[t] or not charging_fixed[t] else 0))
        # SOC window soft in the plan: expected FCR drift in intervals whose direction is already fixed can push a
        # measured SOC at the limit beyond it; the plant enforces the physical limit anyway.
        m.e = pyo.Var(range(n + 1))
        m.vsoc = pyo.Var(range(1, n + 1), within=pyo.NonNegativeReals)
        m.soc_max = pyo.Constraint(range(1, n + 1), rule=lambda _, j: m.e[j] <= a.e_max + m.vsoc[j])
        m.soc_min = pyo.Constraint(range(1, n + 1), rule=lambda _, j: m.e[j] >= a.e_min - m.vsoc[j])
        m.up = pyo.Var(T, within=pyo.NonNegativeReals)
        m.un = pyo.Var(T, within=pyo.NonNegativeReals)
        m.vt = pyo.Var(within=pyo.NonNegativeReals)
        m.e[0].fix(ctx.energy_mwh)

        if gate == 'fcr':
            f_power = rules.power_margin_factor
            n_res = int(math.floor(min(a.power_discharge_mw, a.power_charge_mw) / (f_power * open_.increment_mw) + 1e-9))
            m.nr = pyo.Var(range(len(open_.starts)), within=lots, bounds=(0, n_res))
        if afrr_prod is not None:
            inc_a = afrr_prod.increment_mw
            n_res_a = int(math.floor(min(a.power_discharge_mw, a.power_charge_mw) / (rules_a.power_margin_factor * inc_a) + 1e-9))
            DB = [(d, b) for d in ('pos', 'neg') for b in range(len(afrr_prod.starts))]
            m.na = pyo.Var(DB, within=lots if gate == 'afrr' else pyo.NonNegativeReals,
                           bounds=lambda _, d, b: (0, n_res_a if np.isfinite(afrr_bid[d][0][b]) else 0))

        def scheduled(t):
            expr = float(fixed[t])
            for k, st in enumerate(sets):
                if st['free'][t]:
                    p = st['product_of'][t]
                    expr = expr + st['prod'].volume_increment_mw * (m.ns[k, p] - m.nb[k, p])
            return expr

        def reserve(t):
            expr = float(fixed_res[t])
            if block_of[t] >= 0:
                expr = expr + open_.increment_mw * m.nr[int(block_of[t])]
            return expr

        def afrr(t, d):
            expr = float((fixed_pos if d == 'pos' else fixed_neg)[t])
            if block_a[t] >= 0:
                expr = expr + inc_a * m.na[d, int(block_a[t])]
            return expr

        res_t = {t: reserve(t) for t in T}
        rp = {t: afrr(t, 'pos') for t in T}
        rn = {t: afrr(t, 'neg') for t in T}
        may_reserve = [t for t in T if fixed_res[t] > 0 or fixed_pos[t] > 0 or fixed_neg[t] > 0 or block_of[t] >= 0 or block_a[t] >= 0]
        grid = {t: m.pdis[t] - m.pch[t] - a.aux_power_mw for t in T}
        m.balance = pyo.Constraint(T, rule=lambda _, t: grid[t] == scheduled(t) + m.up[t] - m.un[t])
        # headroom is soft (like the SOC window): in intervals whose schedule is already fixed, a partly filled
        # intraday order or lot rounding can leave committed reserve without its planned headroom; a hard
        # constraint would make every later decision of the day infeasible. The plant limits physically anyway.
        m.vh = pyo.Var(T, within=pyo.NonNegativeReals)
        m.export = pyo.Constraint(T, rule=lambda _, t: grid[t] + res_t[t] + rp[t] <= a.grid_export_limit_mw + m.vh[t])
        m.import_ = pyo.Constraint(T, rule=lambda _, t: grid[t] - res_t[t] - rn[t] >= -a.grid_import_limit_mw - m.vh[t])
        if may_reserve:
            f_power, tau = (rules.power_margin_factor, rules.energy_reserve_h) if rules else (0.0, 0.0)
            f_a, tau_a = (rules_a.power_margin_factor, rules_a.energy_reserve_h) if rules_a else (0.0, 0.0)
            # FCR and aFRR share the headroom (no double sale): power margins on the traded schedule, full
            # activation of all reserves on top of the battery set point (schedule + auxiliary supply)
            m.res_up = pyo.Constraint(may_reserve, rule=lambda _, t: grid[t] + f_power * res_t[t] + f_a * rp[t] <= a.power_discharge_mw + m.vh[t])
            m.res_dn = pyo.Constraint(may_reserve, rule=lambda _, t: grid[t] - f_power * res_t[t] - f_a * rn[t] >= -a.power_charge_mw - m.vh[t])
            m.res_up_phys = pyo.Constraint(may_reserve, rule=lambda _, t: m.pdis[t] - m.pch[t] + res_t[t] + rp[t] <= a.power_discharge_mw + m.vh[t])
            m.res_dn_phys = pyo.Constraint(may_reserve, rule=lambda _, t: m.pdis[t] - m.pch[t] - res_t[t] - rn[t] >= -a.power_charge_mw - m.vh[t])
            # energy reserve on every planned state (not the measured start state); soft, because actual
            # activation can have moved the SOC into the reserve band before this decision
            bounds_idx = sorted({(t, j) for t in may_reserve for j in (t, t + 1) if j > 0})
            m.vres = pyo.Var(bounds_idx, within=pyo.NonNegativeReals)
            m.res_emin = pyo.Constraint(bounds_idx, rule=lambda _, t, j: m.e[j] + m.vres[t, j] >= a.e_min + (tau * res_t[t] + tau_a * rp[t]) / a.eta_discharge)
            m.res_emax = pyo.Constraint(bounds_idx, rule=lambda _, t, j: m.e[j] - m.vres[t, j] <= a.e_max - (tau * res_t[t] + tau_a * rn[t]) * a.eta_charge)

        free_t = list(dir_key)
        m.mode_ch = pyo.Constraint(free_t, rule=lambda _, t: m.pch[t] <= a.power_charge_mw * m.y[dir_key[t]])
        m.mode_dis = pyo.Constraint(free_t, rule=lambda _, t: m.pdis[t] <= a.power_discharge_mw * (1 - m.y[dir_key[t]]))
        coupled = [(0, p) for (kind, p) in Y if kind == 'p']
        m.mode_buy = pyo.Constraint(coupled, rule=lambda _, k, p: m.nb[k, p] <= n_buy[k] * m.y[('p', p)])
        m.mode_sell = pyo.Constraint(coupled, rule=lambda _, k, p: m.ns[k, p] <= n_sell[k] * (1 - m.y[('p', p)]))

        keep = 1 - a.self_discharge_per_h * DT_QH_H
        m.energy = pyo.Constraint(T, rule=lambda _, t: m.e[t + 1] == keep * (
            m.e[t] + a.eta_charge * m.pch[t] * DT_QH_H - m.pdis[t] / a.eta_discharge * DT_QH_H
            + (float(rho[t]) * res_t[t] + float(rho_pos[t]) * rp[t] + float(rho_neg[t]) * rn[t]) * DT_QH_H))
        target = (a.initial_soc if s.terminal_soc is None else s.terminal_soc) * a.energy_nominal_mwh
        m.terminal = pyo.Constraint(expr=m.e[n] + m.vt >= target)

        efc_res = a_ch * ch_per_mw + a_dis * dis_per_mw
        efc = {t: (a_ch * m.pch[t] + a_dis * m.pdis[t] + float(efc_res[t]) * res_t[t]
                   + a_dis * float(ast['k_pos'][t]) * rp[t] + a_ch * float(ast['k_neg'][t]) * rn[t]) * DT_QH_H for t in T}
        budget_rows = self._budget_rows(ctx, qh, in_day, annual.cap_efc if annual else None)
        m.vb = pyo.Var(range(len(budget_rows)), within=pyo.NonNegativeReals)
        m.budget = pyo.Constraint(range(len(budget_rows)), rule=lambda _, i: (
            sum(efc[t] for t in budget_rows[i][0]) <= budget_rows[i][1] + m.vb[i]))

        # value components, kept apart so the decision log can compare them with the realised results
        v_trade = 0
        for k, st in enumerate(sets):
            inc, dur_h = st['prod'].volume_increment_mw, st['prod'].minutes / 60
            v_trade = v_trade + st['weight'] * sum((st['sell_p'][p] - s.fee_eur_per_mwh) * inc * m.ns[k, p] * dur_h
                                                   - (st['buy_p'][p] + s.fee_eur_per_mwh) * inc * m.nb[k, p] * dur_h
                                                   for p in range(len(st['prod'].starts)))
        v_fcr = v_afrr_cap = 0
        if gate == 'fcr':
            v_fcr = (1 - s.fcr_pool_fee_share) * sum(float(fcr_price_b[b]) * open_.increment_mw * m.nr[b]
                                                     for b in range(len(open_.starts)) if np.isfinite(fcr_price_b[b]))
        if afrr_prod is not None:
            # pay-as-bid capacity: own bid x acceptance probability x block hours (also when anticipated at the FCR
            # gate: anticipation_weight discounts forecast arbitrage only, the capacity value is already an expectation)
            hours = [(e - st_) / pd.Timedelta(hours=1) for st_, e in zip(afrr_prod.starts, afrr_prod.ends)]
            v_afrr_cap = (1 - s.afrr_pool_fee_share) * sum(
                float(afrr_bid[d][0][b] * afrr_bid[d][1][b] * hours[b]) * inc_a * m.na[d, b]
                for d, b in DB if np.isfinite(afrr_bid[d][0][b]))
        # expected aFRR energy: sold at the up price while activated, bought at the down price; the energy
        # itself moves the SOC (rho_pos / rho_neg) and has to be replaced through the energy markets
        afrr_energy_t = {t: (float(ast['k_pos'][t] * ast['price_up'][t]) * rp[t]
                             - float(ast['k_neg'][t] * ast['price_dn'][t]) * rn[t]) * DT_QH_H
                         for t in may_reserve} if afrr_relevant else {}
        trade = v_trade + v_fcr + v_afrr_cap + sum(afrr_energy_t.values())
        penalties = (s.imbalance_penalty_eur_per_mwh * sum(m.up[t] + m.un[t] for t in T) * DT_QH_H
                     + (s.imbalance_penalty_eur_per_mwh * sum(m.vres[i] for i in m.vres) if may_reserve else 0)
                     + s.imbalance_penalty_eur_per_mwh * sum(m.vsoc[j] for j in m.vsoc)
                     + s.imbalance_penalty_eur_per_mwh * sum(m.vh[t] for t in T) * DT_QH_H
                     + s.budget_penalty_eur_per_efc * sum(m.vb[i] for i in m.vb)
                     + s.terminal_penalty_eur_per_mwh * m.vt
                     + cycle_price * sum(efc[t] for t in T))
        m.obj = pyo.Objective(expr=trade - penalties, sense=pyo.maximize)

        started = time.perf_counter()
        limit_s = s.continuous_time_limit_s if open_.market == 'idc' else s.time_limit_s
        max_nodes = s.continuous_mip_max_nodes if open_.market == 'idc' else s.mip_max_nodes
        options = {'mip_heuristic_effort': s.mip_heuristic_effort}
        if max_nodes is not None:
            options['mip_max_nodes'] = int(max_nodes)
            limit_s = s.node_limit_guard_s
        res = SolverFactory('highs').solve(m, time_limit=limit_s, rel_gap=s.mip_rel_gap, solver_options=options,
                                           load_solutions=False, raise_exception_on_nonoptimal_result=False)
        info = dict(status=res.solution_status.name, termination=res.termination_condition.name,
                    runtime_s=round(time.perf_counter() - started, 3), objective=res.incumbent_objective,
                    bound=res.objective_bound, n_binaries=len(Y), cycle_price_eur_per_efc=cycle_price,
                    mip_nodes=getattr(res.extra_info, 'mip_node_count', None))
        if fcr_relevant:
            info.update(fcr_activation_abs=float(k_abs.mean()), fcr_activation_net=float(k_net.mean()), fcr_activation_source=k_src)
        if afrr_relevant:
            info.update(afrr_k_pos=float(ast['k_pos'].mean()), afrr_k_neg=float(ast['k_neg'].mean()),
                        afrr_price_up=float(ast['price_up'].mean()), afrr_price_dn=float(ast['price_dn'].mean()),
                        afrr_activation_source=ast['source'])
        if annual:
            info.update(annual_cap_efc=annual.cap_efc, annual_used_efc=annual.used_to_date_efc,
                        annual_target_efc=annual.target_to_date_efc)
        if res.solution_status not in (SolutionStatus.optimal, SolutionStatus.feasible):
            info['status'] = 'solver_failed'
            return Decision(info=info)
        res.solution_loader.load_vars()
        if res.incumbent_objective is not None and res.objective_bound is not None:
            info['mip_gap'] = abs(res.objective_bound - res.incumbent_objective) / max(abs(res.incumbent_objective), 1e-9)
        # planned values at forecast prices: trades of this decision's product sets (open or anticipated), reserve
        # capacity of the open or anticipated blocks, expected aFRR energy and reserve in the delivery day
        day_t = [t for t in T if in_day[t]]
        mean_day = lambda expr: float(np.mean([pyo.value(expr[t]) for t in day_t])) if day_t else 0.0
        info.update(plan_trade_eur=float(pyo.value(v_trade)), plan_fcr_eur=float(pyo.value(v_fcr)),
                    plan_afrr_capacity_eur=float(pyo.value(v_afrr_cap)),
                    plan_afrr_energy_eur=float(sum(pyo.value(v) for t, v in afrr_energy_t.items() if in_day[t])),
                    plan_fcr_mw=mean_day(res_t), plan_afrr_pos_mw=mean_day(rp), plan_afrr_neg_mw=mean_day(rn))

        bids = []
        for k, st in enumerate(sets):
            if not st['bid']:
                continue
            prod = st['prod']
            for p, start in enumerate(prod.starts):
                steps = round(pyo.value(m.ns[k, p]) - pyo.value(m.nb[k, p]))
                if steps:
                    limit = (float(st['sell_p'][p]) if steps > 0 else float(st['buy_p'][p])) if st['limit_orders'] else None
                    bids.append(Bid(prod.market, start, start + pd.Timedelta(minutes=prod.minutes),
                                    round(steps * prod.volume_increment_mw, 6), limit, ctx.now))
        if gate == 'fcr':
            for b, (start, end) in enumerate(zip(open_.starts, open_.ends)):
                steps = round(pyo.value(m.nr[b]))
                if steps:
                    bids.append(ReserveBid(open_.market, start, end, round(steps * open_.increment_mw, 6),
                                           s.fcr_bid_price_eur_per_mw, ctx.now))
        if gate == 'afrr':
            for d, b in DB:
                steps = round(pyo.value(m.na[d, b]))
                if steps:
                    bids.append(ReserveBid('afrr', open_.starts[b], open_.ends[b], round(steps * inc_a, 6),
                                           round(float(afrr_bid[d][0][b]), 2), ctx.now, d))
        price_col = np.full(n, np.nan)
        for st in sets:
            price_col[st['free']] = st['price_qh'].to_numpy()
        plan = pd.DataFrame({
            'fixed_mw': fixed,
            'scheduled_mw': [pyo.value(scheduled(t)) for t in T],
            'reserve_mw': [pyo.value(res_t[t]) for t in T],
            'afrr_pos_mw': [pyo.value(rp[t]) for t in T],
            'afrr_neg_mw': [pyo.value(rn[t]) for t in T],
            'p_charge_mw': [pyo.value(m.pch[t]) for t in T],
            'p_discharge_mw': [pyo.value(m.pdis[t]) for t in T],
            'energy_start_mwh': [pyo.value(m.e[t]) for t in T],
            'price_forecast': price_col,
            'efc': [pyo.value(efc[t]) for t in T],
        }, index=qh)
        if may_reserve:
            info['reserve_energy_shortfall_mwh'] = float(sum(pyo.value(m.vres[i]) for i in m.vres))
        info['planned_soc_violation_mwh'] = float(sum(pyo.value(m.vsoc[j]) for j in m.vsoc))
        info['planned_headroom_violation_mwh'] = float(sum(pyo.value(m.vh[t]) for t in T)) * DT_QH_H
        info.update(planned_imbalance_mwh=float(sum(pyo.value(m.up[t] + m.un[t]) for t in T) * DT_QH_H),
                    budget_slack_efc=float(sum(pyo.value(m.vb[i]) for i in m.vb)),
                    terminal_shortfall_mwh=float(pyo.value(m.vt)), n_bids=len(bids))
        if self.afrr is not None:
            self._asset = a
            energy = pd.Series([pyo.value(m.e[j]) for j in range(n + 1)], index=qh.append(pd.DatetimeIndex([qh[-1] + QUARTER_HOUR])))
            self._planned_energy = [(t, e) for t, e in self._planned_energy if e.index[-1] >= ctx.now - pd.Timedelta(days=1)]
            self._planned_energy.append((ctx.now, energy))
        if self.afrr is not None and self.afrr.energy_bidding == 'water_value':   # last: fixes the model's integers
            info['afrr_energy_values'] = self._store_energy_values(m, qh, keep, a, a_ch, a_dis, cycle_price, budget_rows,
                                                                   ctx.now, s.continuous_time_limit_s, price_col)
        return Decision(bids=bids, plan=plan, info=info)

    @staticmethod
    def _budget_rows(ctx: DecisionContext, qh: pd.DatetimeIndex, in_day: np.ndarray,
                     annual_cap: float | None) -> list[tuple[list[int], float]]:
        """(horizon intervals, remaining EFC) per budget window touching the horizon."""
        spec = ctx.throughput
        if not spec.limited:
            return []
        if spec.budget == 'calendar_day':
            days = local_dates(qh)
            return [(list(np.flatnonzero(days == d)), window_limit(spec, d) - ctx.counter.used_calendar_day(d))
                    for d in sorted(set(days))]
        if spec.budget == 'annual':
            return [(list(np.flatnonzero(in_day)), annual_cap)]
        # rolling_24h: every 24 h window ending inside the horizon, past part from the counter
        limit = spec.limit_efc_per_day
        h = ctx.counter.history
        recent = h[h['start'] >= ctx.now - pd.Timedelta(hours=24)] if not h.empty else h
        rows = []
        for k, start in enumerate(qh):
            window_start = start + QUARTER_HOUR - pd.Timedelta(hours=24)
            past = float(recent.loc[recent['start'] >= window_start, 'efc'].sum()) if not recent.empty else 0.0
            rows.append(([t for t in range(k + 1) if qh[t] >= window_start], limit - past))
        return rows


DayAheadMilpStrategy = AuctionMilpStrategy   # backwards-compatible name

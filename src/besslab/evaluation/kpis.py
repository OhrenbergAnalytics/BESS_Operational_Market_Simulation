"""Technical and economic KPIs of one run (spec §12.3), restricted to the delivery period."""
from __future__ import annotations

import pandas as pd

from besslab.core.config import AssetSpec, ThroughputSpec
from besslab.engine.simulator import RunResult
from besslab.plant.throughput import window_limit


def cash_kpis(cashflows: pd.DataFrame, period_start, period_end, n_days: int, imbalance_priced: bool) -> dict:
    """Result KPIs from the cashflows of the delivery period; the net result includes imbalance settlement when priced."""
    starts = pd.to_datetime(cashflows['delivery_start'], utc=True)
    cf = cashflows[(starts >= pd.Timestamp(period_start)) & (starts < pd.Timestamp(period_end))]
    part = {c: float(cf.loc[cf['category'] == c, 'amount_eur'].sum())
            for c in ('energy_trade', 'fee', 'capacity', 'pool_fee', 'afrr_energy', 'imbalance')}
    net = sum(part.values())
    return dict(trade_result_eur=round(part['energy_trade'], 2), fees_eur=round(part['fee'], 2),
                capacity_revenue_eur=round(part['capacity'], 2), pool_fee_eur=round(part['pool_fee'], 2),
                **({'afrr_energy_result_eur': round(part['afrr_energy'], 2)} if (cf['category'] == 'afrr_energy').any() else {}),
                imbalance_result_eur=round(part['imbalance'], 2) if imbalance_priced else None,
                net_result_eur=round(net, 2), net_result_eur_per_day=round(net / n_days, 2), imbalance_priced=imbalance_priced)


def compute_kpis(result: RunResult, asset: AssetSpec, spec: ThroughputSpec, cashflows: pd.DataFrame,
                 imbalance_priced: bool = False) -> dict:
    tel = result.telemetry[result.telemetry['in_period']]
    in_period = (cashflows['delivery_start'] >= result.period_start) & (cashflows['delivery_start'] < result.period_end)
    cf = cashflows[in_period]
    counter = result.counter
    per_day = counter.per_local_day()
    per_day = per_day[[d in set(result.days) for d in per_day.index]]
    limit = window_limit(spec, result.days[0]) if spec.limited else None
    daily_limit = spec.limit_efc_per_day if spec.limited and spec.budget != 'annual' else None
    rolling = counter.rolling_24h_max()
    rolling = rolling[(rolling.index > result.period_start) & (rolling.index <= result.period_end)]
    first, last = tel.iloc[0], tel.iloc[-1]
    balance = (last['energy_end_mwh'] - first['energy_start_mwh']
               - (tel['charge_ac_mwh'] * asset.eta_charge - tel['discharge_ac_mwh'] / asset.eta_discharge
                  - tel['self_discharge_mwh']).sum())
    decisions = result.decisions
    n_days = len(result.days)
    soc = tel['energy_end_mwh'] / asset.energy_nominal_mwh
    soc_min_col = tel['energy_min_mwh'] if 'energy_min_mwh' in tel else tel['energy_end_mwh']
    soc_max_col = tel['energy_max_mwh'] if 'energy_max_mwh' in tel else tel['energy_end_mwh']
    trades = cf[cf['category'] == 'energy_trade']
    per_market = {f'trade_result_eur_{m}': round(float(v), 2) for m, v in trades.groupby('market')['amount_eur'].sum().items()}
    per_market |= {f'traded_mwh_{m}': round(float(v), 3) for m, v in trades.groupby('market')['quantity_mwh'].apply(lambda q: q.abs().sum()).items()}
    capacity_cf = cf[cf['category'].isin(['capacity', 'pool_fee'])]
    per_market |= {f'capacity_result_eur_{m}': round(float(v), 2) for m, v in capacity_cf.groupby('market')['amount_eur'].sum().items()}
    fcr = {}
    if 'fcr_reserved_mw' in tel and tel['fcr_reserved_mw'].gt(0).any():
        fcr = dict(fcr_reserved_mwh=round(float(tel['fcr_reserved_mw'].sum() * 0.25), 3),
                   fcr_mean_reserved_mw=round(float(tel['fcr_reserved_mw'].mean()), 4),
                   fcr_request_abs_mwh=round(float(tel['fcr_request_abs_mwh'].sum()), 4),
                   fcr_request_net_mwh=round(float(tel['fcr_request_net_mwh'].sum()), 4),
                   fcr_shortfall_mwh=round(float(tel['fcr_shortfall_mwh'].sum()), 5),
                   fcr_quarter_hours_with_shortfall=int(tel['fcr_shortfall_mwh'].gt(1e-9).sum()),
                   fcr_missing_frequency_seconds=int(tel['fcr_missing_seconds'].sum()))
    afrr = {}
    if 'afrr_pos_reserved_mw' in tel and (tel['afrr_pos_reserved_mw'].gt(0).any() or tel['afrr_neg_reserved_mw'].gt(0).any()):
        afrr = dict(afrr_pos_reserved_mwh=round(float(tel['afrr_pos_reserved_mw'].sum() * 0.25), 3),
                    afrr_neg_reserved_mwh=round(float(tel['afrr_neg_reserved_mw'].sum() * 0.25), 3),
                    afrr_mean_pos_mw=round(float(tel['afrr_pos_reserved_mw'].mean()), 4),
                    afrr_mean_neg_mw=round(float(tel['afrr_neg_reserved_mw'].mean()), 4),
                    afrr_request_pos_mwh=round(float(tel['afrr_request_pos_mwh'].sum()), 4),
                    afrr_request_neg_mwh=round(float(tel['afrr_request_neg_mwh'].sum()), 4),
                    afrr_pos_mwh=round(float(tel['afrr_pos_mwh'].sum()), 4), afrr_neg_mwh=round(float(tel['afrr_neg_mwh'].sum()), 4),
                    afrr_shortfall_mwh=round(float(tel['afrr_shortfall_mwh'].sum()), 5),
                    afrr_quarter_hours_with_shortfall=int(tel['afrr_shortfall_mwh'].gt(1e-9).sum()))
    lapsed = result.rejected['reason'].astype(str).str.startswith('auction not held') if len(result.rejected) else pd.Series(dtype=bool)
    return dict(
        days=n_days,
        **cash_kpis(cashflows, result.period_start, result.period_end, n_days, imbalance_priced),
        imbalance_abs_mwh=round(float(tel['imbalance_mwh'].abs().sum()), 4),
        imbalance_net_mwh=round(float(tel['imbalance_mwh'].sum()), 4),
        charged_ac_mwh=round(float(tel['charge_ac_mwh'].sum()), 4),
        discharged_ac_mwh=round(float(tel['discharge_ac_mwh'].sum()), 4),
        aux_mwh=round(float((tel['p_aux_mw'] * 0.25).sum()), 4),
        efc_total=round(float(tel['efc'].sum()), 4),
        efc_per_day_mean=round(float(per_day.mean()), 4) if len(per_day) else 0.0,
        efc_per_day_max=round(float(per_day.max()), 4) if len(per_day) else 0.0,
        days_over_daily_limit=int((per_day > daily_limit + 1e-6).sum()) if daily_limit is not None else None,
        efc_rolling_24h_max=round(float(rolling.max()), 4) if len(rolling) else 0.0,
        annual_limit_efc=limit if spec.budget == 'annual' else None,
        soc_mean=round(float(soc.mean()), 4),
        soc_min=round(float(soc_min_col.min() / asset.energy_nominal_mwh), 4),
        soc_max=round(float(soc_max_col.max() / asset.energy_nominal_mwh), 4),
        share_steps_curtailed=round(float(tel['limited_by'].notna().mean()), 4),
        energy_balance_error_mwh=round(float(balance), 9),
        # stored energy is not valued in the result; runs ending fuller or emptier differ by this amount
        energy_start_mwh=round(float(first['energy_start_mwh']), 4),
        energy_delta_mwh=round(float(last['energy_end_mwh'] - first['energy_start_mwh']), 4),
        decisions_failed=int((~decisions['status'].isin(['optimal', 'feasible', 'heuristic', 'no_forecast'])).sum()) if len(decisions) else 0,
        decisions_without_data=int(decisions['status'].eq('no_forecast').sum()) if len(decisions) else 0,
        bids_rejected=int((~lapsed).sum()) if len(lapsed) else 0,
        bids_lapsed_auction_not_held=int(lapsed.sum()) if len(lapsed) else 0,
        solver_runtime_s=round(float(decisions['runtime_s'].sum()), 2) if 'runtime_s' in decisions else None,
        **per_market,
        **fcr,
        **afrr,
    )

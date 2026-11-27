"""Append-only commitment book and cashflow booking (spec §11.3/11.4).

Every fill creates a cashflow; the plant only sees the resulting net position per interval. Selling
and buying back the same delivery therefore yields a trading result but no physical throughput.
Reserve awards (FCR) are kept separately as capacity per quarter hour; they bind the plant to
respond to frequency and are paid per MW and block.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from besslab.core.time import QUARTER_HOUR
from besslab.markets.auction import Fill
from besslab.markets.capacity import ReserveAward

CASHFLOW_COLUMNS = ['market', 'category', 'delivery_start', 'booked_at', 'quantity_mwh', 'unit_price', 'amount_eur']


class CommitmentBook:
    def __init__(self):
        self._fills: list[Fill] = []
        self._awards: list[ReserveAward] = []
        self._position: dict[pd.Timestamp, float] = {}
        self._reserve: dict[tuple[str, str], dict[pd.Timestamp, float]] = {}   # (market, direction) -> MW per QH

    def add(self, items) -> None:
        for item in items:
            qhs = pd.date_range(item.delivery_start, item.delivery_end, freq=QUARTER_HOUR, inclusive='left')
            if isinstance(item, ReserveAward):
                self._awards.append(item)
                book = self._reserve.setdefault((item.market, item.direction), {})
                for qh in qhs:
                    book[qh] = book.get(qh, 0.0) + item.capacity_mw
            else:
                self._fills.append(item)
                for qh in qhs:
                    self._position[qh] = self._position.get(qh, 0.0) + item.quantity_mw

    @property
    def fills(self) -> tuple[Fill, ...]:
        return tuple(self._fills)

    def position_at(self, qh_start: pd.Timestamp) -> float:
        return self._position.get(qh_start, 0.0)

    def reserve_at(self, qh_start: pd.Timestamp, market: str = 'fcr', direction: str = 'sym') -> float:
        """Committed reserve capacity (MW) in this quarter hour (FCR symmetric, aFRR pos/neg)."""
        return self._reserve.get((market, direction), {}).get(qh_start, 0.0)

    def net_position_mw(self, starts: pd.DatetimeIndex) -> pd.Series:
        """Committed net grid power per quarter hour (+ = export/sell)."""
        return pd.Series([self._position.get(t, 0.0) for t in starts], index=starts, dtype=float)

    def reserve_mw(self, starts: pd.DatetimeIndex, market: str = 'fcr', direction: str = 'sym') -> pd.Series:
        book = self._reserve.get((market, direction), {})
        return pd.Series([book.get(t, 0.0) for t in starts], index=starts, dtype=float)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{**f.__dict__, 'energy_mwh': f.energy_mwh, 'amount_eur': f.amount_eur} for f in self._fills],
                            columns=['market', 'delivery_start', 'delivery_end', 'quantity_mw', 'price_eur_per_mwh',
                                     'executed_at', 'energy_mwh', 'amount_eur'])

    def awards_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{**a.__dict__, 'amount_eur': a.amount_eur} for a in self._awards],
                            columns=['market', 'delivery_start', 'delivery_end', 'capacity_mw', 'price_eur_per_mw',
                                     'executed_at', 'direction', 'amount_eur'])


def fill_cashflows(fills: pd.DataFrame, fees_eur_per_mwh: dict[str, float]) -> pd.DataFrame:
    """Trading result and fees per fill; positive amount = income."""
    rows = []
    for fill in fills.itertuples():
        rows.append(dict(market=fill.market, category='energy_trade', delivery_start=fill.delivery_start,
                         booked_at=fill.executed_at, quantity_mwh=fill.energy_mwh, unit_price=fill.price_eur_per_mwh,
                         amount_eur=fill.amount_eur))
        fee = fees_eur_per_mwh.get(fill.market, 0.0)
        if fee:
            rows.append(dict(market=fill.market, category='fee', delivery_start=fill.delivery_start,
                             booked_at=fill.executed_at, quantity_mwh=abs(fill.energy_mwh), unit_price=-fee,
                             amount_eur=-fee * abs(fill.energy_mwh)))
    return pd.DataFrame(rows, columns=CASHFLOW_COLUMNS)


def imbalance_cashflows(telemetry: pd.DataFrame, price_long: pd.Series, price_short: pd.Series) -> pd.DataFrame:
    """Balancing-group deviation of the delivery period settled at the imbalance price (single price
    system: a long position is credited, a short one pays; positive amount = income).
    telemetry: start, imbalance_mwh (delivered - scheduled, + = long), in_period."""
    tel = telemetry[telemetry['in_period'] & (telemetry['imbalance_mwh'].abs() > 1e-12)]
    starts = pd.DatetimeIndex(pd.to_datetime(tel['start'], utc=True))
    imbalance = tel['imbalance_mwh'].to_numpy()
    price = pd.Series(price_long.reindex(starts).to_numpy(), index=starts).where(imbalance > 0, price_short.reindex(starts).to_numpy())
    if price.isna().any():
        raise ValueError(f'no imbalance price for {int(price.isna().sum())} quarter hours with deviation, first {price.index[price.isna()][0]}')
    return pd.DataFrame(dict(market='imbalance', category='imbalance', delivery_start=starts, booked_at=starts + QUARTER_HOUR,
                             quantity_mwh=imbalance, unit_price=price.to_numpy(), amount_eur=imbalance * price.to_numpy()),
                        columns=CASHFLOW_COLUMNS)


def afrr_energy_cashflows(telemetry: pd.DataFrame) -> pd.DataFrame:
    """aFRR energy per quarter hour at the cross-border marginal prices (positive: provider paid for delivered
    energy; negative: provider pays the down price for absorbed energy, is paid when that price is negative).
    telemetry: start, afrr_pos_mwh, afrr_neg_mwh (delivered), afrr_energy_eur (already priced per cycle)."""
    if 'afrr_energy_eur' not in telemetry:
        return pd.DataFrame(columns=CASHFLOW_COLUMNS)
    tel = telemetry[(telemetry['afrr_pos_mwh'] > 0) | (telemetry['afrr_neg_mwh'] > 0)]
    starts = pd.DatetimeIndex(pd.to_datetime(tel['start'], utc=True))
    qty = (tel['afrr_pos_mwh'] - tel['afrr_neg_mwh']).to_numpy()
    amount = tel['afrr_energy_eur'].to_numpy()
    with np.errstate(divide='ignore', invalid='ignore'):
        unit = np.where(np.abs(qty) > 1e-12, amount / qty, np.nan)
    return pd.DataFrame(dict(market='afrr', category='afrr_energy', delivery_start=starts, booked_at=starts + QUARTER_HOUR,
                             quantity_mwh=qty, unit_price=unit, amount_eur=amount), columns=CASHFLOW_COLUMNS)


def reserve_cashflows(awards: pd.DataFrame, pool_fee_share: dict[str, float]) -> pd.DataFrame:
    """Capacity payment per award (MW x EUR/MW per block) and, for pool participation, the pool fee."""
    rows = []
    for award in awards.itertuples():
        rows.append(dict(market=award.market, category='capacity', delivery_start=award.delivery_start,
                         booked_at=award.executed_at, quantity_mwh=0.0, unit_price=award.price_eur_per_mw,
                         amount_eur=award.amount_eur))
        share = pool_fee_share.get(award.market, 0.0)
        if share:
            rows.append(dict(market=award.market, category='pool_fee', delivery_start=award.delivery_start,
                             booked_at=award.executed_at, quantity_mwh=0.0, unit_price=-share,
                             amount_eur=-share * award.amount_eur))
    return pd.DataFrame(rows, columns=CASHFLOW_COLUMNS)

"""Versioned auction rules (spec D04). No silent fallback to today's rules for unverified dates.

Product resolution and delivery window are verified against the EPEX files; gate and publication
times and the volume increment are assumptions until checked against the product rules of the year.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, time


@dataclass(frozen=True)
class AuctionRules:
    market: str
    effective_from: date
    effective_to: date | None      # exclusive
    product_minutes: int
    gate_local: time
    gate_day_offset: int           # relative to the delivery day (-1 = day before)
    publication_local: time
    publication_day_offset: int
    delivery_from_local: time      # first delivered local time of the day (IDA3: 12:00)
    volume_increment_mw: float
    status: str
    source: str


_ASSUMED = 'gate, publication time and volume increment are assumptions to be checked against the product rules'
_DA = dict(gate_local=time(12, 0), gate_day_offset=-1, publication_local=time(12, 45), publication_day_offset=-1,
           delivery_from_local=time(0, 0), volume_increment_mw=0.1)
_IDA = dict(product_minutes=15, volume_increment_mw=0.1)

AUCTION_RULES = [
    AuctionRules('day_ahead', date(2024, 1, 1), date(2025, 10, 1), 60, **_DA,
                 status='hourly products verified against EPEX 2024/2025 files; ' + _ASSUMED,
                 source='EPEX SPOT DE-LU day-ahead files 2024-2025: hourly products until delivery 2025-09-30'),
    AuctionRules('day_ahead', date(2025, 10, 1), date(2026, 1, 1), 15, **_DA,
                 status='15-minute products verified against EPEX 2025 files; ' + _ASSUMED,
                 source='EPEX SPOT DE-LU day-ahead files 2025: 15-minute products from delivery 2025-10-01'),
    AuctionRules('ida1', date(2024, 6, 14), date(2026, 1, 1), gate_local=time(15, 0), gate_day_offset=-1,
                 publication_local=time(15, 30), publication_day_offset=-1, delivery_from_local=time(0, 0), **_IDA,
                 status='15-minute products for the whole day verified against EPEX files 2024 (from 2024-06-14) and 2025; ' + _ASSUMED,
                 source='EPEX SPOT pan-European IDA1 DE-LU files 2024 (forecast warm-up only) and 2025'),
    AuctionRules('ida2', date(2024, 6, 14), date(2026, 1, 1), gate_local=time(22, 0), gate_day_offset=-1,
                 publication_local=time(22, 30), publication_day_offset=-1, delivery_from_local=time(0, 0), **_IDA,
                 status='15-minute products for the whole day verified against EPEX files 2024 (from 2024-06-14) and 2025; ' + _ASSUMED,
                 source='EPEX SPOT pan-European IDA2 DE-LU files 2024 (forecast warm-up only) and 2025'),
    AuctionRules('ida3', date(2024, 6, 14), date(2026, 1, 1), gate_local=time(10, 0), gate_day_offset=0,
                 publication_local=time(10, 30), publication_day_offset=0, delivery_from_local=time(12, 0), **_IDA,
                 status='15-minute products for 12:00-24:00 verified against EPEX files 2024 (from 2024-06-14) and 2025 (48 per day); ' + _ASSUMED,
                 source='EPEX SPOT pan-European IDA3 DE-LU files 2024 (forecast warm-up only) and 2025'),
]
MARKET_ORDER = ['fcr', 'afrr', 'day_ahead', 'ida1', 'ida2', 'ida3', 'idc']   # gate order; idc = continuous intraday


@dataclass(frozen=True)
class CapacityRules:
    """Reserve capacity auction. FCR: symmetric 4-h blocks, pay-as-cleared, EUR/MW per block.
    aFRR: positive and negative 4-h blocks, pay-as-bid, EUR/MW/h."""
    market: str
    effective_from: date
    effective_to: date | None
    block_hours: int
    gate_local: time
    gate_day_offset: int
    publication_local: time
    publication_day_offset: int
    price_basis: str                  # 'eur_per_mw_block' -> revenue = MW x price (no hour factor)
    direct_increment_mw: float        # exchange minimum/increment for direct participation
    full_activation_mhz: float        # FCR: full activation at this frequency deviation
    power_margin_factor: float        # LER: traded schedule +- reserved power x factor must fit the power limits
    energy_reserve_h: float           # LER: energy for this duration of full activation, each direction
    status: str
    source: str
    full_activation_time_s: float = 0.0   # aFRR: the requested setpoint reaches the full capacity after this time


CAPACITY_RULES = [
    CapacityRules('fcr', date(2024, 12, 1), date(2026, 1, 1), 4, time(8, 0), -1, time(8, 30), -1, 'eur_per_mw_block',
                  1.0, 200.0, 1.25, 0.25,
                  status=('gate D-1 08:00 and allocation D-1 08:30 verified for all 2190 round-1 tenders in LIST_OF_TENDERS 2025 '
                          'and all 186 round-1 tenders of December 2024 (forecast warm-up only); '
                          'price basis EUR/MW per block from RESULT_OVERVIEW; 1 MW increment, 200 mHz full activation, '
                          '1.25 power factor (applied to the traded schedule; auxiliary supply only needs physical headroom) '
                          'and 15-min energy reserve are assumptions to be checked against the 2025 PQ conditions'),
                  source='regelleistung.net FCR tender and result files 2025 and December 2024'),
    CapacityRules('afrr', date(2024, 12, 1), date(2026, 1, 1), 4, time(9, 0), -1, time(9, 30), -1, 'eur_per_mw_h',
                  1.0, 0.0, 1.0, 1.0,
                  status=('gate D-1 09:00 and allocation D-1 09:30 verified for all 4380 tenders in LIST_OF_TENDERS 2025 '
                          'and all 372 tenders of December 2024 (forecast warm-up only) (one round); pay-as-bid, prices in (EUR/MW)/h from RESULT_OVERVIEW; energy bids close 25 min before '
                          'delivery (LIST_OF_TENDERS energy 2025). 1 MW increment, power factor 1.0 and 1 h energy reserve per '
                          'direction (PQ with SOC management) are assumptions to be checked against the 2025 PQ conditions; '
                          'full activation time 300 s (harmonised aFRR FAT) is an assumption, the requested setpoint ramps '
                          'linearly to the awarded capacity within it'),
                  source='regelleistung.net aFRR capacity and energy tender and result files 2025 and December 2024',
                  full_activation_time_s=300.0),
]
AFRR_ENERGY_GATE_LEAD = '25min'   # verified: LIST_OF_TENDERS_ENERGY_MARKET_aFRR 2025


def capacity_rules(market: str, delivery_day: date) -> CapacityRules:
    for rules in CAPACITY_RULES:
        if rules.market == market and rules.effective_from <= delivery_day and (rules.effective_to is None or delivery_day < rules.effective_to):
            return rules
    raise LookupError(f'No verified {market} rules for delivery day {delivery_day}; add a rule version first')


def auction_rules(market: str, delivery_day: date) -> AuctionRules:
    for rules in AUCTION_RULES:
        if rules.market == market and rules.effective_from <= delivery_day and (rules.effective_to is None or delivery_day < rules.effective_to):
            return rules
    raise LookupError(f'No verified {market} rules for delivery day {delivery_day}; add a rule version first')


def day_ahead_rules(delivery_day: date) -> AuctionRules:
    return auction_rules('day_ahead', delivery_day)

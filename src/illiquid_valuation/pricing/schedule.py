"""Coupon schedule generation and business-day adjustment.

Schedules are generated *backward from maturity* (market standard for
bonds): every date is computed directly from the maturity anchor, never by
iterating, so month-end drift (31 -> 30 -> 28 -> 28 ...) cannot happen.
An irregular period, if any, is a short first stub.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, timedelta

VALID_FREQUENCIES = (1, 2, 4, 12)


def add_months(d: date, months: int, eom: bool = False) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    last = calendar.monthrange(year, month)[1]
    if eom and d.day == calendar.monthrange(d.year, d.month)[1]:
        return date(year, month, last)
    return date(year, month, min(d.day, last))


@dataclass(frozen=True)
class CouponPeriod:
    accrual_start: date
    accrual_end: date
    ref_start: date  # notional start for a short first stub
    ref_end: date

    @property
    def is_regular(self) -> bool:
        return self.accrual_start == self.ref_start


def generate_schedule(
    issue: date, maturity: date, frequency: int, eom: bool = True
) -> tuple[CouponPeriod, ...]:
    if frequency not in VALID_FREQUENCIES:
        raise ValueError(f"frequency must be one of {VALID_FREQUENCIES}, got {frequency}")
    if maturity <= issue:
        raise ValueError(f"maturity {maturity} must be after issue {issue}")
    step = 12 // frequency
    use_eom = eom and maturity.day == calendar.monthrange(maturity.year, maturity.month)[1]

    ends: list[date] = [maturity]
    k = 1
    while True:
        d = add_months(maturity, -k * step, use_eom)
        if d <= issue:
            break
        ends.append(d)
        k += 1
    ends.reverse()  # ascending coupon end dates

    periods: list[CouponPeriod] = []
    prev = issue
    for i, end in enumerate(ends):
        if i == 0:
            # Notional period for a (possible) short stub: one tenor back from
            # the first coupon date, EOM-rolled if that date is a month-end
            # (ICMA / QuantLib FixedRateLeg convention).
            regular = add_months(maturity, -len(ends) * step, use_eom) == prev
            ref_start = prev if regular else add_months(end, -step, eom)
        else:
            ref_start = prev
        periods.append(CouponPeriod(prev, end, ref_start, end))
        prev = end
    return tuple(periods)


class BusinessCalendar:
    """Weekend + explicit holiday list calendar (pluggable, e.g. NSE/RBI holidays)."""

    def __init__(self, holidays: frozenset[date] | set[date] = frozenset(), weekend=(5, 6)):
        self.holidays = frozenset(holidays)
        self.weekend = tuple(weekend)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def adjust(self, d: date, convention: str = "MODIFIED_FOLLOWING") -> date:
        convention = convention.upper()
        if convention == "UNADJUSTED" or self.is_business_day(d):
            return d
        if convention in ("FOLLOWING", "MODIFIED_FOLLOWING"):
            nd = d
            while not self.is_business_day(nd):
                nd += timedelta(days=1)
            if convention == "MODIFIED_FOLLOWING" and nd.month != d.month:
                return self.adjust(d, "PRECEDING")
            return nd
        if convention == "PRECEDING":
            nd = d
            while not self.is_business_day(nd):
                nd -= timedelta(days=1)
            return nd
        raise ValueError(f"Unknown business-day convention {convention}")


WEEKEND_ONLY = BusinessCalendar()

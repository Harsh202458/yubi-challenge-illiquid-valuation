"""Day-count conventions.

Each convention is a small stateless object registered by name so new
conventions can be added without touching pricing code (open/closed).
`ref_start` / `ref_end` describe the (possibly notional) coupon period and
are only used by ACT/ACT ICMA, mirroring the ICMA Rule 251 definition.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from typing import Callable

_REGISTRY: dict[str, "DayCount"] = {}


@dataclass(frozen=True)
class DayCount:
    name: str
    _fn: Callable[[date, date, date | None, date | None], float]

    def year_fraction(
        self,
        d1: date,
        d2: date,
        ref_start: date | None = None,
        ref_end: date | None = None,
    ) -> float:
        # Formulas are applied as-is for reversed dates (30/360 is NOT
        # antisymmetric: yf(31-Jan, 1-Jan) != -yf(1-Jan, 31-Jan)); this
        # matches ISDA/QuantLib behaviour.
        if d1 == d2:
            return 0.0
        return self._fn(d1, d2, ref_start, ref_end)


def register(*names: str):
    def deco(fn):
        dc = DayCount(names[0], fn)
        for n in names:
            _REGISTRY[n.upper()] = dc
        return fn

    return deco


def get_day_count(name: str) -> DayCount:
    try:
        return _REGISTRY[name.strip().upper()]
    except KeyError as exc:
        raise ValueError(
            f"Unknown day count '{name}'. Supported: {sorted({d.name for d in _REGISTRY.values()})}"
        ) from exc


def supported_day_counts() -> list[str]:
    return sorted({d.name for d in _REGISTRY.values()})


@register("ACT/365F", "ACT/365", "ACT/365 FIXED")
def _act365f(d1, d2, rs, re):
    return (d2 - d1).days / 365.0


@register("ACT/360")
def _act360(d1, d2, rs, re):
    return (d2 - d1).days / 360.0


@register("30/360", "30/360 US", "30/360 BOND BASIS")
def _thirty360_bond_basis(d1, d2, rs, re):
    # ISDA 2006 4.16(f): D1=31 -> 30; D2=31 -> 30 only if D1 (adjusted) is 30.
    dd1, dd2 = min(d1.day, 30), d2.day
    if dd2 == 31 and dd1 == 30:
        dd2 = 30
    return (360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)) / 360.0


@register("30E/360", "30/360 EUROBOND")
def _thirty360_european(d1, d2, rs, re):
    dd1, dd2 = min(d1.day, 30), min(d2.day, 30)
    return (360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)) / 360.0


@register("ACT/ACT ICMA", "ACT/ACT ISMA", "ACT/ACT")
def _act_act_icma(d1, d2, rs, re):
    if rs is None or re is None:
        raise ValueError("ACT/ACT ICMA requires the reference (coupon) period")
    ref_days = (re - rs).days
    if ref_days <= 0:
        raise ValueError("Invalid reference period")
    # Frequency implied by the reference period length (as ICMA / QuantLib).
    months = round(12 * ref_days / 365.0)
    if months <= 0:
        raise ValueError("Reference period shorter than one month")
    if d1 < rs or d2 > re:
        # The engine only generates short stubs, so every accrual span lies
        # inside its (notional) reference period. Fail loudly otherwise.
        raise ValueError(f"ICMA span {d1}..{d2} outside reference period {rs}..{re}")
    return (months / 12.0) * (d2 - d1).days / ref_days


def is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]

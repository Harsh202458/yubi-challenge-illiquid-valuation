"""Fixed-rate bond analytics.

Conventions (documented, tested against QuantLib):
  * Coupon amount  = face * coupon * yf(accrual_start, accrual_end, ref)
  * Accrued        = face * coupon * yf(accrual_start, settle, ref)
  * Yield discount = periodic compounding (1 + y/f)^-n where the exponent is
    built stepwise from settlement through each coupon date, and the first
    stub is yf(start, end) - yf(start, settle) (QuantLib-identical for 30/360).
  * Discounting uses *unadjusted* accrual dates (street yield convention);
    payment dates are business-day adjusted for cash-flow reporting only.
  * A cash flow falling ON the settlement date belongs to the seller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from functools import cached_property

import numpy as np
from scipy.optimize import brentq

from .daycount import get_day_count
from .schedule import WEEKEND_ONLY, BusinessCalendar, CouponPeriod, generate_schedule


@dataclass(frozen=True)
class Cashflows:
    """Cash flows strictly after a settlement date, ready for discounting."""

    dates: tuple[date, ...]
    amounts: np.ndarray  # per `face`
    periods: np.ndarray  # cumulative compounding exponent n_k (in coupon periods)
    years: np.ndarray  # ACT/365F year fractions from settlement (curve time)
    accrued: float


@dataclass(frozen=True)
class FixedRateBond:
    isin: str
    coupon: float  # annual rate, decimal (0.0825 = 8.25%)
    frequency: int
    day_count: str
    issue_date: date
    maturity_date: date
    face: float = 100.0
    eom: bool = True
    calendar: BusinessCalendar = field(default=WEEKEND_ONLY, compare=False, repr=False)

    def __post_init__(self):
        if not (0.0 <= self.coupon < 1.0):
            raise ValueError(f"{self.isin}: coupon {self.coupon} outside [0, 1)")
        if self.face <= 0:
            raise ValueError(f"{self.isin}: face must be positive")
        get_day_count(self.day_count)  # validates name
        _ = self.periods  # validates schedule eagerly

    @cached_property
    def dc(self):
        return get_day_count(self.day_count)

    @cached_property
    def periods(self) -> tuple[CouponPeriod, ...]:
        return generate_schedule(self.issue_date, self.maturity_date, self.frequency, self.eom)

    @cached_property
    def _ends(self) -> np.ndarray:
        return np.array([p.accrual_end.toordinal() for p in self.periods])

    @cached_property
    def coupon_amounts(self) -> np.ndarray:
        return np.array(
            [
                self.face
                * self.coupon
                * self.dc.year_fraction(p.accrual_start, p.accrual_end, p.ref_start, p.ref_end)
                for p in self.periods
            ]
        )

    def payment_dates(self) -> list[date]:
        return [self.calendar.adjust(p.accrual_end) for p in self.periods]

    def _first_live(self, settle: date) -> int:
        if settle >= self.maturity_date:
            raise ValueError(f"{self.isin}: settlement {settle} on/after maturity {self.maturity_date}")
        if settle < self.issue_date:
            raise ValueError(f"{self.isin}: settlement {settle} before issue {self.issue_date}")
        # first period whose end is strictly after settlement
        return int(np.searchsorted(self._ends, settle.toordinal(), side="right"))

    def accrued(self, settle: date) -> float:
        p = self.periods[self._first_live(settle)]
        return self.face * self.coupon * self.dc.year_fraction(
            p.accrual_start, settle, p.ref_start, p.ref_end
        )

    def cashflows(self, settle: date) -> Cashflows:
        i0 = self._first_live(settle)
        live = self.periods[i0:]
        f = self.frequency
        steps = np.empty(len(live))
        p0 = live[0]
        steps[0] = (
            self.dc.year_fraction(p0.accrual_start, p0.accrual_end, p0.ref_start, p0.ref_end)
            - self.dc.year_fraction(p0.accrual_start, settle, p0.ref_start, p0.ref_end)
        ) * f
        for k, p in enumerate(live[1:], start=1):
            steps[k] = self.dc.year_fraction(p.accrual_start, p.accrual_end, p.ref_start, p.ref_end) * f
        amounts = self.coupon_amounts[i0:].copy()
        amounts[-1] += self.face
        dates = tuple(p.accrual_end for p in live)
        years = np.array([(d - settle).days / 365.0 for d in dates])
        acc = self.face * self.coupon * self.dc.year_fraction(
            p0.accrual_start, settle, p0.ref_start, p0.ref_end
        )
        return Cashflows(dates, amounts, np.cumsum(steps), years, acc)

    # ---- yield analytics -------------------------------------------------
    def dirty_price(self, ytm: float, settle: date) -> float:
        cf = self.cashflows(settle)
        return float(np.sum(cf.amounts * (1.0 + ytm / self.frequency) ** (-cf.periods)))

    def clean_price(self, ytm: float, settle: date) -> float:
        cf = self.cashflows(settle)
        dirty = np.sum(cf.amounts * (1.0 + ytm / self.frequency) ** (-cf.periods))
        return float(dirty - cf.accrued)

    def yield_from_clean(self, clean: float, settle: date, tol: float = 1e-13) -> float:
        """Unique YTM via Brent on a guaranteed bracket.

        Price is strictly decreasing and convex in y on (-f, inf), so a sign
        change bracket always exists for any positive price; Newton is avoided
        because it diverges for deep-discount / near-maturity bonds.
        """
        if not np.isfinite(clean) or clean <= 0:
            raise ValueError(f"{self.isin}: clean price must be positive and finite, got {clean}")
        cf = self.cashflows(settle)
        if cf.periods[-1] <= 1e-12:
            # e.g. 30/360 settling 30-Jan for a 31-Jan maturity: zero day-count
            # time to every cash flow, price is yield-insensitive -> undefined.
            raise ValueError(f"{self.isin}: yield undefined (zero day-count time to cash flows)")
        target = clean + cf.accrued
        f = self.frequency

        def g(y):
            return np.sum(cf.amounts * (1.0 + y / f) ** (-cf.periods)) - target

        # Bracket grows outward from a safe interval. A fixed deep-negative
        # lower bound (e.g. -0.95f) overflows (1+y/f)^-n for long monthly
        # bonds and yields 0*inf = NaN on zero-coupon rows.
        lo, hi = -0.5, 1.0
        while g(hi) > 0:
            hi *= 2.0
            if hi > 1e4:
                raise ValueError(f"{self.isin}: no yield found for price {clean}")
        while g(lo) < 0:
            lo = (lo - f) / 2.0  # halve the distance to the -f singularity
            if lo + f < 1e-9:
                raise ValueError(f"{self.isin}: no yield found for price {clean}")
        return float(brentq(g, lo, hi, xtol=tol, rtol=4 * np.finfo(float).eps, maxiter=500))

    def risk(self, ytm: float, settle: date) -> dict[str, float]:
        """Analytic Macaulay/modified duration and convexity (in years)."""
        cf = self.cashflows(settle)
        f = self.frequency
        base = 1.0 + ytm / f
        pv = cf.amounts * base ** (-cf.periods)
        p = pv.sum()
        mac = float(np.sum(pv * cf.periods) / p / f)
        mod = mac / base
        conv = float(np.sum(cf.amounts * cf.periods * (cf.periods + 1) * base ** (-cf.periods - 2)) / p / f**2)
        return {"dirty": float(p), "macaulay": mac, "modified": mod, "convexity": conv}

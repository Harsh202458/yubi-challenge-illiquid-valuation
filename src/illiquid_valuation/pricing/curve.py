"""Risk-free zero curve and vectorised Z-spread <-> price conversion.

The valuation model works in Z-spread space (spreads are comparable across
coupons/maturities; prices are not). These routines convert large batches
of bonds between the two spaces in one NumPy pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from .bond import FixedRateBond


@dataclass(frozen=True)
class ZeroCurve:
    """Continuously-compounded zero rates, linear in rate, flat extrapolation."""

    tenors: np.ndarray  # years, strictly increasing
    rates: np.ndarray  # decimal

    def __post_init__(self):
        t = np.asarray(self.tenors, float)
        r = np.asarray(self.rates, float)
        if t.ndim != 1 or t.shape != r.shape or len(t) < 2:
            raise ValueError("curve needs >=2 matching tenor/rate points")
        if np.any(np.diff(t) <= 0):
            raise ValueError("curve tenors must be strictly increasing")
        if not np.all(np.isfinite(r)):
            raise ValueError("curve rates must be finite")
        object.__setattr__(self, "tenors", t)
        object.__setattr__(self, "rates", r)

    def zero(self, t: np.ndarray) -> np.ndarray:
        return np.interp(t, self.tenors, self.rates)

    def discount(self, t: np.ndarray) -> np.ndarray:
        return np.exp(-self.zero(t) * t)


def nss_zero(t: np.ndarray, b0, b1, b2, b3, tau1, tau2) -> np.ndarray:
    """Nelson-Siegel-Svensson zero rate (used by the synthetic market)."""
    t = np.maximum(np.asarray(t, float), 1e-6)
    x1, x2 = t / tau1, t / tau2
    f1 = (1 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
    return b0 + b1 * f1 + b2 * f2 + b3 * f3


@dataclass(frozen=True)
class CashflowMatrix:
    """Padded (n_bonds x max_cf) matrices for batch discounting."""

    years: np.ndarray
    amounts: np.ndarray  # zero where padded
    accrued: np.ndarray

    @classmethod
    def build(cls, bonds: Sequence[FixedRateBond], settles: Sequence[date] | date) -> "CashflowMatrix":
        if isinstance(settles, date):
            settles = [settles] * len(bonds)
        cfs = [b.cashflows(s) for b, s in zip(bonds, settles)]
        width = max((len(c.amounts) for c in cfs), default=1)
        n = len(cfs)
        years = np.zeros((n, width))
        amts = np.zeros((n, width))
        for i, c in enumerate(cfs):
            k = len(c.amounts)
            years[i, :k] = c.years
            amts[i, :k] = c.amounts
        return cls(years, amts, np.array([c.accrued for c in cfs]))

    def base_discount(self, curves: Sequence[ZeroCurve] | ZeroCurve) -> np.ndarray:
        if isinstance(curves, ZeroCurve):
            return curves.discount(self.years)
        return np.vstack([c.discount(y) for c, y in zip(curves, self.years)])

    def dirty_from_spread(self, base_df: np.ndarray, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, float).reshape(-1, 1)
        return np.sum(self.amounts * base_df * np.exp(-z * self.years), axis=1)

    def clean_from_spread(self, base_df: np.ndarray, z: np.ndarray) -> np.ndarray:
        return self.dirty_from_spread(base_df, z) - self.accrued

    def spread_from_clean(
        self, base_df: np.ndarray, clean: np.ndarray, tol: float = 1e-12, max_iter: int = 60
    ) -> np.ndarray:
        """Batch Newton solve for Z-spread.

        P(z) is strictly decreasing and convex, so after the first step every
        Newton iterate approaches the root monotonically from the left: global
        convergence without bracketing, for all bonds simultaneously.
        """
        target = np.asarray(clean, float) + self.accrued
        if np.any(~np.isfinite(target)) or np.any(target <= 0):
            raise ValueError("prices must be positive and finite")
        z = np.zeros(len(target))
        pv0 = self.amounts * base_df
        for _ in range(max_iter):
            e = np.exp(-z[:, None] * self.years)
            p = np.sum(pv0 * e, axis=1)
            dp = -np.sum(pv0 * e * self.years, axis=1)
            step = (p - target) / np.minimum(dp, -1e-12)
            z = z - step
            if np.max(np.abs(step)) < tol:
                break
        return z

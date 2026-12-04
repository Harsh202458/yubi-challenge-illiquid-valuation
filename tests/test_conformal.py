"""Finite-sample guarantees of the uncertainty layer."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from illiquid_valuation.model.conformal import AdaptiveConformal, conformal_quantile


def test_quantile_uses_ceil_n_plus_1_order_statistic():
    s = np.arange(1, 20, dtype=float)  # n = 19
    # k = ceil(20 * 0.9) = 18 -> 18th smallest = 18 (np.quantile would give 17.2)
    assert conformal_quantile(s, 0.10) == 18.0
    assert conformal_quantile(s, 0.05) == 19.0
    assert conformal_quantile(s[:5], 0.10) == float("inf")  # n too small: honest infinity
    assert conformal_quantile(np.array([]), 0.1) == float("inf")


@given(st.lists(st.floats(0, 1e6), min_size=1, max_size=300), st.floats(0.01, 0.5), st.floats(0.01, 0.5))
def test_quantile_monotone_in_alpha(s, a1, a2):
    lo, hi = sorted((a1, a2))
    assert conformal_quantile(np.array(s), lo) >= conformal_quantile(np.array(s), hi)


@pytest.mark.parametrize("dist", ["normal", "t2", "lognormal"])
def test_marginal_coverage_on_exchangeable_data(dist):
    """Monte-Carlo check of P(y in PI) >= 1 - alpha (heavy tails included)."""
    rng = np.random.default_rng(0)
    alpha, n_cal, hits = 0.1, 200, []
    draw = {"normal": rng.standard_normal, "t2": lambda n: rng.standard_t(2, n),
            "lognormal": lambda n: rng.lognormal(0, 1, n)}[dist]
    for _ in range(2000):
        cal, test = np.abs(draw(n_cal)), np.abs(draw(1))
        hits.append(test[0] <= conformal_quantile(cal, alpha))
    cov = np.mean(hits)
    # E[cov] in [0.9, 0.9 + 1/(n+1)]; 3-sigma Monte-Carlo band
    assert 0.9 - 3 * np.sqrt(0.09 / 2000) <= cov <= 0.905 + 3 * np.sqrt(0.09 / 2000)


def test_aci_recovers_coverage_after_distribution_shift():
    rng = np.random.default_rng(1)
    aci = AdaptiveConformal([0], alpha=0.1, gamma=0.02, buffer_size=300)
    static = AdaptiveConformal([0], alpha=0.1, adaptive=False, buffer_size=300)
    cal = np.abs(rng.standard_normal(300))
    aci.calibrate(np.zeros(300, int), cal)
    static.calibrate(np.zeros(300, int), cal)
    miss_a, miss_s = [], []
    for t in range(400):
        scale = 1.0 if t < 100 else 2.5  # regime shift: errors 2.5x larger
        s = np.abs(rng.standard_normal(20)) * scale
        qa, qs = aci.quantile(0), static.quantile(0)
        m = s > qa
        if t >= 200:
            miss_a.append(m.mean())
            miss_s.append((s > qs).mean())
        aci.update(np.zeros(20, int), s, m)
    assert np.mean(miss_s) > 0.4  # static intervals collapse
    assert abs(np.mean(miss_a) - 0.1) < 0.03  # ACI restores ~10% miss rate


def test_mondrian_bucket_falls_back_to_pooled_when_sparse():
    c = AdaptiveConformal([0, 1], alpha=0.1, min_bucket=40)
    c.calibrate(np.zeros(500, int), np.ones(500))
    c.calibrate(np.ones(5, int), np.full(5, 100.0))
    assert np.isfinite(c.quantile(1))  # sparse bucket uses pooled scores

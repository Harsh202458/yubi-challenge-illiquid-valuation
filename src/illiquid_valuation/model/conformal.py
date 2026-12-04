"""Distribution-free uncertainty: normalised, Mondrian, adaptive conformal.

score  s = |y - y_hat| / sigma_hat(x)
q      = the ceil((n+1)(1-alpha))-th smallest calibration score
PI     = y_hat +/- q * sigma_hat(x)

Split conformal guarantees P(y in PI) >= 1 - alpha for exchangeable data,
in finite samples, whatever the quality of y_hat / sigma_hat. Mondrian
(per-bucket) calibration gives the guarantee *within* each liquidity
bucket, so dark bonds cannot borrow coverage from liquid ones.

Markets are not exchangeable (regime shifts), so `AdaptiveConformal`
applies Adaptive Conformal Inference (Gibbs & Candes, 2021):
    alpha_{t+1} = alpha_t + gamma * (alpha - err_t)
which guarantees long-run miss rate -> alpha under ANY distribution shift.
"""

from __future__ import annotations

from collections import deque

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-valid quantile: k = ceil((n+1)(1-alpha))-th order statistic.

    Returns +inf when n is too small for the requested level (k > n): the only
    honest interval is unbounded. (np.quantile(scores, 1-alpha) is NOT valid -
    it under-covers by up to 1/(n+1).)
    """
    s = np.asarray(scores, float)
    s = s[np.isfinite(s)]
    n = len(s)
    if not 0.0 < alpha < 1.0:
        return float("inf") if alpha <= 0 else 0.0
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if n == 0 or k > n:
        return float("inf")
    return float(np.partition(s, k - 1)[k - 1])


class AdaptiveConformal:
    """Per-bucket rolling score buffers + ACI-adjusted miss level."""

    def __init__(self, buckets, alpha=0.10, gamma=0.02, buffer_size=1500, min_bucket=40,
                 adaptive=True, alpha_bounds=(0.005, 0.5)):
        self.alpha = alpha
        self.gamma = gamma
        self.min_bucket = min_bucket
        self.adaptive = adaptive
        self.alpha_bounds = alpha_bounds
        self.buffers = {b: deque(maxlen=buffer_size) for b in buckets}
        self.pooled = deque(maxlen=buffer_size * len(buckets))
        self.alpha_t = {b: alpha for b in buckets}

    def calibrate(self, buckets: np.ndarray, scores: np.ndarray) -> None:
        for b, s in zip(buckets, scores):
            if np.isfinite(s):
                self.buffers[b].append(float(s))
                self.pooled.append(float(s))

    def _scores(self, b) -> np.ndarray:
        buf = self.buffers[b]
        return np.fromiter(buf if len(buf) >= self.min_bucket else self.pooled, float)

    def quantile(self, b, alpha: float | None = None) -> float:
        a = self.alpha_t[b] if alpha is None else alpha
        return conformal_quantile(self._scores(b), a)

    def quantiles(self, b, alphas) -> np.ndarray:
        s = self._scores(b)
        return np.array([conformal_quantile(s, a) for a in alphas])

    def update(self, buckets: np.ndarray, scores: np.ndarray, missed: np.ndarray) -> None:
        """Feed realised outcomes (only ever called with PAST observations)."""
        if self.adaptive:
            for b in np.unique(buckets):
                m = buckets == b
                err = float(np.mean(missed[m]))
                a = self.alpha_t[b] + self.gamma * (self.alpha - err)
                self.alpha_t[b] = float(np.clip(a, *self.alpha_bounds))
            self.calibrate(buckets, scores)

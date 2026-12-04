"""Point-in-time valuation engine for illiquid bonds.

Strict information set: the estimate for day t uses ONLY trades dated < t
(and the curve of day t, which is observable at the open). This is enforced
structurally (the trade window is sliced by day index) and verified by a
perturbation test (changing future trades never changes past marks).

Point estimate in Z-spread space (bps), three shrinkage layers:

  1. Structural cross-section  s ~ rating (ordinal + penalised level)
                                   + sector (penalised) + sqrt(T) x rating
     fitted daily by recency/size-weighted Huber-IRLS ridge regression on the
     trailing window: robust to fat-finger prints, and unseen ratings/sectors
     fall back smoothly to the ordinal trend (ridge prior), never crash.
  2. Issuer effect    = shrunken weighted mean of issuer residuals
                        (empirical-Bayes: n_eff / (n_eff + k)).
  3. Bond effect      = shrunken, slower-decaying mean of own residuals.

A bond that never traded gets layer 1 (+2 if its issuer trades) and an
honestly wider interval through its liquidity bucket.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..data.schema import RATINGS, MarketData
from ..pricing import CashflowMatrix
from .conformal import AdaptiveConformal

BUCKETS = ("fresh", "stale", "dark")
NEVER = 10_000


@dataclass(frozen=True)
class EngineConfig:
    lookback_days: int = 40
    half_life_struct: float = 8.0
    half_life_bond: float = 20.0
    k_issuer: float = 1.5
    k_bond: float = 0.75
    ridge_level: float = 4.0
    ridge_linear: float = 1e-3
    huber_c: float = 1.5
    reject_k: float = 8.0
    irls_iter: int = 12
    irls_tol_bps: float = 1e-3
    size_cap_cr: float = 25.0
    fresh_days: int = 5
    stale_days: int = 60
    alpha: float = 0.10
    aci_gamma: float = 0.02
    buffer_size: int = 1500
    warmup_frac: float = 0.08
    sigma_frac: float = 0.30
    calib_frac: float = 0.15
    seed: int = 0


class ValuationEngine:
    def __init__(self, market: MarketData, cfg: EngineConfig | None = None):
        self.m = market
        self.cfg = cfg or EngineConfig()
        self._xs_cache: dict[int, dict] = {}
        self.dates = market.dates
        if len(self.dates) < 40:
            raise ValueError("need at least 40 curve dates for warm-up, sigma fit and calibration")
        self._prepare()

    # ------------------------------------------------------------------ setup
    def _prepare(self):
        b = self.m.bonds
        self.nb = len(b)
        self.isin = b["isin"].to_numpy()
        self.rating = b["rating_idx"].to_numpy(float)
        sectors = sorted(b["sector"].unique())
        self.sector_names = sectors
        self.sector = b["sector"].map({s: i for i, s in enumerate(sectors)}).to_numpy()
        issuers = sorted(b["issuer"].unique())
        self.issuer = b["issuer"].map({s: i for i, s in enumerate(issuers)}).to_numpy()
        self.n_issuers = len(issuers)
        self.maturity = b["maturity_date"].to_numpy("datetime64[D]")
        self.issue = b["issue_date"].to_numpy("datetime64[D]")
        self.day64 = np.array(self.dates, dtype="datetime64[D]")
        pos = {d: i for i, d in enumerate(self.dates)}

        tr = self.m.trades
        bix = pd.Series(np.arange(self.nb), index=self.isin)
        self.t_bond = bix.loc[tr["isin"]].to_numpy()
        self.t_day = tr["trade_date"].map(pos).to_numpy()
        self.t_size = tr["size_cr"].to_numpy(float)
        self.t_spread = np.empty(len(tr))
        for d, idx in pd.Series(np.arange(len(tr))).groupby(self.t_day):
            idx = idx.to_numpy()
            settle = self.dates[d].date()
            mat = CashflowMatrix.build([self.m.instruments[k] for k in self.t_bond[idx]], settle)
            base = mat.base_discount(self.m.curves[self.dates[d]])
            self.t_spread[idx] = mat.spread_from_clean(base, tr["clean_price"].to_numpy()[idx]) * 1e4
        order = np.argsort(self.t_day, kind="stable")
        for name in ("t_bond", "t_day", "t_size", "t_spread"):
            setattr(self, name, getattr(self, name)[order])
        self.day_start = np.searchsorted(self.t_day, np.arange(len(self.dates) + 1))

    def _rem_years(self, day_idx) -> np.ndarray:
        d = self.day64[day_idx] if day_idx < len(self.dates) else self.day64[-1] + np.timedelta64(1, 'D')
        return (self.maturity - d).astype(float) / 365.0

    def _design(self, bonds: np.ndarray, rem: np.ndarray) -> np.ndarray:
        r = self.rating[bonds]
        st = np.sqrt(np.clip(rem, 0, None))
        n = len(bonds)
        X = np.zeros((n, 5 + len(RATINGS) + len(self.sector_names)))
        X[:, 0] = 1.0
        X[:, 1] = r
        X[:, 2] = r**2
        X[:, 3] = st
        X[:, 4] = st * r
        X[np.arange(n), 5 + r.astype(int)] = 1.0
        X[np.arange(n), 5 + len(RATINGS) + self.sector[bonds]] = 1.0
        return X

    def _penalty(self, p: int) -> np.ndarray:
        lam = np.full(p, self.cfg.ridge_level)
        lam[0] = 0.0
        lam[1:5] = self.cfg.ridge_linear
        return np.diag(lam)

    # ------------------------------------------------------------- estimation
    def estimate(self, t: int) -> dict[str, np.ndarray]:
        """Marks for all bonds at day index t using trades from days < t.

        t == len(dates) gives end-of-data marks (uses every trade).
        The robust cross-section (the expensive part) does not depend on the
        shrinkage hyper-parameters, so it is cached per day: tuning re-runs
        only the cheap issuer/bond layers.
        """
        c = self.cfg
        xs = self._xs_cache.get(t)
        if xs is None:
            xs = self._xs_cache[t] = self._cross_section(t)
        tb, age, size_w, wr, h, r = xs["tb"], xs["age"], xs["size_w"], xs["wr"], xs["h"], xs["r"]
        struct = xs["struct"]

        # issuer layer (empirical-Bayes shrinkage)
        iss_t = self.issuer[tb]
        n_i = np.bincount(iss_t, wr, self.n_issuers)
        e_i = np.bincount(iss_t, wr * r, self.n_issuers) / (n_i + c.k_issuer)
        # bond layer on residual after issuer, own recency decay
        rb = r - e_i[iss_t]
        wb = 0.5 ** (age / c.half_life_bond) * size_w * h
        n_b = np.bincount(tb, wb, self.nb)
        e_b = np.bincount(tb, wb * rb, self.nb) / (n_b + c.k_bond)
        return {
            "alive": xs["alive"],
            "point": struct + e_i[self.issuer] + e_b,
            "struct": struct,
            "issuer_adj": e_i[self.issuer],
            "bond_adj": e_b,
            "days_since": xs["days_since"],
            "bucket": xs["bucket"],
            "noise_scale": np.full(self.nb, xs["mad"]),
            "n_bond": n_b,
            "n_issuer": n_i[self.issuer],
            "rem": xs["rem"],
        }

    def _cross_section(self, t: int) -> dict:
        c = self.cfg
        lo = self.day_start[max(0, t - c.lookback_days)]
        hi = self.day_start[t]
        tb, td, ts, sz = (self.t_bond[lo:hi], self.t_day[lo:hi],
                          self.t_spread[lo:hi], self.t_size[lo:hi])
        rem_now = self._rem_years(t)
        cur = min(t, len(self.dates) - 1)
        alive = (self.issue <= self.day64[cur]) & (self.maturity > self.day64[cur])
        Xb = self._design(np.arange(self.nb), rem_now)

        age = (t - td).astype(float)
        size_w = np.sqrt(np.minimum(sz, c.size_cap_cr) / c.size_cap_cr)
        w = 0.5 ** (age / c.half_life_struct) * size_w
        if len(tb) < 15 or w.sum() < 1.0:
            raise ValueError(f"day {t}: too few recent trades ({len(tb)}) to fit the cross-section")

        trade_rem = (self.maturity[tb] - self.day64[td]).astype(float) / 365.0
        Xt = self._design(tb, trade_rem)
        P = self._penalty(Xt.shape[1])
        # Robust start: screen gross errors against rating x tenor medians so
        # the first weighted fit is never dragged by a fat-finger print (an
        # unweighted first pass sends IRLS to a different fixed point).
        cell = self.rating[tb].astype(int) * 10 + np.digitize(trade_rem, [3.0, 7.0])
        r0 = ts - pd.Series(ts).groupby(cell).transform("median").to_numpy()
        mad0 = np.median(np.abs(r0)) * 1.4826 + 1e-9
        h = (np.abs(r0) <= 2 * c.reject_k * mad0).astype(float)
        beta = np.zeros(Xt.shape[1])
        for _ in range(c.irls_iter):  # Huber IRLS + hard rejection of gross errors
            W = w * h
            new = np.linalg.solve(Xt.T @ (Xt * W[:, None]) + P, Xt.T @ (W * ts))
            r = ts - Xt @ new
            mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-9
            h = np.minimum(1.0, c.huber_c * mad / np.maximum(np.abs(r), 1e-12))
            # Huber only *bounds* influence; a fat-finger print still leaks
            # c*MAD*w into every layer. A continuous taper (not a hard cut, so
            # tiny MAD changes cannot flip trades) zeroes weight by reject_k*MAD.
            h *= np.clip((c.reject_k * mad - np.abs(r)) / (0.5 * c.reject_k * mad), 0.0, 1.0)
            done = np.max(np.abs(new - beta)) < c.irls_tol_bps
            beta = new
            if done:
                break
        last = np.full(self.nb, -NEVER)
        hist = self.t_day[: hi]
        if len(hist):
            np.maximum.at(last, self.t_bond[: hi], hist)
        days_since = np.where(last < 0, NEVER, t - last)
        bucket = np.where(days_since <= c.fresh_days, 0, np.where(days_since <= c.stale_days, 1, 2))

        return {
            "tb": tb, "age": age, "size_w": size_w, "h": h, "wr": w * h, "r": r,
            "struct": Xb @ beta, "mad": mad, "alive": alive, "rem": rem_now,
            "days_since": days_since, "bucket": bucket,
        }

    def _sigma_features(self, e: dict) -> np.ndarray:
        return np.column_stack([
            np.log1p(np.minimum(e["days_since"], 400)), e["n_bond"], e["n_issuer"],
            self.rating, np.sqrt(np.clip(e["rem"], 0, None)), e["noise_scale"], e["bucket"],
        ])

    def _trades_on(self, t: int):
        s, f = self.day_start[t], self.day_start[t + 1]
        return self.t_bond[s:f], self.t_spread[s:f]

    # ----------------------------------------------------------------- tuning
    TUNING_GRID = {
        "k_bond": (0.01, 0.05, 0.2),
        "half_life_bond": (2.0, 4.0, 10.0),
        "k_issuer": (0.5, 1.5),
    }

    def tune(self, days: range) -> dict:
        """Grid-search shrinkage hyper-parameters on PAST days only.

        Objective: MAE of the day-t mark vs trades printed on day t (observable;
        ground truth is never used). Runs strictly before the calibration
        window, so conformal validity on later windows is untouched.
        """
        from dataclasses import replace
        from itertools import product

        base = self.cfg
        keys = list(self.TUNING_GRID)
        best, scores = None, []
        for vals in product(*self.TUNING_GRID.values()):
            self.cfg = replace(base, **dict(zip(keys, vals)))
            err = []
            for t in days:
                tb, ts = self._trades_on(t)
                if len(tb):
                    err.append(np.abs(ts - self.estimate(t)["point"][tb]))
            mae = float(np.mean(np.concatenate(err)))
            scores.append({**dict(zip(keys, vals)), "mae_bps": round(mae, 3)})
            if best is None or mae < best[0]:
                best = (mae, self.cfg)
        self.cfg = best[1]
        return {"chosen": {k: getattr(self.cfg, k) for k in keys}, "grid": scores}

    # -------------------------------------------------------------- backtest
    def run(self, tune: bool = True) -> "RunResult":
        c = self.cfg
        n = len(self.dates)
        warm = max(c.lookback_days // 2, int(n * c.warmup_frac))
        sig_end = warm + int(n * c.sigma_frac)
        cal_end = sig_end + int(n * c.calib_frac)
        if cal_end >= n - 5:
            raise ValueError("not enough dates for a test window")
        self.tuning = self.tune(range(warm, sig_end)) if tune else None
        c = self.cfg

        est = {t: self.estimate(t) for t in range(warm, n)}

        # 1) fit the scale model sigma_hat(x) on [warm, sig_end)
        Xs, ys = [], []
        for t in range(warm, sig_end):
            tb, ts = self._trades_on(t)
            if len(tb):
                Xs.append(self._sigma_features(est[t])[tb])
                ys.append(np.log1p(np.abs(ts - est[t]["point"][tb])))
        self.sigma_model = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=False, random_state=c.seed,
        ).fit(np.vstack(Xs), np.concatenate(ys))

        def sigma(e):
            return np.maximum(np.expm1(self.sigma_model.predict(self._sigma_features(e))), 1.0)

        for e in est.values():
            e["sigma"] = sigma(e)

        # 2) calibrate on [sig_end, cal_end)
        adaptive = AdaptiveConformal(range(3), c.alpha, c.aci_gamma, c.buffer_size)
        static = AdaptiveConformal(range(3), c.alpha, c.aci_gamma, c.buffer_size, adaptive=False)
        for t in range(sig_end, cal_end):
            tb, ts = self._trades_on(t)
            e = est[t]
            sc = np.abs(ts - e["point"][tb]) / e["sigma"][tb]
            adaptive.calibrate(e["bucket"][tb], sc)
            static.calibrate(e["bucket"][tb], sc)

        # 3) online test on [cal_end, n): predict, then observe, then update
        levels = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99])
        marks, trade_eval = [], []
        alpha_path = []
        for t in range(cal_end, n):
            e = est[t]
            q = np.array([adaptive.quantile(b) for b in range(3)])[e["bucket"]]
            q95 = np.array([adaptive.quantile(b, 0.05) for b in range(3)])[e["bucket"]]
            q95 = np.maximum(q95, q)  # nested intervals, enforced
            qs = np.array([static.quantile(b) for b in range(3)])[e["bucket"]]
            qgrid = np.vstack([adaptive.quantiles(b, 1 - levels) for b in range(3)])[e["bucket"]]
            half, half95, half_s = q * e["sigma"], q95 * e["sigma"], qs * e["sigma"]
            a = e["alive"]
            marks.append(pd.DataFrame({
                "day": t, "isin": self.isin[a], "point": e["point"][a], "lower": (e["point"] - half)[a],
                "upper": (e["point"] + half)[a], "lower95": (e["point"] - half95)[a],
                "upper95": (e["point"] + half95)[a], "static_lower": (e["point"] - half_s)[a],
                "static_upper": (e["point"] + half_s)[a], "sigma": e["sigma"][a],
                "bucket": np.array(BUCKETS)[e["bucket"][a]], "days_since": e["days_since"][a],
            }))
            tb, ts = self._trades_on(t)
            if len(tb):
                p, sg, bk = e["point"][tb], e["sigma"][tb], e["bucket"][tb]
                sc = np.abs(ts - p) / sg
                miss = sc > q[tb]
                grid_cov = sc[:, None] <= qgrid[tb]
                df = pd.DataFrame({
                    "day": t, "isin": self.isin[tb], "observed": ts, "point": p, "sigma": sg,
                    "bucket": np.array(BUCKETS)[bk], "covered": ~miss,
                    "covered_static": sc <= qs[tb],
                })
                for j, lv in enumerate(levels):
                    df[f"cov_{lv:.2f}"] = grid_cov[:, j]
                trade_eval.append(df)
                adaptive.update(bk, sc, miss)
            alpha_path.append({"day": t, **{BUCKETS[b]: adaptive.alpha_t[b] for b in range(3)}})

        final = self.final_marks(adaptive)
        return RunResult(
            marks=pd.concat(marks, ignore_index=True),
            trade_eval=pd.concat(trade_eval, ignore_index=True) if trade_eval else pd.DataFrame(),
            final=final,
            alpha_path=pd.DataFrame(alpha_path),
            windows={"warmup_end": warm, "sigma_end": sig_end, "calib_end": cal_end, "n_days": n},
            dates=self.dates,
        )

    def final_marks(self, conf: AdaptiveConformal) -> pd.DataFrame:
        """End-of-data marks (all trades used) converted to clean prices."""
        t = len(self.dates)
        e = self.estimate(t)
        sig = np.maximum(np.expm1(self.sigma_model.predict(self._sigma_features(e))), 1.0)
        q = np.array([conf.quantile(b) for b in range(3)])[e["bucket"]]
        q95 = np.maximum(np.array([conf.quantile(b, 0.05) for b in range(3)])[e["bucket"]], q)
        asof = self.dates[-1]
        alive = (self.issue <= self.day64[-1]) & (self.maturity > self.day64[-1])
        idx = np.flatnonzero(alive)
        mat = CashflowMatrix.build([self.m.instruments[k] for k in idx], asof.date())
        base = mat.base_discount(self.m.curves[asof])
        s = e["point"][idx]
        lo_s, hi_s = s - q[idx] * sig[idx], s + q[idx] * sig[idx]
        lo95, hi95 = s - q95[idx] * sig[idx], s + q95[idx] * sig[idx]
        to_px = lambda z: mat.clean_from_spread(base, z / 1e4)  # noqa: E731
        df = pd.DataFrame({
            "asof": asof.date(), "isin": self.isin[idx],
            "clean_price": to_px(s),
            # price is decreasing in spread: upper spread -> lower price
            "price_lower_90": to_px(hi_s), "price_upper_90": to_px(lo_s),
            "price_lower_95": to_px(hi95), "price_upper_95": to_px(lo95),
            "accrued": mat.accrued,
            "zspread_bps": s, "zspread_lower_90": lo_s, "zspread_upper_90": hi_s,
            "liquidity_bucket": np.array(BUCKETS)[e["bucket"][idx]],
            "days_since_trade": np.where(e["days_since"][idx] >= NEVER, -1, e["days_since"][idx]),
            "structural_bps": e["struct"][idx], "issuer_adj_bps": e["issuer_adj"][idx],
            "bond_adj_bps": e["bond_adj"][idx],
        })
        width = df["zspread_upper_90"] - df["zspread_lower_90"]
        df["confidence"] = np.select([width < 30, width < 80], ["HIGH", "MEDIUM"], "LOW")
        return df


@dataclass
class RunResult:
    marks: pd.DataFrame
    trade_eval: pd.DataFrame
    final: pd.DataFrame
    alpha_path: pd.DataFrame
    windows: dict
    dates: list

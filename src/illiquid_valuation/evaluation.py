"""Out-of-time evaluation against ground truth and naive baselines.

Uses truth.csv only here - never inside the engine. All metrics are on the
online test window; uncertainty of every headline number is reported as a
day-block bootstrap 95% CI (days are the dependence unit, not rows).
"""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd

from .model.engine import BUCKETS, RunResult, ValuationEngine
from .pricing import CashflowMatrix


def _baselines(eng: ValuationEngine, days: range) -> pd.DataFrame:
    """B1 last-trade carry-forward; B2 rating x tenor matrix pricing (20d median)."""
    rows = []
    tb, ts = eng.t_bond, eng.t_spread
    for t in days:
        hi = eng.day_start[t]
        last = np.full(eng.nb, np.nan)
        last[tb[:hi]] = ts[:hi]  # later trades overwrite earlier ones (sorted by day)
        lo = eng.day_start[max(0, t - 20)]
        rem = eng._rem_years(t)
        tbucket = np.digitize(rem, [3, 7])
        w_b, w_s = tb[lo:hi], ts[lo:hi]
        w_rt = eng.rating[w_b] * 10 + np.digitize(eng._rem_years(t)[w_b], [3, 7])
        med_rt = pd.Series(w_s).groupby(w_rt).median()
        med_r = pd.Series(w_s).groupby(eng.rating[w_b]).median()
        glob = np.median(w_s) if len(w_s) else np.nan
        key = eng.rating * 10 + tbucket
        matrix = pd.Series(key).map(med_rt).fillna(pd.Series(eng.rating).map(med_r)).fillna(glob).to_numpy()
        carry = np.where(np.isnan(last), matrix, last)
        rows.append(pd.DataFrame({"day": t, "isin": eng.isin, "b_carry": carry, "b_matrix": matrix}))
    return pd.concat(rows, ignore_index=True)


def _block_bootstrap(df: pd.DataFrame, col: str, n_boot: int = 500, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    g = df.groupby("day")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    stats = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def evaluate(eng: ValuationEngine, res: RunResult, truth: pd.DataFrame, shock_day: int | None = None) -> dict:
    pos = {d: i for i, d in enumerate(eng.dates)}
    truth = truth.assign(day=pd.to_datetime(truth["date"]).map(pos)).dropna(subset=["day"])
    truth["day"] = truth["day"].astype(int)
    test_days = range(res.windows["calib_end"], res.windows["n_days"])
    j = res.marks.merge(truth[["day", "isin", "true_spread_bps"]], on=["day", "isin"])
    j = j.merge(_baselines(eng, test_days), on=["day", "isin"])
    y = j["true_spread_bps"]
    for col in ("point", "b_carry", "b_matrix"):
        j[f"ae_{col}"] = (j[col] - y).abs()
    j["cov_truth"] = ((y >= j["lower"]) & (y <= j["upper"])).astype(float)
    j["cov_truth95"] = ((y >= j["lower95"]) & (y <= j["upper95"])).astype(float)
    j["width"] = j["upper"] - j["lower"]
    j["imp_vs_matrix"] = j["ae_b_matrix"] - j["ae_point"]

    te = res.trade_eval.copy()
    te["covered"] = te["covered"].astype(float)
    te["covered_static"] = te["covered_static"].astype(float)

    def mae_table(frame):
        return {c: round(float(frame[f"ae_{c}"].mean()), 2) for c in ("point", "b_carry", "b_matrix")}

    out = {
        "test_days": len(test_days),
        "n_marks": int(len(j)),
        "n_test_trades": int(len(te)),
        "mae_bps_vs_truth": mae_table(j),
        "mae_bps_model_ci95": _block_bootstrap(j, "ae_point"),
        "mae_improvement_vs_matrix_bps_ci95": _block_bootstrap(j, "imp_vs_matrix"),
        "mae_by_bucket": {b: mae_table(j[j["bucket"] == b]) for b in BUCKETS if (j["bucket"] == b).any()},
        "coverage90_trades_aci": round(float(te["covered"].mean()), 4),
        "coverage90_trades_aci_ci95": _block_bootstrap(te, "covered"),
        "coverage90_trades_static": round(float(te["covered_static"].mean()), 4),
        "coverage90_truth": round(float(j["cov_truth"].mean()), 4),
        "coverage95_truth": round(float(j["cov_truth95"].mean()), 4),
        "coverage90_trades_by_bucket": te.groupby("bucket")["covered"].mean().round(4).to_dict(),
        "trades_by_bucket": te["bucket"].value_counts().to_dict(),
        "median_width90_bps_by_bucket": j.groupby("bucket")["width"].median().round(1).to_dict(),
        "reliability": {c.split("_")[1]: round(float(te[c].mean()), 4) for c in te.columns if c.startswith("cov_")},
    }
    if shock_day is not None:
        post = te[te["day"] >= shock_day]
        out["post_shock_coverage90"] = {"aci": round(float(post["covered"].mean()), 4),
                                        "static": round(float(post["covered_static"].mean()), 4)}
    res.joined = j
    return out


def price_accuracy(eng: ValuationEngine, res: RunResult, truth: pd.DataFrame) -> dict:
    asof = eng.dates[-1]
    tr = truth[pd.to_datetime(truth["date"]) == asof].set_index("isin")["true_spread_bps"]
    f = res.final[res.final["isin"].isin(tr.index)]
    insts = {b.isin: b for b in eng.m.instruments}
    mat = CashflowMatrix.build([insts[i] for i in f["isin"]], asof.date())
    true_px = mat.clean_from_spread(mat.base_discount(eng.m.curves[asof]), tr.loc[f["isin"]].to_numpy() / 1e4)
    err = np.abs(f["clean_price"].to_numpy() - true_px)
    inside = (true_px >= f["price_lower_90"].to_numpy()) & (true_px <= f["price_upper_90"].to_numpy())
    return {"asof": str(asof.date()), "n": int(len(f)), "price_mae": round(float(err.mean()), 4),
            "price_p95_abs_err": round(float(np.percentile(err, 95)), 4),
            "price_coverage90": round(float(inside.mean()), 4)}


def benchmark(eng: ValuationEngine, repeats: int = 5) -> dict:
    """Throughput / latency of the hot paths (wall clock, single process)."""
    insts = eng.m.instruments
    asof: date = eng.dates[-1].date()
    live = [b for b in insts if b.issue_date <= asof < b.maturity_date]
    curve = eng.m.curves[eng.dates[-1]]
    z = np.full(len(live), 0.02)

    t0 = time.perf_counter()
    for _ in range(repeats):
        for b in live:  # scalar loop baseline
            cf = b.cashflows(asof)
            np.sum(cf.amounts * curve.discount(cf.years) * np.exp(-0.02 * cf.years))
    scalar = (time.perf_counter() - t0) / repeats

    mat = CashflowMatrix.build(live, asof)
    base = mat.base_discount(curve)
    t0 = time.perf_counter()
    for _ in range(repeats * 20):
        mat.clean_from_spread(base, z)
    vec = (time.perf_counter() - t0) / (repeats * 20)

    t0 = time.perf_counter()
    for _ in range(repeats * 5):
        mat.spread_from_clean(base, mat.clean_from_spread(base, z))
    inv = (time.perf_counter() - t0) / (repeats * 5)

    lat = []
    for t in range(len(eng.dates) - repeats * 4, len(eng.dates)):
        eng._xs_cache.pop(t, None)  # time the cold path, not the cache
        s = time.perf_counter()
        eng.estimate(t)
        lat.append((time.perf_counter() - s) * 1e3)
    return {
        "n_bonds": len(live),
        "scalar_price_bonds_per_s": round(len(live) / scalar),
        "vectorised_price_bonds_per_s": round(len(live) / vec),
        "vectorised_speedup_x": round(scalar / vec, 1),
        "zspread_solve_bonds_per_s": round(len(live) / inv),
        "daily_full_universe_estimate_ms_p50": round(float(np.percentile(lat, 50)), 2),
        "daily_full_universe_estimate_ms_p99": round(float(np.percentile(lat, 99)), 2),
    }

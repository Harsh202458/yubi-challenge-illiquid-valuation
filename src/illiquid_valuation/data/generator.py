"""Seeded synthetic Indian corporate-bond market with known ground truth.

Why synthetic: real fair values of illiquid bonds are unobservable, so
calibration can only be *proven* where the truth is known. The generator is
deliberately richer than the model (latent factors the model never sees):

  true_spread(b,t) = base(rating) + sector + tenor_slope(rating)*sqrt(T)
                   + issuer_effect + beta(rating)*market_factor(t)
                   + sector_shock(t) + issuer_event(t) + AR(1) idiosyncratic

  * G-sec curve: Nelson-Siegel-Svensson with drifting factors + a rate shock.
  * Credit regime shock on `shock_day` (breaks exchangeability on purpose).
  * Unannounced issuer events (+100..250 bp) - stale marks become wrong.
  * Trades: Poisson arrivals with heavy-tailed liquidity (many bonds never
    trade), size-dependent noise, rare fat-finger prints.

truth.csv is written for evaluation only; the valuation engine never reads it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..pricing import CashflowMatrix, FixedRateBond, ZeroCurve, nss_zero
from .schema import RATINGS

SECTORS = {"PSU": -25.0, "Banking": -10.0, "Manufacturing": 0.0, "Infra": 20.0,
           "NBFC": 35.0, "Realty": 60.0}
RATING_BASE_BPS = np.array([55, 80, 105, 135, 175, 225, 280, 350, 430, 520], float)
CURVE_TENORS = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30], float)
DAY_COUNTS = ["ACT/365F"] * 6 + ["30/360", "ACT/ACT ICMA", "30E/360", "ACT/360"]


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 7
    n_issuers: int = 120
    start: str = "2025-01-01"
    n_days: int = 260
    shock_day: int = 170
    shock_bps: float = 70.0
    rate_shock_bps: float = 40.0
    n_issuer_events: int = 4
    outlier_rate: float = 0.004


def generate_market(cfg: GeneratorConfig | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or GeneratorConfig()
    if cfg.n_days < 10 or cfg.n_issuers < 1:
        raise ValueError("generator needs n_days >= 10 and n_issuers >= 1")
    rng = np.random.default_rng(cfg.seed)
    shock_day = min(cfg.shock_day, cfg.n_days - 1)
    days = pd.bdate_range(cfg.start, periods=cfg.n_days)
    start = days[0].date()

    # ---- issuers & bonds ----------------------------------------------------
    sectors = list(SECTORS)
    iss_rating = np.clip(rng.normal(3.2, 2.0, cfg.n_issuers).round(), 0, len(RATINGS) - 1).astype(int)
    iss_sector = rng.choice(len(sectors), cfg.n_issuers)
    iss_effect = rng.normal(0, 22, cfg.n_issuers)
    rows, insts = [], []
    for i in range(cfg.n_issuers):
        for j in range(int(rng.integers(1, 7))):
            tenor_total = float(rng.choice([2, 3, 5, 7, 10, 15], p=[.15, .25, .3, .15, .1, .05]))
            age = rng.uniform(0.05, 0.85) * tenor_total
            issue = (pd.Timestamp(start) - pd.Timedelta(days=int(age * 365))).date()
            maturity = (pd.Timestamp(issue) + pd.DateOffset(months=int(tenor_total * 12))).date()
            freq = int(rng.choice([1, 2, 4, 12], p=[.55, .3, .1, .05]))
            dc = DAY_COUNTS[int(rng.integers(len(DAY_COUNTS)))]
            cpn = round(float(np.clip(7.0 + RATING_BASE_BPS[iss_rating[i]] / 100 + rng.normal(0, .4), 5, 15)) * 20) / 20
            isin = f"INE{i:03d}{chr(65 + j)}{rng.integers(10**4):04d}"
            b = FixedRateBond(isin, cpn / 100, freq, dc, issue, maturity)
            insts.append(b)
            rows.append(dict(isin=isin, issuer=f"ISSUER{i:03d}", rating=RATINGS[iss_rating[i]],
                             sector=sectors[iss_sector[i]], coupon_pct=cpn, frequency=freq,
                             day_count=dc, issue_date=issue, maturity_date=maturity))
    bonds = pd.DataFrame(rows)
    nb = len(bonds)
    isins = bonds["isin"].to_numpy()
    b_issuer = bonds["issuer"].str[6:].astype(int).to_numpy()
    b_rating = iss_rating[b_issuer]
    b_sector = iss_sector[b_issuer]

    # ---- latent factors -----------------------------------------------------
    T = cfg.n_days
    mkt = np.cumsum(rng.normal(0, 1.2, T))
    mkt[shock_day:] += cfg.shock_bps
    beta = 0.5 + 0.22 * np.arange(len(RATINGS))
    sec_shock = np.zeros((T, len(sectors)))
    hit = int(rng.integers(len(sectors)))
    sec_shock[min(shock_day + 15, T):, hit] = 45.0
    idio = np.zeros((T, nb))
    eps = rng.normal(0, 3.0, (T, nb))
    for t in range(1, T):
        idio[t] = 0.97 * idio[t - 1] + eps[t]
    event = np.zeros((T, nb))
    for iss in rng.choice(cfg.n_issuers, cfg.n_issuer_events, replace=False):
        d0 = int(rng.integers(min(30, T // 3), max(min(30, T // 3) + 1, T - 20)))
        event[d0:, b_issuer == iss] = rng.uniform(100, 250)
    b0 = 0.0705 + np.cumsum(rng.normal(0, 0.00015, T))
    b0[int(T * 0.45):] += cfg.rate_shock_bps / 1e4
    b1 = -0.008 + np.cumsum(rng.normal(0, 0.0001, T))

    # ---- per-day truth, curves, trades ---------------------------------------
    lam_class = rng.choice(3, nb, p=[0.2, 0.35, 0.45])
    lam = np.where(lam_class == 0, rng.uniform(0.25, 0.9, nb),
                   np.where(lam_class == 1, rng.uniform(0.02, 0.12, nb), rng.uniform(0.0005, 0.012, nb)))
    sec_eff = np.array([SECTORS[s] for s in sectors])[b_sector]
    curve_rows, truth_rows, trade_rows = [], [], []
    for t, day in enumerate(days):
        d = day.date()
        zr = nss_zero(CURVE_TENORS, b0[t], b1[t], 0.006, 0.003, 1.6, 8.0)
        curve = ZeroCurve(CURVE_TENORS, zr)
        curve_rows += [dict(date=d, tenor_years=k, zero_rate_pct=round(r * 100, 6)) for k, r in zip(CURVE_TENORS, zr)]
        alive = np.array([b.issue_date <= d < b.maturity_date for b in insts])
        rem = np.array([(b.maturity_date - d).days / 365.0 for b in insts])
        spread = (RATING_BASE_BPS[b_rating] + sec_eff + (6 + 3 * b_rating) * np.sqrt(np.maximum(rem, 0))
                  + iss_effect[b_issuer] + beta[b_rating] * mkt[t] + sec_shock[t, b_sector]
                  + event[t] + idio[t])
        spread = np.maximum(spread, 5.0)
        for k in np.flatnonzero(alive):
            truth_rows.append((d, isins[k], round(float(spread[k]), 4)))
        n_tr = rng.poisson(lam) * alive
        idx = np.repeat(np.arange(nb), n_tr)
        if len(idx) == 0:
            continue
        size = np.round(np.exp(rng.normal(np.log(5), 1.0, len(idx))), 2) + 0.1
        noise = rng.normal(0, 1, len(idx)) * (2.5 + 10.0 / np.sqrt(size))
        out = rng.random(len(idx)) < cfg.outlier_rate
        noise[out] += rng.choice([-1, 1], out.sum()) * rng.uniform(150, 400, out.sum())
        obs = spread[idx] + noise
        m = CashflowMatrix.build([insts[k] for k in idx], d)
        clean = m.clean_from_spread(m.base_discount(curve), obs / 1e4)
        for k, p, s in zip(idx, clean, size):
            trade_rows.append((d, isins[k], round(float(p), 4), float(s)))

    return {
        "bonds": bonds,
        "trades": pd.DataFrame(trade_rows, columns=["trade_date", "isin", "clean_price", "size_cr"]),
        "curve": pd.DataFrame(curve_rows),
        "truth": pd.DataFrame(truth_rows, columns=["date", "isin", "true_spread_bps"]),
    }


def write_market(out_dir: str | Path, cfg: GeneratorConfig | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in generate_market(cfg).items():
        df.to_csv(out / f"{name}.csv", index=False)
    return out

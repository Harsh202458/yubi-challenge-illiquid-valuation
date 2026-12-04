"""Input contract and validation.

The engine consumes three CSV files (any source - synthetic or real):

  bonds.csv  isin, issuer, rating, sector, coupon_pct, frequency, day_count,
             issue_date, maturity_date
  trades.csv trade_date, isin, clean_price, size_cr
  curve.csv  date, tenor_years, zero_rate_pct   (risk-free, cont. compounded)

Bad rows are never silently dropped: each rejected row is returned with a
machine-readable reason so it can be written to an audit file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..pricing import FixedRateBond, ZeroCurve
from ..pricing.daycount import get_day_count

RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-"]
RATING_INDEX = {r: i for i, r in enumerate(RATINGS)}

BOND_COLUMNS = ["isin", "issuer", "rating", "sector", "coupon_pct", "frequency",
                "day_count", "issue_date", "maturity_date"]
TRADE_COLUMNS = ["trade_date", "isin", "clean_price", "size_cr"]
CURVE_COLUMNS = ["date", "tenor_years", "zero_rate_pct"]


class SchemaError(ValueError):
    pass


@dataclass
class MarketData:
    bonds: pd.DataFrame  # validated, indexed 0..n-1
    instruments: list[FixedRateBond]
    trades: pd.DataFrame  # validated, sorted by date
    curves: dict[pd.Timestamp, ZeroCurve]
    rejected: pd.DataFrame  # file, row, reason

    @property
    def dates(self) -> list[pd.Timestamp]:
        return sorted(self.curves)


def _require(df: pd.DataFrame, cols: list[str], name: str):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing required columns {missing}")


def _reject(rows, file, mask, reason, df):
    for idx in df.index[mask]:
        rows.append({"file": file, "row": int(idx), "reason": reason})


def validate_bonds(df: pd.DataFrame, rejected: list) -> tuple[pd.DataFrame, list[FixedRateBond]]:
    _require(df, BOND_COLUMNS, "bonds.csv")
    df = df.copy()
    df["isin"] = df["isin"].astype(str).str.strip()
    df["rating"] = df["rating"].astype(str).str.strip().str.upper()
    df["sector"] = df["sector"].fillna("UNKNOWN").astype(str).str.strip()
    dup = df["isin"].duplicated(keep="first")
    _reject(rejected, "bonds.csv", dup, "duplicate isin", df)
    df = df[~dup]
    keep, instruments = [], []
    for idx, r in df.iterrows():
        try:
            if r["rating"] not in RATING_INDEX:
                raise ValueError(f"unknown rating {r['rating']}")
            get_day_count(str(r["day_count"]))
            b = FixedRateBond(
                isin=r["isin"],
                coupon=float(r["coupon_pct"]) / 100.0,
                frequency=int(r["frequency"]),
                day_count=str(r["day_count"]),
                issue_date=pd.Timestamp(r["issue_date"]).date(),
                maturity_date=pd.Timestamp(r["maturity_date"]).date(),
            )
        except (ValueError, TypeError) as exc:
            rejected.append({"file": "bonds.csv", "row": int(idx), "reason": str(exc)})
            continue
        keep.append(idx)
        instruments.append(b)
    out = df.loc[keep].reset_index(drop=True)
    out["rating_idx"] = out["rating"].map(RATING_INDEX).astype(int)
    out["issue_date"] = pd.to_datetime(out["issue_date"])
    out["maturity_date"] = pd.to_datetime(out["maturity_date"])
    return out, instruments


def validate_trades(df: pd.DataFrame, bonds: pd.DataFrame, rejected: list) -> pd.DataFrame:
    _require(df, TRADE_COLUMNS, "trades.csv")
    df = df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    df["clean_price"] = pd.to_numeric(df["clean_price"], errors="coerce")
    df["size_cr"] = pd.to_numeric(df["size_cr"], errors="coerce")
    df["isin"] = df["isin"].astype(str).str.strip()
    life = bonds.set_index("isin")[["issue_date", "maturity_date"]]
    checks = [
        (df["trade_date"].isna(), "unparseable trade_date"),
        (~df["isin"].isin(life.index), "unknown isin"),
        (~np.isfinite(df["clean_price"]) | (df["clean_price"] <= 0), "non-positive/NaN price"),
        (~np.isfinite(df["size_cr"]) | (df["size_cr"] <= 0), "non-positive/NaN size"),
    ]
    bad = pd.Series(False, index=df.index)
    for mask, reason in checks:
        m = mask & ~bad
        _reject(rejected, "trades.csv", m, reason, df)
        bad |= m
    df = df[~bad]
    j = df.join(life, on="isin")
    alive = (j["trade_date"] >= j["issue_date"]) & (j["trade_date"] < j["maturity_date"])
    _reject(rejected, "trades.csv", ~alive, "trade outside bond life", df)
    df = df[alive]
    return df.sort_values(["trade_date", "isin"], kind="stable").reset_index(drop=True)


def validate_curves(df: pd.DataFrame, rejected: list) -> dict[pd.Timestamp, ZeroCurve]:
    _require(df, CURVE_COLUMNS, "curve.csv")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "tenor_years", "zero_rate_pct"])
    curves = {}
    for d, g in df.groupby("date"):
        g = g.sort_values("tenor_years").drop_duplicates("tenor_years")
        try:
            curves[pd.Timestamp(d)] = ZeroCurve(g["tenor_years"].to_numpy(float),
                                                g["zero_rate_pct"].to_numpy(float) / 100.0)
        except ValueError as exc:
            rejected.append({"file": "curve.csv", "row": int(g.index[0]), "reason": f"{d}: {exc}"})
    if not curves:
        raise SchemaError("curve.csv: no valid curve dates")
    return curves


def load_market(directory: str | Path) -> MarketData:
    d = Path(directory)
    rejected: list[dict] = []
    bonds, instruments = validate_bonds(pd.read_csv(d / "bonds.csv"), rejected)
    if bonds.empty:
        raise SchemaError("bonds.csv: no valid bonds")
    trades = validate_trades(pd.read_csv(d / "trades.csv"), bonds, rejected)
    curves = validate_curves(pd.read_csv(d / "curve.csv"), rejected)
    no_curve = ~trades["trade_date"].isin(curves.keys())  # need a curve to convert
    _reject(rejected, "trades.csv", no_curve.to_numpy(), "no curve for trade_date", trades)
    trades = trades[~no_curve]
    return MarketData(bonds, instruments, trades.reset_index(drop=True), curves,
                      pd.DataFrame(rejected, columns=["file", "row", "reason"]))

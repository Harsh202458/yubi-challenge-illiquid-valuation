"""System invariants of the valuation engine on a small synthetic market."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from illiquid_valuation.data.generator import GeneratorConfig, generate_market
from illiquid_valuation.data.schema import load_market
from illiquid_valuation.model.engine import ValuationEngine

CFG = GeneratorConfig(seed=11, n_issuers=50, n_days=120, shock_day=80)


@pytest.fixture(scope="module")
def market_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("mkt")
    for name, df in generate_market(CFG).items():
        df.to_csv(d / f"{name}.csv", index=False)
    return d


@pytest.fixture(scope="module")
def result(market_dir):
    eng = ValuationEngine(load_market(market_dir))
    return eng, eng.run()


def test_interval_ordering_nesting_and_finiteness(result):
    _, r = result
    m = r.marks
    num = m.select_dtypes("number")
    assert np.isfinite(num.to_numpy()).all()
    assert (m["lower95"] <= m["lower"]).all() and (m["lower"] <= m["point"]).all()
    assert (m["point"] <= m["upper"]).all() and (m["upper"] <= m["upper95"]).all()
    assert (m["sigma"] >= 1.0).all()


def test_final_price_marks_are_consistent(result):
    _, r = result
    f = r.final
    assert (f["clean_price"] > 0).all() and (f["price_lower_95"] > 0).all()
    assert (f["price_lower_95"] <= f["price_lower_90"]).all()
    assert (f["price_lower_90"] <= f["clean_price"]).all()
    assert (f["clean_price"] <= f["price_upper_90"]).all()
    assert (f["price_upper_90"] <= f["price_upper_95"]).all()
    assert f["isin"].is_unique


def test_every_live_bond_is_marked_including_never_traded(result, market_dir):
    eng, r = result
    bonds = pd.read_csv(market_dir / "bonds.csv", parse_dates=["issue_date", "maturity_date"])
    asof = eng.dates[-1]
    live = bonds[(bonds.issue_date <= asof) & (bonds.maturity_date > asof)]
    assert set(r.final["isin"]) == set(live["isin"])
    never = set(live["isin"]) - set(eng.m.trades["isin"])
    assert never, "fixture should contain never-traded bonds"
    sub = r.final[r.final["isin"].isin(never)]
    assert (sub["liquidity_bucket"] == "dark").all()


def test_matured_bonds_are_never_marked(result):
    eng, r = result
    mat = dict(zip(eng.isin, eng.maturity))
    day = np.array(eng.dates, dtype="datetime64[D]")[r.marks["day"].to_numpy()]
    assert (np.array([mat[i] for i in r.marks["isin"]]) > day).all()


def test_dark_bonds_get_wider_intervals_than_fresh(result):
    _, r = result
    w = (r.marks["upper"] - r.marks["lower"]).groupby(r.marks["bucket"]).median()
    assert w["dark"] > w["fresh"]


def test_no_lookahead_future_trades_cannot_change_past_marks(market_dir, tmp_path):
    """Corrupt every trade after day k; marks for days <= k must be bit-identical."""
    base = ValuationEngine(load_market(market_dir))
    k = 70
    cutoff = base.dates[k]
    for f in ("bonds", "curve", "truth"):
        (tmp_path / f"{f}.csv").write_bytes((market_dir / f"{f}.csv").read_bytes())
    tr = pd.read_csv(market_dir / "trades.csv", parse_dates=["trade_date"])
    fut = tr["trade_date"] > cutoff
    tr.loc[fut, "clean_price"] *= 0.8  # massive future crash
    tr.to_csv(tmp_path / "trades.csv", index=False)
    pert = ValuationEngine(load_market(tmp_path))
    for t in range(30, k + 1):
        a, b = base.estimate(t), pert.estimate(t)
        np.testing.assert_array_equal(a["point"], b["point"])
        np.testing.assert_array_equal(a["days_since"], b["days_since"])


def test_deterministic_across_runs(market_dir):
    r1 = ValuationEngine(load_market(market_dir)).run()
    r2 = ValuationEngine(load_market(market_dir)).run()
    pd.testing.assert_frame_equal(r1.final, r2.final)


def test_fat_finger_print_is_contained(market_dir, tmp_path):
    """A single absurd print must not drag the issuer/sector far."""
    for f in ("bonds", "curve"):
        (tmp_path / f"{f}.csv").write_bytes((market_dir / f"{f}.csv").read_bytes())
    tr = pd.read_csv(market_dir / "trades.csv", parse_dates=["trade_date"])
    eng0 = ValuationEngine(load_market(market_dir))
    t = 60
    day = eng0.dates[t - 1]
    victim = tr.loc[tr["trade_date"] == day, "isin"].iloc[0]
    bad = pd.DataFrame([{"trade_date": day, "isin": victim, "clean_price": 40.0, "size_cr": 0.5}])
    pd.concat([tr, bad]).to_csv(tmp_path / "trades.csv", index=False)
    eng1 = ValuationEngine(load_market(tmp_path))
    p0, p1 = eng0.estimate(t)["point"], eng1.estimate(t)["point"]
    others = eng0.isin != victim
    assert np.max(np.abs(p1 - p0)[others]) < 0.5  # bps; contagion effectively zero


def test_unseen_rating_and_sector_are_valued(market_dir, tmp_path):
    bonds = pd.read_csv(market_dir / "bonds.csv")
    extra = bonds.iloc[[0]].copy()
    extra["isin"], extra["issuer"], extra["rating"], extra["sector"] = "INENEW00001", "NEWCO", "BBB-", "Shipping"
    pd.concat([bonds, extra]).to_csv(tmp_path / "bonds.csv", index=False)
    for f in ("trades", "curve"):
        (tmp_path / f"{f}.csv").write_bytes((market_dir / f"{f}.csv").read_bytes())
    eng = ValuationEngine(load_market(tmp_path))
    e = eng.estimate(len(eng.dates))
    i = int(np.flatnonzero(eng.isin == "INENEW00001")[0])
    assert np.isfinite(e["point"][i])
    # ordinal prior: a BBB- name must price wider than the AAA average
    assert e["point"][i] > np.median(e["point"][eng.rating == 0])


def test_rejects_bad_rows_with_reasons(market_dir, tmp_path):
    bonds = pd.read_csv(market_dir / "bonds.csv")
    bad = bonds.iloc[[0, 1, 2]].copy()
    bad["isin"] = ["B1", "B2", bonds["isin"].iloc[3]]
    bad.loc[bad.index[0], "rating"] = "ZZZ"
    bad.loc[bad.index[1], "day_count"] = "BUS/252"
    pd.concat([bonds, bad]).to_csv(tmp_path / "bonds.csv", index=False)
    tr = pd.read_csv(market_dir / "trades.csv")
    i0, d0 = bonds["isin"].iloc[0], tr["trade_date"].iloc[0]
    junk = pd.DataFrame([
        {"trade_date": "not-a-date", "isin": i0, "clean_price": 99, "size_cr": 1},
        {"trade_date": d0, "isin": "UNKNOWN", "clean_price": 99, "size_cr": 1},
        {"trade_date": d0, "isin": i0, "clean_price": -1, "size_cr": 1},
        {"trade_date": d0, "isin": i0, "clean_price": 99, "size_cr": 0},
    ])
    pd.concat([tr, junk]).to_csv(tmp_path / "trades.csv", index=False)
    (tmp_path / "curve.csv").write_bytes((market_dir / "curve.csv").read_bytes())
    m = load_market(tmp_path)
    reasons = " | ".join(m.rejected["reason"])
    for r in ("unknown rating", "Unknown day count", "duplicate isin", "unparseable trade_date",
              "unknown isin", "non-positive/NaN price", "non-positive/NaN size"):
        assert r in reasons, r
    assert len(m.rejected) == 7


def test_too_short_history_fails_loudly(market_dir, tmp_path):
    curve = pd.read_csv(market_dir / "curve.csv")
    keep = sorted(curve.date.unique())[:20]
    curve[curve.date.isin(keep)].to_csv(tmp_path / "curve.csv", index=False)
    for f in ("bonds", "trades"):
        (tmp_path / f"{f}.csv").write_bytes((market_dir / f"{f}.csv").read_bytes())
    with pytest.raises(ValueError, match="at least 40"):
        ValuationEngine(load_market(tmp_path))


def test_generator_is_seed_deterministic():
    a = generate_market(replace(CFG, n_days=45))
    b = generate_market(replace(CFG, n_days=45))
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k])

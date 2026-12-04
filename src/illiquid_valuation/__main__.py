"""CLI.

  python -m illiquid_valuation generate --out data/sample [--seed 7]
  python -m illiquid_valuation run --data data/sample --out output
  python -m illiquid_valuation all          # generate + run (used by `make run`)

`run` works on ANY directory with bonds.csv / trades.csv / curve.csv; if a
truth.csv is present it additionally scores the marks against it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .data.generator import GeneratorConfig, write_market
from .data.schema import SchemaError, load_market
from .evaluation import benchmark, evaluate, price_accuracy
from .model.engine import ValuationEngine
from .report import render


def cmd_generate(a):
    cfg = GeneratorConfig(seed=a.seed)
    out = write_market(a.out, cfg)
    (out / "meta.json").write_text(json.dumps(asdict(cfg), indent=1))
    print(f"[generate] synthetic market written to {out} (seed={a.seed})")


def cmd_run(a):
    t0 = time.perf_counter()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    market = load_market(data)
    market.rejected.to_csv(out / "rejected_rows.csv", index=False)
    print(f"[load] {len(market.bonds)} bonds, {len(market.trades)} trades, {len(market.curves)} curve dates, "
          f"{len(market.rejected)} rows rejected")
    eng = ValuationEngine(market)
    res = eng.run()
    res.final.to_csv(out / "marks.csv", index=False)
    print(f"[run] tuned {eng.tuning['chosen']} -> {len(res.final)} marks in {time.perf_counter() - t0:.1f}s")

    truth, shock = None, None
    metrics, price_metrics = {}, {}
    if (data / "truth.csv").exists():
        truth = pd.read_csv(data / "truth.csv")
        meta = json.loads((data / "meta.json").read_text()) if (data / "meta.json").exists() else {}
        shock = meta.get("shock_day")
        metrics = evaluate(eng, res, truth, shock)
        price_metrics = price_accuracy(eng, res, truth)
        metrics["price"] = price_metrics
    bench = benchmark(eng)
    (out / "metrics.json").write_text(json.dumps({"evaluation": metrics, "benchmark": bench,
                                                  "tuning": eng.tuning, "windows": res.windows},
                                                 indent=1, default=str))
    render(out / "report.html", res, metrics, price_metrics, bench, eng.tuning, market.rejected,
           shock, truth)
    if metrics:
        print(f"[eval] MAE {metrics['mae_bps_vs_truth']} bps | 90% coverage trades "
              f"{metrics['coverage90_trades_aci']:.3f} (static {metrics['coverage90_trades_static']:.3f}) "
              f"| truth {metrics['coverage90_truth']:.3f} | price MAE {price_metrics['price_mae']}")
    print(f"[bench] {bench}")
    print(f"[done] {time.perf_counter() - t0:.1f}s -> {out / 'marks.csv'}, {out / 'report.html'}, {out / 'metrics.json'}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="illiquid_valuation")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--out", default="data/sample")
    g.add_argument("--seed", type=int, default=7)
    r = sub.add_parser("run")
    r.add_argument("--data", default="data/sample")
    r.add_argument("--out", default="output")
    al = sub.add_parser("all")
    al.add_argument("--data", default="data/sample")
    al.add_argument("--out", default="output")
    al.add_argument("--seed", type=int, default=7)
    a = p.parse_args(argv)
    try:
        if a.cmd in ("generate", "all"):
            if a.cmd == "all":
                a.out, out = a.data, a.out
            cmd_generate(a)
            if a.cmd == "all":
                a.out = out
        if a.cmd in ("run", "all"):
            cmd_run(a)
    except (SchemaError, ValueError, FileNotFoundError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

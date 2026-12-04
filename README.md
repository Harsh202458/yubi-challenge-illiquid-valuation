# Illiquid Bond Valuation & Uncertainty Calibration (Problem 2)

Point-in-time marks for fixed-income instruments that rarely or never trade,
each with a **distribution-free, finite-sample-valid prediction interval** that
stays calibrated through regime shifts.

## One command

```bash
make run          # docker build + run end-to-end on seeded sample data (~1 min after build)
```

Outputs in `./output/`:

| file | content |
|---|---|
| `marks.csv` | per bond: clean price, 90/95% price & Z-spread intervals, liquidity bucket, confidence, explanation (structural / issuer / bond components) |
| `report.html` | self-contained report: coverage over time, calibration curve, accuracy vs baselines, fan chart |
| `metrics.json` | all evaluation metrics with bootstrap CIs, benchmarks, tuned hyper-parameters |
| `rejected_rows.csv` | every input row refused by validation, with the reason |

Run on **your own data** (only `bonds.csv`, `trades.csv`, `curve.csv` needed; a `truth.csv` enables scoring):

```bash
make evaluate DATA=/abs/path/to/dir
```

Other targets: `make test` (50 tests), `make test-thorough` (10x property cases), `make docker-test`, `make local` (no Docker, needs `uv`).

## Execution flow

```
bonds.csv ─┐   data/schema.py: strict validation, every rejected row logged with a reason
trades.csv ┼─► MarketData ──► pricing/ (QuantLib-parity bond math)
curve.csv ─┘                    trade clean price ──batch Newton──► Z-spread (bps)
                                          │
              model/engine.py  for each day t, using ONLY trades < t
              ┌───────────────────────────┴────────────────────────────┐
              │ 1 structural cross-section  Huber-IRLS ridge             │
              │   rating(ordinal+level) · sector · sqrt(T)×rating        │
              │ 2 issuer effect   empirical-Bayes shrinkage              │
              │ 3 bond effect     shrunken, recency-weighted residual    │
              └───────────────────────────┬────────────────────────────┘
                                point Z-spread  ŝ
              sigma model (gradient boosting on staleness/liquidity) ─► σ̂
              Mondrian conformal per bucket {fresh, stale, dark}
              + Adaptive Conformal Inference (online, past outcomes only)
                                          │
                     ŝ ± q·σ̂  ──► monotone map ──► clean-price interval
```

Walk-forward windows (fractions of the history): warm-up 8% → hyper-parameter
tuning + σ̂ fit 30% → conformal calibration 15% → online test (rest).
Ground truth (`truth.csv`) is read **only** by `evaluation.py`.

## Layout

```
src/illiquid_valuation/
  pricing/   daycount.py schedule.py bond.py curve.py   deterministic bond math
  data/      schema.py (input contract) generator.py (seeded synthetic market)
  model/     engine.py (estimation, backtest) conformal.py (uncertainty)
  evaluation.py  report.py  __main__.py (CLI)
tests/       QuantLib parity, property-based invariants, conformal guarantees,
             engine invariants (no-lookahead, fat-finger, unseen categories, ...)
```

Reproducibility: base images pinned by digest, every dependency pinned in
`uv.lock`, all randomness seeded, CI enforces `make run` < 180 s from a clean clone.

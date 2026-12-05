**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Harsh
**Institution & Roll Identifier:** VIT | 23BCE11212
**GitHub Repository Link:** https://github.com/Harsh202458/yubi-challenge-illiquid-valuation
**Target Commit Hash:** 6714ed20b92fc336036e7385c19f3c99f985b9f8

## 1. Problem Definition
Mark bonds that rarely or never trade, daily, from sparse, noisy, stale prints, with a confidence statement that is *provably* calibrated and stays calibrated through regime shifts.

## 2. Solution Approach
1. Provide `bonds.csv`, `trades.csv`, `curve.csv`. Invalid rows are rejected with reasons.
2. Each trade is converted to a Z-spread over the risk-free curve. Spreads are comparable across bonds; prices are not.
3. Each day, every bond gets a point spread from *earlier* trades only, plus a 90%/95% interval, mapped monotonically to clean price.
4. Outputs: `marks.csv` (with a per-bond explanation), `report.html`, `metrics.json`.

**Trade-offs**
- Shrinkage regression over deep models: works with about 50 trades per day, explainable, and handles unseen categories.
- Conformal intervals over Bayesian posteriors: coverage holds in finite samples without a correct model.
- Synthetic market: calibration is only provable where the truth is known.

## 3. User Interface
`report.html` is a static file with no server. It shows coverage over time, a reliability curve, accuracy against baselines, and a fan chart of a bond going dark.

## 4. System Architecture & Technical Approach
- **Pricing:** ACT/365F, ACT/360, 30/360, 30E/360 and ACT/ACT ICMA. Backward schedules with EOM rules, stubs and calendars. YTM by Brent's method on an expanding bracket. Batched Newton for Z-spreads, globally convergent because price is monotone and convex in spread.
- **Point estimate:** structural cross-section (rating, sector, √T×rating) via recency/size-weighted ridge with Huber IRLS, a robust start and a continuous outlier taper. Plus issuer and bond effects, empirical-Bayes shrunken: n/(n+k). Hyper-parameters are tuned on past days against next-day trades.
- **Scale σ̂(x):** gradient boosting on staleness, trade counts, rating and tenor.
- **Intervals:** ŝ ± q·σ̂, with q the ⌈(n+1)(1−α)⌉-th score. Mondrian calibration per liquidity bucket (fresh ≤5d, stale ≤60d, dark). Adaptive Conformal Inference adjusts α online.

## 5. Invariants & Edge Conditions
Verified by 50 automated tests:
- **No lookahead.** Corrupting all future trades leaves past marks bit-identical.
- Intervals are nested (95 ⊇ 90), ordered and finite. Prices are positive.
- Every live bond is marked, including never-traded ones. Matured bonds never are.
- Output is deterministic.
- **QuantLib parity** on 12,000 generated cases: schedules, accrued interest, price and yield. Price is monotone and convex in yield, and analytic duration equals finite differences.
- **Adversarial:**
  - A 12,000bp fat-finger print moves other marks by less than 0.5bp.
  - Unseen ratings and sectors are valued.
  - Feb-29 and EOM schedules, stubs, settlement on coupon or maturity dates, zero-coupon and negative-yield bonds.
  - Malformed input fails loudly.

## 6. Empirical Benchmarks
**Environment:** seed 7, 434 bonds, 260 days, 14,481 trades. Credit shock (+70bp×beta) on day 170, a 40bp rate shock, issuer events, 0.4% fat-fingers. Online test window: 123 days, 6,418 trades. CIs are day-block bootstraps.

**MAE vs truth (bps):**
- Overall: model **21.0** [18.5, 23.6], last-trade carry 35.0, matrix pricing 42.0.
- Fresh / stale / dark: model **9.3 / 24.3 / 27.4**, carry 9.9 / 29.9 / 62.6.

**90% coverage**
- Next trades: **90.7%** [88.1, 92.8]. Per bucket: fresh 90.5%, stale 91.8%, dark 89.4%.
- Static conformal: 85.3%. After the shock: ACI 91.1% vs static 83.7%.
- Hidden truth: 92.4%.
- Reliability: nominal 50/70/90/99% → empirical 50.1/70.5/89.1/98.5%.

**Other**
- Median 90% width: 40 / 99 / 160bp (fresh / stale / dark).
- Price MAE: 0.26 per 100.
- Vectorised pricing is about 50× faster than the scalar loop. A daily full-universe estimate takes about 5ms.

## 7. Trade-Offs & Scalability
**Trade-offs**
- Spread space costs one Newton solve per print but makes bonds comparable.
- float64 instead of Decimal: parity is 1e-9.
- ACI α is clipped to [0.005, 0.5]: finite intervals at the cost of the strict asymptotic guarantee.

**At 10× scale**
- The bottleneck is building cash-flow matrices in a Python loop.
- Remedies:
  - cache matrices per bond and week
  - incremental sufficient-statistics ridge
  - shard the backtest by date
  - Arrow storage
  - a stateless serving API with checkpointed σ̂ and conformal buffers

## 8. AI Assistance Audit Log
Tool: Claude Code (Claude Opus 5.5). Every flaw was caught by tests or timing (see `AI_LOG.md`):
1. **YTM bracket.** −0.95f overflowed (`0·inf=NaN`). Fixed with an expanding bracket.
2. **ICMA stub.** The reference start was anchored on maturity. Caught by QuantLib parity.
3. **Huber regression leaked contagion** (17bp). Fixed with a robust start and continuous taper; now 0.01bp.
4. **Dockerfile `chown -R`** on the venv added about 15 minutes to the build. Now only the writable directories are chowned.

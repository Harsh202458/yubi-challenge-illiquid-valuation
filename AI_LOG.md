# AI assistance log (running notes for SUBMISSION.md §8)

Tools: Claude Code (Claude Opus 5.5) for scaffolding, code generation and test authoring.

## 1. YTM solver bracket overflow (found by Hypothesis + QuantLib parity)
- **Generated logic:** `brentq` bracket fixed at `[-0.95*f, 1.0]`, justified as "just above the -f singularity".
- **Failure:** 0% coupon, monthly, 19.5y bond: `(1 - 0.95)^-234` overflows to `inf`; `0 * inf = NaN`; Brent aborts.
- **Diagnosis:** the bracket must keep discount factors finite; the singularity is approached geometrically.
- **Fix:** start at `[-0.5, 1.0]` and expand outward only while the sign condition fails
  (`lo -> (lo - f)/2`), with explicit failure if no root exists. Regression covered by the parity test.

## 2. ACT/ACT ICMA stub reference period (found by QuantLib parity)
- **Generated logic:** notional start of a short first stub = `maturity - n*tenor` (anchored on maturity).
- **Failure:** 3-month monthly bond, first coupon 30-Jun: QuantLib uses 31-May, we used 30-May
  -> coupon amount differs by 0.03 per 100.
- **Fix:** notional start = first coupon date minus one tenor, EOM-rolled when that date is a
  month-end (ICMA / QuantLib FixedRateLeg rule). 12,000 parity cases now pass.

## 3. Fat-finger contagion in the robust regression (found by an invariant test)
- **Generated logic:** Huber IRLS "makes the fit robust to outliers".
- **Failure:** one 12,000 bp print moved *other* bonds' marks by up to 17 bp. Huber only bounds
  influence; the unweighted first pass sent IRLS to a different fixed point; a hard 6-MAD cut
  then flipped borderline legitimate trades when MAD shifted slightly (discontinuous estimator).
- **Fix:** robust start (screen vs rating x tenor medians), then a *continuous* weight taper to 0
  between 4 and 8 MAD, iterate to convergence. Contagion now 0.01 bp (test asserts < 0.5 bp).

## 4. Dockerfile `chown -R` (found by timing the cold build)
- **Generated logic:** `chown -R app /app` after installing the venv, for a non-root user.
- **Failure:** rewrote ~5k venv files into a duplicate layer: +437 s build, +403 s export,
  breaking the 3-minute one-command budget.
- **Fix:** chown only the two writable directories.

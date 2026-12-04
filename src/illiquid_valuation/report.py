"""Self-contained static HTML report (no server, no external assets)."""

from __future__ import annotations

import base64
import html
import io
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, A, B, C = "#1f2933", "#7b8794", "#2563eb", "#e4572e", "#17a589"


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(alpha=0.25)


def coverage_over_time(res, shock_day):
    te = res.trade_eval
    g = te.groupby("day")[["covered", "covered_static"]].mean().rolling(10, min_periods=3).mean()
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(g.index, g["covered"], color=A, label="Adaptive conformal (ACI)")
    ax.plot(g.index, g["covered_static"], color=B, label="Static split conformal")
    ax.axhline(0.9, color=INK, ls="--", lw=1, label="Target 90%")
    if shock_day is not None:
        ax.axvline(shock_day, color=MUTED, lw=1)
        ax.text(shock_day + 1, ax.get_ylim()[0] + 0.01, "credit shock", color=MUTED, fontsize=8)
    ax.set_xlabel("day index", fontsize=8)
    ax.legend(fontsize=8, frameon=False)
    _style(ax, "Rolling 10-day coverage of next-trade prices")
    return _fig_to_b64(fig)


def reliability(metrics):
    rel = metrics["reliability"]
    lv = np.array([float(k) for k in rel])
    emp = np.array(list(rel.values()))
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0.45, 1], [0.45, 1], color=MUTED, ls="--", lw=1)
    ax.plot(lv, emp, "o-", color=A)
    ax.set_xlabel("nominal coverage", fontsize=8)
    ax.set_ylabel("empirical coverage", fontsize=8)
    _style(ax, "Calibration (reliability)")
    return _fig_to_b64(fig)


def mae_by_bucket(metrics):
    mb = metrics["mae_by_bucket"]
    buckets = list(mb)
    x = np.arange(len(buckets))
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for i, (k, lab, col) in enumerate([("point", "Model", A), ("b_carry", "Last-trade carry", B),
                                        ("b_matrix", "Matrix pricing", MUTED)]):
        ax.bar(x + (i - 1) * 0.27, [mb[b][k] for b in buckets], 0.27, label=lab, color=col)
    ax.set_xticks(x, buckets)
    ax.set_ylabel("MAE vs true spread (bps)", fontsize=8)
    ax.legend(fontsize=8, frameon=False)
    _style(ax, "Point accuracy by liquidity bucket")
    return _fig_to_b64(fig)


def fan_chart(res, truth, isin):
    j = res.joined[res.joined["isin"] == isin].sort_values("day")
    tr = res.trade_eval[res.trade_eval["isin"] == isin]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.fill_between(j["day"], j["lower95"], j["upper95"], color=A, alpha=0.12, label="95%")
    ax.fill_between(j["day"], j["lower"], j["upper"], color=A, alpha=0.25, label="90%")
    ax.plot(j["day"], j["point"], color=A, lw=1.2, label="Mark")
    ax.plot(j["day"], j["true_spread_bps"], color=INK, lw=1, ls=":", label="Hidden truth")
    ax.scatter(tr["day"], tr["observed"], color=B, s=14, zorder=3, label="Trades")
    ax.set_ylabel("Z-spread (bps)", fontsize=8)
    ax.legend(fontsize=7, frameon=False, ncol=5, loc="upper left")
    _style(ax, f"{isin}: marks and intervals widen as the bond goes dark")
    return _fig_to_b64(fig)


def render(path, res, metrics, price_metrics, bench, tuning, rejected, shock_day, truth):
    figs = []
    if truth is not None:
        figs.append(coverage_over_time(res, shock_day))
        side = (reliability(metrics), mae_by_bucket(metrics))
        cnt = res.trade_eval.groupby("isin").size()
        cand = res.joined.groupby("isin")["days_since"].max()
        cand = cand[(cand > 30) & cand.index.isin(cnt[cnt >= 3].index)]
        isin = cand.index[0] if len(cand) else res.joined["isin"].iloc[0]
        fan = fan_chart(res, truth, isin)
    img = lambda b, w="100%": f'<img src="data:image/png;base64,{b}" style="max-width:{w}">'  # noqa: E731
    marks = res.final.head(25).round(3).to_html(index=False, classes="t", border=0)
    body = f"""
<h1>Illiquid bond valuation &mdash; run report</h1>
<p class=m>As of {html.escape(str(res.final['asof'].iloc[0]))} &middot; {len(res.final)} live bonds marked &middot;
{len(rejected)} input rows rejected (see rejected_rows.csv)</p>
"""
    if truth is not None:
        body += f"""
<div class=k>
<div><b>{metrics['mae_bps_vs_truth']['point']}</b><span>MAE bps (model)</span></div>
<div><b>{metrics['mae_bps_vs_truth']['b_carry']}</b><span>MAE bps (last-trade carry)</span></div>
<div><b>{metrics['coverage90_trades_aci']:.1%}</b><span>90% PI coverage, trades</span></div>
<div><b>{metrics['coverage90_truth']:.1%}</b><span>90% PI coverage, truth</span></div>
<div><b>{price_metrics['price_mae']}</b><span>price MAE (per 100)</span></div>
</div>
{img(figs[0])}
<div class=row>{img(side[0])}{img(side[1])}</div>
{img(fan)}
<h2>Metrics</h2><pre>{html.escape(json.dumps(metrics, indent=1, default=str))}</pre>
"""
    body += f"""
<h2>Performance</h2><pre>{html.escape(json.dumps(bench, indent=1))}</pre>
<h2>Hyper-parameters (tuned on past window only)</h2><pre>{html.escape(json.dumps(tuning['chosen'] if tuning else {}, indent=1))}</pre>
<h2>Final marks (first 25)</h2>{marks}
"""
    css = """body{font:14px/1.5 system-ui,sans-serif;color:#1f2933;max-width:1100px;margin:32px auto;padding:0 16px}
h1{font-size:22px}h2{font-size:16px;margin-top:28px}.m{color:#7b8794}
.k{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}.k div{border:1px solid #e4e7eb;border-radius:8px;padding:10px 14px}
.k b{display:block;font-size:20px}.k span{font-size:12px;color:#7b8794}.row{display:flex;gap:8px;flex-wrap:wrap}
pre{background:#f5f7fa;padding:10px;border-radius:6px;font-size:12px;overflow:auto}
table.t{border-collapse:collapse;font-size:11px}table.t td,table.t th{padding:3px 6px;border-bottom:1px solid #e4e7eb;text-align:right}"""
    path.write_text(f"<!DOCTYPE html><html><head><meta charset=utf-8><title>Valuation report</title>"
                    f"<style>{css}</style></head><body>{body}</body></html>", encoding="utf-8")

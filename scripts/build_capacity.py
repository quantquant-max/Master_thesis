"""Capacity analysis: replay frozen scores at successively larger capital bases.

The cost stack is capital-invariant except for market impact, which under the
volatility-scaled square-root law charges kappa * sigma_d * sqrt($traded/ADV)
per traded dollar and therefore scales exactly as sqrt(A) at fixed weights
(integer-share rounding is off, so the weight path is identical at every A).
Net performance consequently declines in sqrt(A) alone, and the break-even
capital has the closed form A* = A0 * ((net0 + imp0) / imp0)^2. The replay
grid below measures the curve directly and the closed form is used as a
cross-check; a disagreement means the invariance assumption broke somewhere.

Emits outputs/reports/table_capacity.parquet and
thesis/master_thesis/tables/capacity.tex.

Usage:  python scripts/build_capacity.py
"""
from __future__ import annotations

import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import backtest as bt_mod          # noqa: E402
from src import data_loader                 # noqa: E402
from src import evaluation as eval_mod      # noqa: E402
from src import labels as labels_mod        # noqa: E402
from src.config import BACKTEST, PERIODS_PER_YEAR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("capacity")

RUNS = ROOT / "outputs" / "reports" / "runs"
REP = ROOT / "outputs" / "reports"
TEX = ROOT / "thesis" / "master_thesis" / "tables"

OBJECTIVES = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine")
# Widest first; must match src.evaluation.DEFAULT_WIDTHS.
WIDTHS = (0.20, 0.10, 0.05, 0.025, 0.01)
CAPITALS = (1e6, 1e7, 1e8, 5e8, 1e9)
CAP_LABELS = {1e6: r"\$1 million", 1e7: r"\$10 million", 1e8: r"\$100 million",
              5e8: r"\$500 million", 1e9: r"\$1 billion"}
SCHEME = "inverse_vol"


def main() -> int:
    t0 = time.time()
    panel, rdates, sel = data_loader.load_all(use_cache=True)
    log.info("panel: %d rows", len(panel))

    scores = {}
    all_dates: set = set()
    for obj in OBJECTIVES:
        s = pd.read_parquet(RUNS / f"repr_mlp_{obj}__x_int" / "scores.parquet")
        col = "score" if "score" in s.columns else s.columns[0]
        scores[obj] = s[col]
        all_dates |= set(s.index.get_level_values("rebalance_date").unique())
    eval_dates = pd.DatetimeIndex(sorted(all_dates))

    net_cfg = replace(BACKTEST, **eval_mod.REALISTIC)
    # Full grid defines the label windows; eval_dates only restricts the output.
    fwd_net = labels_mod.forward_returns_for_backtest(
        panel, rdates, net_cfg, emit_dates=eval_dates)
    permnos = pd.Index(sorted({p for s in scores.values()
                               for p in s.index.get_level_values("permno").unique()}))
    cache = bt_mod.build_backtest_cache(panel, eval_dates, cfg=net_cfg, permnos=permnos)
    log.info("shared inputs ready in %.0fs", time.time() - t0)

    rows = []
    for obj in OBJECTIVES:
        for w in WIDTHS:
            for a in CAPITALS:
                cfg = replace(BACKTEST, **{**eval_mod.REALISTIC,
                                           "long_pct": w, "short_pct": w,
                                           "weight_scheme": SCHEME,
                                           "initial_capital": float(a)})
                res = bt_mod.run_portfolio(panel, scores[obj], fwd_net, cfg=cfg,
                                           risk_cache=cache)
                pnl = res.pnl
                sr = float(pnl.mean() / pnl.std() * np.sqrt(PERIODS_PER_YEAR)) \
                    if len(pnl) > 1 and pnl.std() > 0 else float("nan")
                rows.append({"objective": obj, "width": w, "capital": a,
                             "net_ret_ann": float(pnl.mean() * PERIODS_PER_YEAR),
                             "net_sharpe": sr,
                             "avg_cost": float(res.costs.mean())})
                log.info("%s w=%.3f A=%.0e  net_ret %.4f  SR %.3f",
                         obj, w, a, rows[-1]["net_ret_ann"], sr)

    df = pd.DataFrame(rows)
    df.to_parquet(REP / "table_capacity.parquet", index=False)

    # Averages across the five objectives, and the closed-form break-even from
    # the base-case bridge components (impact scales as sqrt(A); everything
    # else is capital-invariant).
    cb = pd.read_parquet(REP / "table_cost_bridge.parquet")
    h = cb[(cb.arm == "int") & (cb.scheme == SCHEME) & (cb.objective != "xgb")]
    agg = df.groupby(["width", "capital"]).mean(numeric_only=True).reset_index()

    breakeven = {}
    for w in WIDTHS:
        hw = h[h.width == w]
        net0, imp0 = hw.net_ret_ann.mean(), hw.cost_impact_ann.mean()
        breakeven[w] = 1e6 * ((net0 + imp0) / imp0) ** 2
        # Cross-check the sqrt(A) law against the replayed grid at 100M.
        pred = net0 + imp0 - imp0 * np.sqrt(1e8 / 1e6)
        got = float(agg[(agg.width == w) & (agg.capital == 1e8)].net_ret_ann.iloc[0])
        if abs(pred - got) > 5e-4:
            log.warning("sqrt(A) closed form disagrees with replay at w=%.3f: "
                        "predicted %.4f, replayed %.4f", w, pred, got)
        else:
            log.info("sqrt(A) cross-check w=%.3f ok: predicted %.4f replayed %.4f",
                     w, pred, got)
        overtake = 1e6 * (hw.cost_spread_ann.mean() / imp0) ** 2
        log.info("w=%.3f  break-even A* = $%.0fM   impact>spread at $%.1fM",
                 w, breakeven[w] / 1e6, overtake / 1e6)

    def fmt_be(v: float) -> str:
        return rf"\${v/1e6:.0f} million" if v < 1e9 else rf"\${v/1e9:.2f} billion"

    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Capacity]{Net annualised Sharpe ratio by managed capital and traded "
         r"fraction, holding the frozen scores and \Cref{tab:costs} fixed, averaged "
         r"across the five inverse-normal neural objectives under inverse-volatility "
         r"weighting. Only impact varies with capital, scaling as $\sqrt{A}$ at fixed "
         r"weights, so the break-even row follows in closed form from the base case. "
         r"Participation is priced as if each rebalance trades in a single day.}",
         r"\label{tab:capacity}", r"\small",
         # At five widths the break-even row of dollar figures leaves almost no
         # margin at the default column padding, so it is narrowed here.
         r"\setlength{\tabcolsep}{4pt}",
         # Column count follows WIDTHS. Declaring it as a literal meant adding a
         # traded fraction produced a row with more cells than the preamble.
         r"\begin{tabular}{@{}l" + "r" * len(WIDTHS) + r"@{}}", r"\toprule",
         r"\textbf{Managed capital $A$} & "
         + " & ".join((rf"\textbf{{$\alpha = {w*100:g}\%$}}" if i == 0
                       else rf"\textbf{{${w*100:g}\%$}}")
                      for i, w in enumerate(WIDTHS))
         + r" \\", r"\midrule"]
    for a in CAPITALS:
        cells = []
        for w in WIDTHS:
            v = float(agg[(agg.width == w) & (agg.capital == a)].net_sharpe.iloc[0])
            cells.append(f"{v:.2f}")
        L.append(f"{CAP_LABELS[a]} & " + " & ".join(cells) + r" \\")
    L += [r"\midrule",
          r"Break-even $A$ & " + " & ".join(fmt_be(breakeven[w]) for w in WIDTHS) + r" \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "capacity.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote capacity.tex  (%.1f min total)", (time.time() - t0) / 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

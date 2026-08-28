"""Restrike the representation contrast and its decomposition at every stopping date.

The sample ends in November 2025, fifteen months after the family book's last
peak and with the drawdown of `sec:rob-drawdown` unrecovered. Nothing else in
the study reports a statistic against an alternative terminal date, so the
question of how much of the reported allocation between the two steps of the
decomposition is a property of that ending is not answerable from the frozen
tables. It is answerable from the frozen series: truncation is a prefix of an
already-computed return path, so the whole curve costs one pass and no refit.

The sweep is reported rather than one truncation. A single alternative endpoint
chosen because it is the pre-episode peak would be selected on the outcome, the
objection `sec:rob-drawdown` already carries about the episode window itself;
the curve over every stopping date is not, and the peak then reads as one
labelled point on it rather than as a result. Following the convention of
`sec:data-inference`, the standard errors travel with the point estimates as a
gauge of how sharply each step is resolved and no test is attached to them.

The floor of 120 months is the shortest window on which a Sharpe decomposition
of this kind is worth reading; below it the two steps are separated by less than
the noise in either.

Emits outputs/reports/endpoint_sensitivity.parquet and
thesis/master_thesis/tables/endpoint_sensitivity.tex.

Usage:  python scripts/build_endpoint_sensitivity.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import pooled_sharpe_difference_se  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("endpoint")

REP = ROOT / "outputs" / "reports"
RUNS = REP / "runs"
TEX = ROOT / "thesis" / "master_thesis" / "tables"

OBJECTIVES = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine")
ARMS = ("pct", "pct_scaled", "int")
CELL = "inverse_vol|0.1000"
PPY = 12.0
MIN_MONTHS = 120

# (baseline arm, treatment arm) for each contrast the decomposition names. The
# pooled estimator returns Sharpe(second) - Sharpe(first), so the baseline is
# passed first and the printed sign matches eq:delta-decomp.
CONTRASTS = {"total": ("pct", "int"),
             "scale": ("pct", "pct_scaled"),
             "shape": ("pct_scaled", "int")}


def load_series() -> dict[tuple[str, str], pd.DataFrame]:
    out: dict[tuple[str, str], pd.DataFrame] = {}
    for obj in OBJECTIVES:
        for arm in ARMS:
            p = RUNS / f"repr_mlp_{obj}__x_{arm}" / "evaluation_series.parquet"
            if not p.exists():
                raise SystemExit(f"missing {p}; run scripts/replay_evaluation.py first")
            out[(obj, arm)] = pd.read_parquet(p)
    return out


def sharpe(x: np.ndarray) -> float:
    return float(x.mean() / x.std(ddof=1) * np.sqrt(PPY))


def sweep(series) -> pd.DataFrame:
    index = series[(OBJECTIVES[0], "int")].index
    n = len(index)
    rows = []
    for t in range(MIN_MONTHS, n + 1):
        row = {"n_months": t, "stop_date": index[t - 1]}
        for regime in ("gross", "net"):
            col = f"{CELL}|{regime}"
            for name, (base, treat) in CONTRASTS.items():
                a = [series[(o, base)][col].values[:t] for o in OBJECTIVES]
                b = [series[(o, treat)][col].values[:t] for o in OBJECTIVES]
                delta, se, _ = pooled_sharpe_difference_se(a, b, periods_per_year=PPY)
                row[f"{name}_{regime}"] = delta
                row[f"{name}_t_{regime}"] = delta / se if se and se > 0 else np.nan
            for arm in ARMS:
                row[f"level_{arm}_{regime}"] = float(np.mean(
                    [sharpe(series[(o, arm)][col].values[:t]) for o in OBJECTIVES]))
        rows.append(row)
    return pd.DataFrame(rows)


def add_breakeven(df: pd.DataFrame, series) -> pd.DataFrame:
    """Break-even capital at each stopping date, on the closed form of build_capacity.

    Only the base-case net return is restruck. The impact charge is held at its
    full-sample value because it is a property of the traded notional and the
    ADV path rather than of the terminal date, and because the per-width impact
    component is a frozen artefact rather than something this sweep recomputes.
    """
    cb = pd.read_parquet(REP / "table_cost_bridge.parquet")
    h = cb[(cb.arm == "int") & (cb.scheme == "inverse_vol")
           & (cb.objective != "xgb") & (np.isclose(cb.width, 0.10))]
    imp0 = float(h.cost_impact_ann.mean())
    net_ann = []
    for t in df.n_months:
        r = np.mean([series[(o, "int")][f"{CELL}|net"].values[:t].mean() * PPY
                     for o in OBJECTIVES])
        net_ann.append(float(r))
    df = df.assign(net_ret_ann=net_ann, impact_ann=imp0)
    df["breakeven_usd"] = 1e6 * ((df.net_ret_ann + imp0) / imp0) ** 2
    return df


def _runs_of_larger_step(df: pd.DataFrame, regime: str) -> list[tuple]:
    """Maximal stretches of stopping dates over which the same step is larger."""
    larger = df[f"scale_{regime}"] > df[f"shape_{regime}"]
    out: list[list] = []
    for date, flag in zip(df.stop_date, larger):
        if not out or out[-1][2] != flag:
            out.append([date, date, bool(flag)])
        else:
            out[-1][1] = date
    return [tuple(r) for r in out]


def write_table(df: pd.DataFrame, marks: list[tuple[int, str]]) -> None:
    def col(t: int):
        return df[df.n_months == t].iloc[0]

    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[The decomposition against the stopping date]{The primary contrast "
         r"and the two steps of \eqref{eq:delta-decomp} restruck on the first $T$ "
         r"rebalances, pooled over the five neural objectives at the traded decile under "
         r"inverse-volatility sizing. August 2024 is the family book's last peak before "
         r"the episode of \Cref{sec:rob-drawdown} and is shown as a landmark, not as an "
         r"alternative headline: it is located from the outcome, and the statement the "
         r"section makes rests on the whole sweep. The figure in parentheses is the ratio "
         r"of the estimate to its pooled HAC delta-method standard error, carried as a "
         r"gauge of how sharply each step is resolved; following "
         r"\Cref{sec:data-inference} no test is attached to a truncation. The break-even "
         r"row restrikes the base-case net return of \Cref{tab:capacity} and holds the "
         r"impact charge at its full-sample value.}",
         r"\label{tab:endpoint-sensitivity}", r"\small",
         r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{@{}ll" + "r" * len(marks) + r"@{}}", r"\toprule",
         r"& & " + " & ".join(rf"\textbf{{{lab}}}" for _, lab in marks) + r" \\",
         r"& & " + " & ".join(rf"$T={t}$" for t, _ in marks) + r" \\",
         r"\midrule"]
    blocks = [("Gross", "gross"), ("Net", "net")]
    labels = [("total", r"$\Delta^{\text{repr}}$"),
              ("scale", r"$\Delta^{\text{scale}}$"),
              ("shape", r"$\Delta^{\text{shape}}$")]
    for i, (head, regime) in enumerate(blocks):
        if i:
            L.append(r"\midrule")
        for j, (key, lab) in enumerate(labels):
            cells = []
            for t, _ in marks:
                r = col(t)
                cells.append(f"${r[f'{key}_{regime}']:+.3f}$ ({r[f'{key}_t_{regime}']:.2f})")
            L.append(f"{head if j == 0 else '':<6} & {lab} & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    L.append(r"Capital & Break-even & "
             + " & ".join(rf"\${col(t).breakeven_usd/1e6:.0f} million" for t, _ in marks)
             + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "endpoint_sensitivity.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote endpoint_sensitivity.tex")


def main() -> int:
    series = load_series()
    df = sweep(series)
    df = add_breakeven(df, series)
    df.to_parquet(REP / "endpoint_sensitivity.parquet")
    log.info("swept %d stopping dates, %s to %s", len(df),
             df.stop_date.iloc[0].date(), df.stop_date.iloc[-1].date())

    n = int(df.n_months.max())
    peak = int(df.n_months[df.stop_date == df.stop_date[df.n_months == 257].iloc[0]].iloc[0])
    write_table(df, [(peak, "Aug 2024"), (264, "Mar 2025"), (n, "Full sample")])

    for regime in ("gross", "net"):
        for a, b, scale_larger in _runs_of_larger_step(df, regime):
            span = int(((df.stop_date >= a) & (df.stop_date <= b)).sum())
            log.info("%-5s %s..%s (%3d dates): %s larger", regime,
                     a.date(), b.date(), span, "scale" if scale_larger else "shape")
        lo, hi = df[f"total_{regime}"].min(), df[f"total_{regime}"].max()
        log.info("%-5s total contrast over the sweep: %+.3f to %+.3f, min |t| %.2f",
                 regime, lo, hi, df[f"total_t_{regime}"].abs().min())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Chapter tables that accompany the generated figures.

Emits the two tables whose content is the same evidence the figures display, so
that the numbers a reader wants to quote are available in text form and cannot
drift from the plots:

  tables/width_gross.tex        gross performance across the traded-fraction grid
                                under both weighting schemes (ch. 6)
  tables/drawdown_episode.tex   anatomy of the worst common drawdown, gross and
                                net, with cross-specification commonality (ch. 8)

`width_gross` is averaged across the five neural objectives within the
inverse-normal arm, which is the specification carried forward, and excludes
the tree control because it is not a member of that comparison family.
`drawdown_episode` is a statement about the family as a whole, so its book is
the equally weighted average of all twelve sweep specifications -- the tree
control included, matching \\Cref{fig:equity-drawdown} -- while its two arm
rows average the five neural books within each arm.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import earned_month, on_earned_month   # noqa: E402
from src import inference as inf                        # noqa: E402
REP = ROOT / "outputs" / "reports"
RUNS = REP / "runs"
TEX = ROOT / "thesis" / "master_thesis" / "tables"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("chapter-tables")

# Bootstrap settings of the primary endpoint (build_result_tables.N_BOOT and the
# seed of representation_inference). Any table that re-estimates a quantity the
# endpoint already owns must use these, or it prints a second interval for one
# number.
ENDPOINT_N_BOOT = 4000
ENDPOINT_SEED = 11

NEURAL = ["ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine"]
ARMS = ["pct", "int"]
ARM_LAB = {"pct": "Percentile", "int": "Inverse-normal"}
_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven",
         "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
         "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
         "eighty", "ninety")


def numword(n: int) -> str:
    """Spelled-out count for caption prose, so the text tracks the actual census.

    This was a lookup table holding only the values the prose happened to need,
    so any count outside it printed as a numeral in the middle of spelled-out
    text. Widening the traded-fraction grid did exactly that to the exploratory
    family size, which is the drift these counts are read from the run to
    prevent, so the whole range is spelled instead.
    """
    n = int(n)
    if 0 <= n < 20:
        return _ONES[n]
    if 20 <= n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    if n == 100:
        return "one hundred"
    return str(n)


def n_obs() -> int:
    """Out-of-sample rebalances in the evaluated series, read from the artifacts.

    Read rather than written into the captions, so that extending the sample --
    as scoring the short final walk-forward block does -- cannot leave a caption
    quoting a count its own table no longer has.
    """
    for name in (cell(o, a) for o in NEURAL + ["xgb"] for a in ARMS):
        p = RUNS / name / "evaluation_series.parquet"
        if p.exists():
            return int(len(pd.read_parquet(p)))
    raise SystemExit(f"no evaluation series under {RUNS}: cannot size the captions")


def cell(obj: str, arm: str) -> str:
    return f"repr_xgb_ranknet__x_{arm}" if obj == "xgb" else f"repr_mlp_{obj}__x_{arm}"


def family_books() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gross and net monthly return series for the sweep specifications.

    The census is enumerated, not globbed. `repr_*` also matches the linear
    anchors, the sqrt(12) scale-placebo cells, and any `<name>_2` directory left
    behind by a crashed re-run -- none of which are members of the comparison
    family, and all of which were silently averaged into the family book and
    into its pairwise correlations. This is the same census
    `build_figures.load_series()` draws, so the table and the equity-drawdown
    figure describe one episode rather than two.
    """
    g, n = {}, {}
    for obj in NEURAL + ["xgb"]:
        for arm in ARMS:
            name = cell(obj, arm)
            p = RUNS / name / "evaluation_series.parquet"
            if not p.exists():
                log.warning("missing book: %s", name)
                continue
            s = pd.read_parquet(p)
            g[name], n[name] = s["pnl_gross"], s["pnl_net"]
    if not g:
        raise SystemExit(f"no sweep books found under {RUNS}")
    G, N = pd.DataFrame(g).sort_index(), pd.DataFrame(n).sort_index()
    # Books that cover different months would change the census mid-sample
    # without saying so: DataFrame.mean skips NaN, so the family book would
    # quietly become an eleven-book average on the dates one book is missing
    # while the caption still claims twelve. Restrict to the dates every
    # specification covers, and report it when that bites.
    common = G.dropna(how="any").index.intersection(N.dropna(how="any").index)
    if len(common) < len(G.index):
        gaps = G.index.difference(common)
        log.warning("books disagree on %d date(s) (%s to %s); the family book is "
                    "restricted to the %d dates all %d specifications cover",
                    len(gaps), f"{gaps.min():%Y-%m}", f"{gaps.max():%Y-%m}",
                    len(common), G.shape[1])
        G, N = G.loc[common], N.loc[common]
    log.info("family book: %d specifications, %d dates", G.shape[1], G.shape[0])
    return G, N


def width_table(lev: pd.DataFrame) -> None:
    d = lev[(lev.objective.isin(NEURAL)) & (lev.arm == "int") & (lev.regime == "gross")]
    g = (d.groupby(["scheme", "width"])
           [["sharpe", "ret_ann_scaled_expost", "vol_ann", "mdd_scaled_expost",
             "turnover", "n_long"]].mean())
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Gross performance across tail widths]{Gross performance across the "
         r"traded-fraction grid under both weighting schemes, averaged across the five "
         r"neural objectives in the inverse-normal arm. \textbf{Two bases share this "
         r"table.} Return and maximum drawdown are stated on the book rescaled to $15\%$ "
         r"annualised volatility (\Cref{sec:rep-estimands}), so that widths are "
         r"comparable at a common risk target; volatility is the \emph{realised} figure, "
         r"which is the quantity that differs across widths and would be $15\%$ in every "
         r"row if it were normalised too. Return divided by volatility is therefore not "
         r"the Sharpe ratio in the column beside it: the raw return is Sharpe $\times$ "
         r"realised volatility. Sharpe and turnover are invariant to the normalisation. "
         r"Turnover is one-side net per rebalance. Names is the realised count per "
         r"side, not an effective count: under inverse-volatility sizing the "
         r"concentration-adjusted figure is strictly smaller.}",
         r"\label{tab:width-gross}", r"\small",
         r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
         r"& & & & \multicolumn{1}{c}{\footnotesize at $15\%$ vol} & "
         r"\multicolumn{1}{c}{\footnotesize realised} & "
         r"\multicolumn{1}{c}{\footnotesize at $15\%$ vol} & \\",
         r"\textbf{Weighting} & \textbf{$\alpha$} & \textbf{Names} & "
         r"\textbf{Sharpe} & \textbf{Return} & \textbf{Vol.} & \textbf{Max DD} & "
         r"\textbf{Turnover} \\", r"\midrule"]
    for i, (scheme, lab) in enumerate([("equal", "Equal"), ("inverse_vol", r"Inverse-vol.\ ")]):
        if i:
            L.append(r"\midrule")
        for j, w in enumerate([0.20, 0.10, 0.05, 0.025, 0.01]):
            if (scheme, w) not in g.index:
                continue
            r = g.loc[(scheme, w)]
            name = lab if j == 0 else ""
            L.append(f"{name} & {w*100:g}\\% & {r.n_long:.0f} & {r.sharpe:.3f} & "
                     f"{r.ret_ann_scaled_expost*100:.1f}\\% & {r.vol_ann*100:.1f}\\% & "
                     f"{-r.mdd_scaled_expost*100:.1f}\\% & {r.turnover:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "width_gross.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote width_gross.tex")


def drawdown_table() -> None:
    G, N = family_books()

    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Anatomy of the worst common drawdown]{The deepest drawdown of the "
         r"equally weighted family book, then measured on each arm. Depth is "
         r"peak-to-trough on the \emph{raw} series, so the arms are compared at the risk "
         r"each actually ran; duration counts months from peak to trough. Correlations "
         r"are the mean pairwise figure across the "
         + numword(G.shape[1]) + r" sweep "
         r"specifications. The gross and net episodes are different events and are not "
         r"forced onto a common window.}",
         r"\label{tab:drawdown-episode}", r"\small",
         r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r"& \multicolumn{2}{c}{\textbf{Gross}} & \multicolumn{2}{c}{\textbf{Net}} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"& Depth & Duration & Depth & Duration \\", r"\midrule"]

    rec: dict = {}
    windows = {}
    for lbl, M in (("gross", G), ("net", N)):
        fam = M.mean(axis=1)
        c = (1 + fam).cumprod()
        dd = c / c.cummax() - 1
        tr = dd.idxmin()
        pk = c.loc[:tr].idxmax()
        back = dd.loc[tr:][dd.loc[tr:] >= -1e-9]
        # The episode runs from the return AFTER the peak stamp through the
        # trough stamp, so the first row of `loc[pk:tr]` is the last winning
        # month and must not count toward the episode correlation.
        cor = M.loc[pk:tr].iloc[1:].corr().values
        cfs = M.corr().values
        iu = np.triu_indices_from(cor, 1)
        windows[lbl] = (pk, tr)
        # Reported months are the months the returns were EARNED in: the equity
        # high stamped at `pk` is reached at the end of the month after `pk`.
        e_pk, e_tr = earned_month(pd.DatetimeIndex([pk, tr]))
        rec[lbl] = {"peak": f"{e_pk:%Y-%m}", "trough": f"{e_tr:%Y-%m}",
                    "depth": float(dd.min()), "months": int(len(c.loc[pk:tr]) - 1),
                    "recovered": (f"{earned_month(pd.DatetimeIndex([back.index[0]]))[0]:%Y-%m}"
                                  if len(back) else None),
                    "corr_episode": float(cor[iu].mean()),
                    "corr_full": float(cfs[iu].mean())}

    def arm_depth(M, arm, pk, tr):
        cols = [c for c in M.columns if c.endswith(f"__x_{arm}") and "xgb" not in c]
        r = M[cols].mean(axis=1)
        c = (1 + r).cumprod().loc[pk:tr]
        return (c / c.cummax() - 1).min(), len(c) - 1

    for arm in ARMS:
        vals = []
        for lbl, M in (("gross", G), ("net", N)):
            pk, tr = windows[lbl]
            d, m = arm_depth(M, arm, pk, tr)
            vals += [f"{d*100:.1f}\\%", f"{m}"]
        L.append(f"{ARM_LAB[arm]} & " + " & ".join(vals) + r" \\")
    pk, tr = windows["gross"]
    dg, mg = arm_depth(G, "int", pk, tr)
    L.append(r"\midrule")
    L.append(f"Family book & {rec['gross']['depth']*100:.1f}\\% & {rec['gross']['months']} "
             f"& {rec['net']['depth']*100:.1f}\\% & {rec['net']['months']} \\\\")
    L.append(r"\addlinespace")
    L.append(f"Episode & \\multicolumn{{2}}{{r}}{{{rec['gross']['peak']} to "
             f"{rec['gross']['trough']}}} & \\multicolumn{{2}}{{r}}"
             f"{{{rec['net']['peak']} to {rec['net']['trough']}}} \\\\")
    L.append(f"Recovered by & \\multicolumn{{2}}{{r}}{{{rec['gross']['recovered'] or 'not in sample'}}} "
             f"& \\multicolumn{{2}}{{r}}{{{rec['net']['recovered'] or 'not in sample'}}} \\\\")
    L.append(f"Mean pairwise corr., episode & \\multicolumn{{2}}{{r}}"
             f"{{{rec['gross']['corr_episode']:.3f}}} & \\multicolumn{{2}}{{r}}"
             f"{{{rec['net']['corr_episode']:.3f}}} \\\\")
    L.append(f"Mean pairwise corr., full sample & \\multicolumn{{2}}{{r}}"
             f"{{{rec['gross']['corr_full']:.3f}}} & \\multicolumn{{2}}{{r}}"
             f"{{{rec['net']['corr_full']:.3f}}} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "drawdown_episode.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    (REP / "drawdown_episode.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    log.info("wrote drawdown_episode.tex")
    print(json.dumps(rec, indent=2))


REGIMES = [
    ("Pre-crisis expansion", "2003--2007", "2003-01", "2007-12"),
    ("Global financial crisis and aftermath", "2008--2012", "2008-01", "2012-12"),
    ("Low-rate, large-cap growth", "2013--2019", "2013-01", "2019-12"),
    ("COVID shock and recovery", "2020--2021", "2020-01", "2021-12"),
    ("Inflation and rate shock", "2022", "2022-01", "2022-12"),
    ("Concentration", "2023--2025", "2023-01", "2025-12"),
]


def subperiod_table() -> None:
    """Six-regime performance for the carried-forward specification.

    Computed from the stored per-date series rather than from the three-way
    split in table_subperiods.parquet, because the regime definitions in the
    chapter are finer than that file's. The leg attribution columns are not
    included: the per-leg series are produced by the replay and are not part of
    these run artefacts, so reporting them here would mean inventing them.
    """
    g, n = {}, {}
    for p in sorted(RUNS.glob("repr_mlp_*__x_int/evaluation_series.parquet")):
        s = pd.read_parquet(p)
        g[p.parent.name], n[p.parent.name] = s["pnl_gross"], s["pnl_net"]
    G, N = pd.DataFrame(g).mean(axis=1), pd.DataFrame(n).mean(axis=1)

    def stats(r: pd.Series) -> dict:
        # dropna first: `len(r)` feeds the geometric annualisation while
        # `prod`/`std` skip NaNs, and `cumprod` propagates one forward and
        # truncates the drawdown path from that point on.
        r = r.dropna()
        if len(r) < 2:
            return {}
        c = (1 + r).cumprod()
        return {"n": len(r), "ret": (1 + r).prod() ** (12 / len(r)) - 1,
                "vol": r.std(ddof=1) * np.sqrt(12),
                "sharpe": r.mean() / r.std(ddof=1) * np.sqrt(12),
                "mdd": (c / c.cummax() - 1).min(),
                "pos": (r > 0).mean()}

    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Subperiod performance]{Performance by regime for the equally "
         r"weighted composite of the five neural inverse-normal books, at the headline "
         r"width and weighting. Compositing first diversifies objective-specific "
         r"noise, so the composite's full-sample Sharpe ($1.59$) exceeds the average "
         r"of the five ($1.471$, \Cref{tab:benchmark}); they are different objects. "
         r"Return is compounded while volatility and both Sharpe ratios use arithmetic "
         r"monthly moments, so Return over Vol.\ does not reproduce SR gross. None of "
         r"these figures is tested.}",
         r"\label{tab:subperiods}", r"\scriptsize",
         r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
         r"\textbf{Regime} & \textbf{Window} & \textbf{Mths} & \textbf{Return} & "
         r"\textbf{Vol.} & \textbf{SR gross} & \textbf{SR net} & \textbf{\% pos.} \\",
         r"\midrule"]
    # Regime bounds are calendar windows, so they must be applied to the month
    # each return was EARNED in, not to the rebalance that formed the book.
    Ge, Ne = on_earned_month(G), on_earned_month(N)
    for name, win, lo, hi in REGIMES:
        rg, rn = Ge.loc[lo:hi], Ne.loc[lo:hi]
        a, b = stats(rg), stats(rn)
        if not a:
            continue
        L.append(f"{name} & {win} & {a['n']} & {a['ret']*100:.1f}\\% & "
                 f"{a['vol']*100:.1f}\\% & {a['sharpe']:.2f} & {b['sharpe']:.2f} & "
                 f"{a['pos']*100:.0f}\\% \\\\")
    a, b = stats(G), stats(N)
    L += [r"\midrule",
          f"Full sample & 2003--2025 & {a['n']} & {a['ret']*100:.1f}\\% & "
          f"{a['vol']*100:.1f}\\% & {a['sharpe']:.2f} & {b['sharpe']:.2f} & "
          f"{a['pos']*100:.0f}\\% \\\\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "subperiods.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote subperiods.tex")

    # the shape contrast within each regime, for the text
    pc = {}
    for p in sorted(RUNS.glob("repr_mlp_*__x_pct/evaluation_series.parquet")):
        pc[p.parent.name] = pd.read_parquet(p)["pnl_gross"]
    P = pd.DataFrame(pc).mean(axis=1)
    Pe = on_earned_month(P)
    print("\nshape contrast in gross Sharpe, by regime")
    for name, win, lo, hi in REGIMES:
        a, b = stats(Pe.loc[lo:hi]), stats(Ge.loc[lo:hi])
        if a and b:
            print(f"  {win:<12} pct {a['sharpe']:+.2f}  int {b['sharpe']:+.2f}  "
                  f"delta {b['sharpe'] - a['sharpe']:+.2f}")


OBJ_LAB = {"ranknet": "RankNet", "lambdarankic": "LambdaRankIC",
           "margin": "Margin ranking", "soft_spearman": "Soft-Spearman",
           "rankcosine": "RankCosine"}
ARM_FULL = {"pct": "Percentile", "placebo": "Scale-matched",
            "int": "Inverse-normal"}
REP_ARMS = ["pct", "placebo", "int"]
PLACEBO_DIR = "pct_scaled"


def _placebo_levels() -> dict:
    """Headline gross levels for the scale-matched cells, read straight from disk.

    `table_levels.parquet` is built from the two base arms and is consumed by six
    other builders, so the third arm is loaded here instead of widened into it. A
    row added upstream would have propagated into every width, weighting and cost
    table that groups over `arm`.
    """
    out = {}
    for obj in NEURAL:
        p = RUNS / f"repr_mlp_{obj}__x_{PLACEBO_DIR}" / "summary.json"
        if not p.exists():
            continue
        grid = json.loads(p.read_text(encoding="utf-8")).get(
            "evaluation", {}).get("grid", {})
        cellg = grid.get("inverse_vol|0.1000", {}).get("gross")
        if cellg:
            out[obj] = cellg
    return out


def representation_tables(lev: pd.DataFrame, inf: dict) -> None:
    """The two headline tables of chapter 5, regenerated from the run artefacts.

    Emitting them from the same files the inference reads is what keeps table and
    estimate in step when the sweep is re-run.
    """
    d = lev[(lev.scheme == "inverse_vol") & (lev.width == 0.10)
            & (lev.regime == "gross") & (lev.objective.isin(NEURAL))]
    d = d.set_index(["objective", "arm"])
    plc = _placebo_levels()
    arms = REP_ARMS if len(plc) == len(NEURAL) else ARMS
    if arms is ARMS:
        log.warning("scale-matched cells absent; tab:rep-primary falls back to two arms")

    def row(o, a):
        """(sharpe, raw return, raw vol, raw mdd, turnover) for one cell."""
        if a == "placebo":
            c = plc[o]
            return (c["raw_Sharpe"], c["raw_E[Returns]"], c["raw_Volatility"],
                    c["raw_MDD"], c["turnover"])
        r = d.loc[(o, a)]
        return (r.sharpe, r.ret_ann, r.vol_ann, r.mdd, r.turnover)

    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Representation levels by objective]{Gross long-short performance by "
         r"objective and arm at decile width, over the "
         rf"${n_obs()}$ monthly out-of-sample rebalances from April 2003 to November "
         r"2025 on the top-\num{1000} United States universe. "
         r"Every figure is the \emph{raw} book: "
         r"return, volatility and drawdown carry no volatility normalisation, the "
         r"realised risk being one of the quantities measured here. Turnover is one-side "
         r"net per rebalance. Cells share the universe, label, folds, seeds and "
         r"portfolio rules, and differ only in the encoding of the feature ranks.}",
         r"\label{tab:rep-primary}", r"\small",
         r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r"\textbf{Objective} & \textbf{Arm} & \textbf{Sharpe} & \textbf{Return} & "
         r"\textbf{Volatility} & \textbf{Max DD} & \textbf{Turnover} \\", r"\midrule"]
    for i, o in enumerate(NEURAL):
        if i:
            L.append(r"\midrule")
        for j, a in enumerate(arms):
            sr, ret, vol, mdd, to = row(o, a)
            L.append(f"{OBJ_LAB[o] if j == 0 else '':<15} & {ARM_FULL[a]:<21} & "
                     f"{sr:.3f} & {ret*100:.2f}\\% & {vol*100:.2f}\\% & "
                     f"{-abs(mdd)*100:.2f}\\% & {to:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "rep_primary.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    sec = inf["representation"]["gross"]["secondary"]
    pri = inf["representation"]["gross"]["primary"]
    M = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Paired representation contrasts]{Paired Sharpe differences and "
         rf"their inference, computed on the ${n_obs()}$ monthly rebalances of "
         r"April 2003 to November 2025. $\Delta^{\text{repr}}$ is the inverse-normal minus "
         r"percentile contrast of \eqref{eq:delta-decomp}. Standard errors are "
         r"Ledoit--Wolf HAC, intervals $\pm 1.96$ of them, $p_{\text{HAC}}$ the "
         r"unadjusted two-sided value and $p_{\text{RW}}$ the Romano--Wolf stepdown "
         r"over the five objectives. The pooled row is the primary endpoint, carries a "
         r"studentised bootstrap interval, and needs no multiplicity adjustment.}",
         r"\label{tab:rep-delta}", r"\small",
         r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
         r"\textbf{Objective} & \textbf{Contrast} & \textbf{$\Delta$SR} & "
         r"\textbf{95\% CI} & \textbf{$p_{\text{HAC}}$} & \textbf{$p_{\text{RW}}$} \\",
         r"\midrule"]
    for o in NEURAL:
        v = sec["shape"][o]
        e, se, t = v["delta_sharpe"], v["se"], v["t"]
        p = 2 * (1 - norm.cdf(abs(t)))
        M.append(f"{OBJ_LAB[o]:<15} & Total & ${e:+.3f}$ & "
                 f"$[{e-1.96*se:+.3f},\\,{e+1.96*se:+.3f}]$ & "
                 f"{p:.3f} & {v['p_romano_wolf']:.3f} \\\\")
    p = pri["pooled_shape"]
    M.append(r"\addlinespace")
    M.append(f"\\textbf{{Pooled}} & Total & $\\mathbf{{{p['delta_sharpe']:+.3f}}}$ & "
             f"$[{p['ci_low']:+.3f},\\,{p['ci_high']:+.3f}]$ & "
             f"{p['p_studentised']:.3f} & --- \\\\")
    M += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "rep_delta.tex").write_text("\n".join(M) + "\n", encoding="utf-8")
    log.info("wrote rep_primary.tex and rep_delta.tex")


def mechanism_table() -> None:
    """Seed dispersion, arm agreement, and portfolio agreement for the shape contrast.

    Every column is recomputed from the stored run artefacts, so the table cannot
    fall behind a rebuild of the panel.
    """
    OBJ_LAB = {"ranknet": "RankNet", "lambdarankic": "LambdaRankIC",
               "margin": "Margin ranking", "soft_spearman": "Soft-Spearman",
               "rankcosine": "RankCosine"}
    # All three arms. The scale-matched arm is the larger half of the contrast, so
    # whether its book sits nearer the percentile arm or the inverse-normal one is
    # evidence about the mechanism and not a placebo check; the two step-wise score
    # correlations are what answer it.
    MECH_ARMS = ("pct", "pct_scaled", "int")
    agg = json.loads((REP / "sweep_aggregate.json").read_text())

    def agreement(o, arm_a, arm_b):
        """Mean within-date Spearman score correlation and traded-decile overlap."""
        a = pd.read_parquet(RUNS / f"repr_mlp_{o}__x_{arm_a}" / "scores.parquet")[["score"]]
        b = pd.read_parquet(RUNS / f"repr_mlp_{o}__x_{arm_b}" / "scores.parquet")[["score"]]
        j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner").dropna()
        sc, ov = [], []
        for _, gd in j.groupby(level="rebalance_date"):
            sc.append(gd["score_a"].corr(gd["score_b"], method="spearman"))
            k = max(int(round(0.10 * len(gd))), 1)
            ov.append(len(set(gd.nlargest(k, "score_a").index)
                          & set(gd.nlargest(k, "score_b").index)) / k)
        return float(np.mean(sc)), float(np.mean(ov))

    rows = []
    for o in NEURAL:
        disp = {}
        for arm in MECH_ARMS:
            d = pd.read_parquet(RUNS / f"repr_mlp_{o}__x_{arm}" / "score_dispersion_by_date.parquet")
            disp[arm] = float(d["rank_pct_std_mean"].mean())
        sc_ps, _ = agreement(o, "pct", "pct_scaled")
        sc_si, _ = agreement(o, "pct_scaled", "int")
        sc, ov = agreement(o, "pct", "int")
        rc = agg["contrasts"][o]["shape"]["gross"]["return_correlation"]
        rows.append((OBJ_LAB[o], disp["pct"], disp["pct_scaled"], disp["int"],
                     sc_ps, sc_si, sc, ov, float(rc)))
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Representation mechanism diagnostics]{Agreement between the arms, "
         r"by objective, across the three encodings of \Cref{tab:arms}: percentile "
         r"(pct), scale-matched (s.m.) and inverse-normal (int). Seed dispersion is "
         r"the cross-sectional mean of the per-name standard deviation of rank "
         r"percentile across the five seeds. Score correlation is the mean "
         r"within-date Spearman correlation between two arms' ensemble scores, "
         r"reported for each step of \eqref{eq:delta-decomp} and for the total. "
         r"Overlap is the share of names common to the two arms' long deciles and return "
         r"correlation is between the monthly series, both for the total contrast at "
         r"the headline configuration, gross.}",
         r"\label{tab:rep-mechanism}", r"\footnotesize",
         r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r"& \multicolumn{3}{c}{\textbf{Seed dispersion}} & "
         r"\multicolumn{3}{c}{\textbf{Score correlation}} & "
         r"\multicolumn{2}{c}{\textbf{Total contrast}} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}",
         r"\textbf{Objective} & pct & s.m. & int & "
         r"pct--s.m. & s.m.--int & pct--int & "
         r"\textbf{Overlap} & \textbf{Ret. corr.} \\",
         r"\midrule"]
    for nm, dp, dm, di, sc_ps, sc_si, sc, ov, rc in rows:
        L.append(f"{nm:<15s} & {dp:.4f} & {dm:.4f} & {di:.4f} & "
                 f"{sc_ps:.3f} & {sc_si:.3f} & {sc:.3f} & {ov:.3f} & {rc:.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "rep_mechanism.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote rep_mechanism.tex")
    print("\nmechanism diagnostics (for the section text)")
    print(f"  score corr pct-s.m.  {min(r[4] for r in rows):.3f} to {max(r[4] for r in rows):.3f}")
    print(f"  score corr s.m.-int  {min(r[5] for r in rows):.3f} to {max(r[5] for r in rows):.3f}")
    print(f"  score corr pct-int   {min(r[6] for r in rows):.3f} to {max(r[6] for r in rows):.3f}")
    print(f"  overlap              {min(r[7] for r in rows):.3f} to {max(r[7] for r in rows):.3f}")
    print(f"  return corr          {min(r[8] for r in rows):.2f} to {max(r[8] for r in rows):.2f}")
    for nm, dp, dm, di, *_ in rows:
        print(f"  dispersion {nm:<15s} pct {dp:.4f}  s.m. {dm:.4f}  int {di:.4f}"
              f"   (int/pct {100*(di/dp-1):+5.1f}%)")




def exploratory_macros(inf: dict, lev: pd.DataFrame) -> None:
    """Family sizes and significance counts as macros, so the prose cannot drift.

    These counts change whenever the width grid changes: adding one traded
    fraction adds one comparison per objective per arm to the width family and
    makes Benjamini--Hochberg fractionally stricter on every other member. They
    were quoted as literals in four places, which is a standing invitation to a
    stale number, so the prose now reads them from here.
    """
    tests = inf.get("exploratory", {}).get("tests", {})
    if not isinstance(tests, dict) or not tests:
        log.warning("no exploratory tests in results_inference.json; "
                    "skipping exploratory_macros")
        return
    n, sig = {}, {}
    for key, v in tests.items():
        fam = key.split("::", 1)[0]
        n[fam] = n.get(fam, 0) + 1
        if isinstance(v, dict) and v.get("p_bh", 1.0) < 0.10:
            sig[fam] = sig.get(fam, 0) + 1

    def word(x: int) -> str:
        # Zero reads "none" here because every caller is a significance count
        # in a sentence of the form "none of the fifteen".
        return "none" if x == 0 else numword(x)

    L = [r"% generated by scripts/build_chapter_tables.py -- do not edit"]
    for fam, cmd in (("width", "Width"), ("weighting", "Weight"), ("netting", "Net")):
        L.append(rf"\newcommand{{\Expl{cmd}N}}{{{word(n.get(fam, 0))}}}")
        L.append(rf"\newcommand{{\Expl{cmd}Sig}}{{{word(sig.get(fam, 0))}}}")
    L.append(rf"\newcommand{{\ExplFamilyN}}{{{word(sum(n.values()))}}}")

    # The traded fractions, and which one carries the best pooled gross Sharpe.
    # "The decile is the best of the four" was a literal too, and it stops being
    # true the moment a wider fraction is added and wins.
    # Same population as tab:width-gross: the carried-forward inverse-normal
    # arm. Averaging over the three arms instead mixes the treatment into the
    # width comparison, and on this grid the two populations disagree about
    # which fraction wins, so the prose and the table it cites diverged.
    d = lev[(lev.regime == "gross") & (lev.objective.isin(NEURAL))
            & (lev.arm == "int")]
    widths = sorted(d.width.unique(), reverse=True)
    for regime, stem in (("gross", "BestGrossWidth"), ("net", "BestNetWidth")):
        r = lev[(lev.regime == regime) & (lev.objective.isin(NEURAL))
                & (lev.arm == "int")]
        best = {}
        for scheme in ("inverse_vol", "equal"):
            g = r[r.scheme == scheme].groupby("width").sharpe.mean()
            if len(g):
                best[scheme] = g.idxmax()
        if not best:
            continue
        agree = len(set(best.values())) == 1
        w = best.get("inverse_vol", list(best.values())[0])
        L.append(rf"\newcommand{{\{stem}}}{{{w*100:g}\%}}")
        if stem == "BestGrossWidth":
            # The net sentence states the agreement in words ("the two
            # schemes agree on ..."), so a macro saying the same thing
            # would be printed twice or not at all.
            L.append(r"\newcommand{\%sAgrees}{%s}"
                     % (stem, "both weighting schemes" if agree
                        else "the inverse-volatility scheme"))
    # Pooled Sharpe level per arm under each training schedule. tab:controls
    # Panel B reports how much the CONTRAST gives up when each cell trains to
    # its own optimum; it cannot show which arm gives it up, and the two are
    # different findings. sec:concl-limits reads the split, so it needs a
    # producer rather than a figure lifted off the run directories.
    for reg in ("gross", "net"):
        for arm in ARMS:
            for sched, stem in (("repr", "Fixed"), ("cm", "Conv")):
                vals = []
                for obj in NEURAL:
                    p = RUNS / f"{sched}_mlp_{obj}__x_{arm}" / "summary.json"
                    if p.exists():
                        g = json.loads(p.read_text(encoding="utf-8"))["evaluation"]["grid"]
                        v = g.get("inverse_vol|0.1000", {}).get(reg, {}).get("raw_Sharpe")
                        if v is not None:
                            vals.append(float(v))
                if len(vals) == len(NEURAL):
                    name = f"Cm{stem}{arm.capitalize()}{reg.capitalize()}"
                    L.append(rf"\newcommand{{\{name}}}{{{np.mean(vals):.3f}}}")

    (TEX / "exploratory_macros.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote exploratory_macros.tex (width %s/%s, family %s, best gross %s)",
             sig.get("width", 0), n.get("width", 0), sum(n.values()),
             best.get("inverse_vol"))


EP_MACRO = {("ranknet", "int"): "EpRankNetInt", ("ranknet", "pct"): "EpRankNetPct",
            ("lambdarankic", "int"): "EpLambdaRankICInt",
            ("lambdarankic", "pct"): "EpLambdaRankICPct",
            ("margin", "int"): "EpMarginInt", ("margin", "pct"): "EpMarginPct",
            ("soft_spearman", "int"): "EpSoftSpearmanInt",
            ("soft_spearman", "pct"): "EpSoftSpearmanPct",
            ("rankcosine", "int"): "EpRankCosineInt",
            ("rankcosine", "pct"): "EpRankCosinePct"}


def episode_macros() -> None:
    """Calendar-2025 return of each cell, on the volatility-normalised book.

    Chapter 5 quotes these ten figures in prose and Chapter 8 quotes their range.
    They had no producer: the numbers were computed outside the repository, and
    they sliced the year on the REBALANCE STAMP rather than on the month the
    return was earned. `metrics.earned_month` exists to forbid exactly that --
    "any calendar slicing ... per-year buckets ... must be done on this
    re-stamped index, or every boundary lands one month late" -- and slicing on
    the stamp gives an eleven-month window running February to December,
    labelled as a calendar year. Every one of the ten moved when this was
    corrected; none of the five orderings the sentence asserts did.

    The normalisation is the same one `_summarise` applies: scale the whole
    series so its realised volatility is `vol_target`, then compound. Sharpe is
    invariant to it, the level is not, which is why the level needs a macro
    rather than a sentence.
    """
    from src.config import BACKTEST as _BT
    target = float(_BT.vol_target)
    L = [r"% generated by scripts/build_chapter_tables.py -- do not edit",
         rf"% calendar-2025 return on the {target:.0%}-volatility book, sliced on the "
         r"earned month"]
    vals: dict[tuple[str, str], float] = {}
    for (obj, arm), name in EP_MACRO.items():
        p = RUNS / cell(obj, arm) / "evaluation_series.parquet"
        if not p.exists():
            log.warning("episode_macros: no series for %s/%s", obj, arm)
            continue
        s = pd.read_parquet(p)["inverse_vol|0.1000|gross"].dropna()
        vol = float(s.std(ddof=1)) * np.sqrt(12)
        if not np.isfinite(vol) or vol <= 0:
            log.warning("episode_macros: degenerate volatility for %s/%s", obj, arm)
            continue
        scaled = on_earned_month(s * (target / vol))
        y = scaled[scaled.index.year == 2025]
        v = float((1.0 + y).prod() - 1.0)
        vals[(obj, arm)] = v
        L.append(rf"\newcommand{{\{name}}}{{{v*100:.2f}\%}}")
    if not vals:
        log.warning("episode_macros: nothing written")
        return
    lo, hi = min(vals.values()), max(vals.values())
    L.append(rf"\newcommand{{\EpWorst}}{{{lo*100:.2f}\%}}")
    L.append(rf"\newcommand{{\EpBest}}{{{hi*100:.2f}\%}}")

    # The family book of \Cref{sec:rob-drawdown}: the equally weighted average of
    # all twelve sweep specifications, normalised as one book rather than cell by
    # cell, which is what makes it a book and not an average of levels. Chapter 8
    # reads its calendar-2025 fall against the profitability attribution, so the
    # denominator of that comparison needs a producer too.
    fam = []
    for _obj in NEURAL + ["xgb"]:
        for _arm in ARMS:
            _p = RUNS / cell(_obj, _arm) / "evaluation_series.parquet"
            if _p.exists():
                fam.append(pd.read_parquet(_p)["inverse_vol|0.1000|gross"].dropna())
    if fam:
        book = pd.concat(fam, axis=1).dropna().mean(axis=1)
        _vol = float(book.std(ddof=1)) * np.sqrt(12)
        if np.isfinite(_vol) and _vol > 0:
            _y = on_earned_month(book * (target / _vol))
            _v = float((1.0 + _y[_y.index.year == 2025]).prod() - 1.0)
            L.append(rf"\newcommand{{\EpFamily}}{{{_v*100:.2f}\%}}")
            log.info("episode_macros: family book (%d cells) 2025 %+.2f%%",
                     len(fam), _v * 100)
    (TEX / "episode_macros.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote episode_macros.tex (%d cells, range %.2f%% to %.2f%%)",
             len(vals), lo * 100, hi * 100)


def bridge_macros(cb: pd.DataFrame) -> None:
    """Headline bridge quantities as LaTeX macros, so the prose cannot drift."""
    # The arm filter must match net_bridge_table(): the macros are quoted in the
    # prose immediately above that table, so averaging them over a different
    # population is a silent inconsistency between text and table.
    h = cb[(cb.objective.isin(NEURAL)) & (cb.arm == "int")
           & (cb.width == 0.10) & (cb.scheme == "inverse_vol")]
    entry = h.entry_effect_ann.mean() * 100
    total = h.gross_minus_net_ann.mean() * 100
    recon = h.entry_recon_ann.abs().max()
    L = [r"% generated by scripts/build_chapter_tables.py -- do not edit",
         rf"\newcommand{{\entryhead}}{{{entry:.2f} percentage points}}",
         rf"\newcommand{{\totalhead}}{{{total:.1f}-point}}",
         rf"\newcommand{{\entryshare}}{{{100*entry/total:.0f}\%}}"]
    (TEX / "bridge_macros.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote bridge_macros.tex  (entry %.2f pp of %.2f pp = %.1f%%, recon %.2e)",
             entry, total, 100 * entry / total, recon)
    if recon > 1e-6:
        log.warning("bridge does not reconcile: max |gross-net - entry - charged| = %.2e", recon)


def net_bridge_table(cb: pd.DataFrame) -> None:
    """Gross-to-net decomposition at every width and under both weighting schemes."""
    d = cb[(cb.objective.isin(NEURAL)) & (cb.arm == "int")]
    cols = ["gross_ret_ann", "entry_effect_ann", "cost_spread_ann", "cost_impact_ann",
            "cost_borrow_ann", "cost_financing_ann", "net_ret_ann", "net_sharpe"]
    cols = [c for c in cols if c in d.columns]
    g = d.groupby(["scheme", "width"])[cols].mean()
    has_entry = "entry_effect_ann" in cols
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Gross-to-net bridge]{Gross-to-net annualised return in basis "
         r"points per year, under the base case of \Cref{tab:costs}, averaged across "
         r"the five neural objectives in the inverse-normal arm. \emph{Entry} is the "
         r"next-open convention priced on its own, against an intermediate book that "
         r"enters at the next open and pays nothing; the four charged components are "
         r"levied on that book, and the six columns reconstruct the net return. "
         r"Each entry is rounded to the nearest basis point on its own, so a row "
         r"can miss its printed net by one; the closure is checked on the "
         r"unrounded returns. The sample is the $272$ monthly rebalances of April 2003 to "
         r"November 2025 on the top-\num{1000} United States universe. "
         r"These are annual drags on portfolio return, not rates per traded "
         r"dollar.}",
         r"\label{tab:net-bridge}", r"\scriptsize",
         r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}ll" + ("r" * (len(cols) - 1)) + r"r@{}}", r"\toprule",
         r"\textbf{Weighting} & \textbf{$\alpha$} & \textbf{Gross ret.} & "
         + (r"\textbf{Entry} & " if has_entry else "")
         + r"\textbf{Spread} & \textbf{Impact} & \textbf{Borrow} & \textbf{Financing} & "
           r"\textbf{Net ret.} & \textbf{Net SR} \\", r"\midrule"]
    for i, (scheme, lab) in enumerate((("equal", "Equal"), ("inverse_vol", r"Inverse-vol.\ "))):
        if i:
            L.append(r"\midrule")
        for j, w in enumerate(sorted(cb.width.unique(), reverse=True)):
            r = g.loc[(scheme, w)]
            wl = f"{w*100:g}\\%"
            entry = f"{r.entry_effect_ann*1e4:.0f} & " if has_entry else ""
            L.append(f"{lab if j == 0 else '':<14s} & {wl:<6s} & "
                     f"{r.gross_ret_ann*1e4:.0f} & {entry}"
                     f"{r.cost_spread_ann*1e4:.0f} & "
                     f"{r.cost_impact_ann*1e4:.0f} & {r.cost_borrow_ann*1e4:.0f} & "
                     f"{r.cost_financing_ann*1e4:.0f} & {r.net_ret_ann*1e4:.0f} & "
                     f"{r.net_sharpe:.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "net_bridge.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote net_bridge.tex")


def net_contrast_table(lev: pd.DataFrame) -> None:
    """The shape contrast before and after costs, at each traded fraction.

    Averaged across the five neural objectives under inverse-volatility sizing,
    which is the configuration the width analysis of \\Cref{ch:construction} runs.
    """
    d = lev[(lev.objective.isin(NEURAL)) & (lev.scheme == "inverse_vol")]
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Representation contrast before and after costs]{Paired Sharpe "
         r"difference between the arms, gross and net, at each traded fraction under "
         r"inverse-volatility sizing, averaged across the five neural objectives. The "
         r"last column is the share of the gross contrast surviving execution. "
         r"Computed from the reported Sharpe levels; the headline row matches "
         r"\Cref{tab:rep-delta} to within $0.001$.}",
         r"\label{tab:net-contrast}", r"\small",
         r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
         r"\textbf{$\alpha$} & \textbf{$\Delta$SR gross} & \textbf{$\Delta$SR net} & "
         r"\textbf{Share surviving} \\", r"\midrule"]
    for w in sorted(d.width.unique(), reverse=True):
        cell = {}
        for reg in ("gross", "net"):
            s = d[(d.width == w) & (d.regime == reg)]
            cell[reg] = (s[s.arm == "int"].sharpe.mean() - s[s.arm == "pct"].sharpe.mean())
        share = cell["net"] / cell["gross"] if cell["gross"] else float("nan")
        L.append(f"{w*100:g}\\% & ${cell['gross']:+.3f}$ & ${cell['net']:+.3f}$ & "
                 f"{share*100:.0f}\\% \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "net_contrast.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote net_contrast.tex")


def weight_contrast_table(lev: pd.DataFrame) -> None:
    """The shape contrast under each weighting scheme, at every width.

    This is the instrument for \\Cref{hyp:weighting}: a contrast that survives
    equal weighting is evidence about selection, since an equally weighted book
    is a function of tail membership alone.
    """
    d = lev[(lev.objective.isin(NEURAL)) & (lev.regime == "gross")]
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Representation contrast by weighting scheme and width]{Paired "
         r"Sharpe difference between the arms under each weighting scheme at each "
         r"traded fraction, gross, averaged across the five neural objectives. Formed "
         r"per objective and then averaged. Point estimate and interval both come from "
         r"the pooled estimator of \Cref{sec:data-inference} -- one circular-block "
         r"bootstrap across the five objectives, studentised pooled pivot -- so the "
         r"inverse-volatility row at $10\%$ reproduces the primary endpoint of "
         r"\Cref{tab:rep-delta} by construction rather than by a second method "
         r"agreeing with the first. A contrast surviving equal weighting "
         r"is evidence about selection; one confined to inverse-volatility sizing is "
         r"evidence about the sizing rule.}",
         r"\label{tab:weight-contrast}", r"\small",
         r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r"\textbf{$\alpha$} & \textbf{$\Delta$SR, equal} & \textbf{95\% CI} & "
         r"\textbf{$\Delta$SR, inv.\ vol.} & \textbf{95\% CI} \\", r"\midrule"]
    def sharpe(r: pd.Series) -> float:
        s = r.std(ddof=1)
        return float(r.mean() / s * np.sqrt(12)) if s else float("nan")

    def paired_books(scheme: str, w: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        """One column per objective, on the dates every cell of both arms covers.

        The contrast is the MEAN OVER OBJECTIVES OF THE PER-OBJECTIVE SHARPE
        DIFFERENCE, not the Sharpe difference of the two objective-averaged
        books. The two are not the same statistic: averaging five books first
        diversifies away objective-specific noise, which lifted the headline cell
        of this table to +0.423 against the +0.370 that \\Cref{tab:rep-delta} and
        \\Cref{tab:net-contrast} report for the identical configuration. Two
        tables printing different numbers for one cell is a reporting defect, and
        the primary endpoint is the definition that has to win.
        """
        col = f"{scheme}|{w:.4f}|gross"
        A, B = {}, {}
        for o in NEURAL:
            A[o] = pd.read_parquet(RUNS / f"repr_mlp_{o}__x_pct" / "evaluation_series.parquet")[col]
            B[o] = pd.read_parquet(RUNS / f"repr_mlp_{o}__x_int" / "evaluation_series.parquet")[col]
        # Restrict to the dates EVERY cell of BOTH arms covers, so no objective
        # and no arm is estimated on a different sample from the others.
        Af, Bf = pd.DataFrame(A), pd.DataFrame(B)
        common = (Af.dropna(how="any").index
                  .intersection(Bf.dropna(how="any").index))
        if len(common) < max(len(Af.index), len(Bf.index)):
            log.warning("paired_books(%s, %.4f): arms cover %d and %d dates; "
                        "using the %d they share", scheme, w,
                        len(Af.index), len(Bf.index), len(common))
        return Af.loc[common], Bf.loc[common]

    def pooled_cell(A: pd.DataFrame, B: pd.DataFrame) -> tuple[float, float, float]:
        """Point estimate and interval from the estimator the endpoint uses.

        All ten cells route through `src.inference`, and none of them estimates
        an interval locally. Two reasons. `sec:data-inference` names the raw
        percentile as the wrong choice -- the studentised pivot has the better
        error rate -- and the inverse-volatility row at the traded decile IS the
        primary endpoint's own series, so any second estimator here would print a
        different 95% interval for the headline contrast beneath a caption
        asserting that the row reproduces \\Cref{tab:rep-delta}.

        The rule `paired_books` states for the POINT estimate applies to the
        interval too: two tables printing different numbers for one cell is a
        reporting defect, and the primary endpoint is the definition that wins.
        `joint_family_test` runs one circular-block bootstrap across the five
        objectives and returns the studentised pooled pivot, which is exactly
        what `outputs/reports/results_inference.json` carries for the endpoint --
        so the headline cell reproduces it BY CONSTRUCTION rather than by
        coincidence, and the other nine are estimated the same way.
        """
        if len(A) < 24:
            return float("nan"), float("nan"), float("nan")
        # Same bootstrap settings as the primary endpoint in
        # build_result_tables.representation_inference, so the headline cell
        # reproduces its interval to the printed digit rather than to within a
        # bootstrap draw. tests/test_reported_intervals.py asserts that
        # agreement, so if these drift apart the suite says so.
        res = inf.joint_family_test({o: (A[o], B[o]) for o in NEURAL},
                                    n_boot=ENDPOINT_N_BOOT, seed=ENDPOINT_SEED,
                                    periods_per_year=12.0)
        p = res["pooled"]
        return float(p["delta_sharpe"]), float(p["ci_low"]), float(p["ci_high"])

    for w in sorted(lev.width.unique(), reverse=True):
        cells = []
        for scheme in ("equal", "inverse_vol"):
            A, B = paired_books(scheme, w)
            cells.append(pooled_cell(A, B))
        L.append(f"{w*100:g}\\% & ${cells[0][0]:+.3f}$ & "
                 f"$[{cells[0][1]:+.3f},\\,{cells[0][2]:+.3f}]$ & "
                 f"${cells[1][0]:+.3f}$ & "
                 f"$[{cells[1][1]:+.3f},\\,{cells[1][2]:+.3f}]$ \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "weight_contrast.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote weight_contrast.tex")


BENCH = "bench_mom_12_1"


def _grid(name: str) -> dict:
    return json.loads((RUNS / name / "summary.json").read_text())["evaluation"]["grid"]


def _series(name: str, col: str) -> pd.Series:
    s = pd.read_parquet(RUNS / name / "evaluation_series.parquet")[col]
    s.index = pd.to_datetime(s.index)
    return s


def benchmark_table() -> None:
    """The 12-1 momentum benchmark against the fitted models.

    Raw (un-rescaled) return and volatility are reported here rather than the
    volatility-normalised figures used elsewhere, because the difference in
    realised risk between the benchmark and the models is itself the finding.
    """
    K = "inverse_vol|0.1000"
    KG = "inverse_vol|0.1000|gross"
    rows = []
    # The correlation of each book with the benchmark book is the check
    # \\Cref{sec:rep-benchmark} asks for: a naive rule that the models merely
    # reproduce would show a high one. Emitted into the table rather than to the
    # console, so the chapter can state the result.
    bench_g = _series(BENCH, KG)

    def _cell(lab: str, name: str, corr: bool = True) -> tuple:
        """One estimated specification. Nothing is averaged: only the neural
        rows stand for a family of five."""
        g = _grid(name)[K]
        ic = _series(name, "rank_ic")
        return (lab, g["gross"]["raw_Sharpe"], g["net"]["raw_Sharpe"],
                g["gross"]["raw_E[Returns]"], g["gross"]["raw_Volatility"],
                g["gross"]["raw_MDD"], g["gross"]["turnover"],
                float(ic.mean()), float(ic.mean() / ic.std(ddof=1)),
                bench_g.corr(_series(name, KG)) if corr else None)

    rows.append(_cell("12--1 momentum", BENCH, corr=False))
    # The two linear anchors. \Cref{sec:rep-benchmark} reads the table as three
    # reference points of increasing strength, and these are the middle one:
    # the same characteristics through the same protocol, differing from the
    # neural cells in functional form alone.
    for est, elab in (("lin_ols", "OLS"), ("lin_enet", "Elastic net")):
        for arm, alab in (("pct", "percentile"), ("int", "inverse-normal")):
            rows.append(_cell(f"{elab}, {alab}", f"repr_{est}__x_{arm}"))
    for arm, lab in (("pct", "Neural, percentile"), ("int", "Neural, inverse-normal")):
        g = [_grid(f"repr_mlp_{o}__x_{arm}")[K] for o in NEURAL]
        per_ic = [_series(f"repr_mlp_{o}__x_{arm}", "rank_ic") for o in NEURAL]
        m = pd.concat(per_ic, axis=1).mean(axis=1)
        book = pd.concat([_series(f"repr_mlp_{o}__x_{arm}", KG) for o in NEURAL],
                         axis=1).mean(axis=1)
        # Mean of the five per-objective information ratios, like every other
        # column of this row. The ratio of the POOLED IC series is a different
        # statistic -- the five series are far from perfectly correlated, so
        # pooling shrinks the denominator and lifts the ratio by about 0.02.
        rows.append((lab,
                     np.mean([x["gross"]["raw_Sharpe"] for x in g]),
                     np.mean([x["net"]["raw_Sharpe"] for x in g]),
                     np.mean([x["gross"]["raw_E[Returns]"] for x in g]),
                     np.mean([x["gross"]["raw_Volatility"] for x in g]),
                     np.mean([x["gross"]["raw_MDD"] for x in g]),
                     np.mean([x["gross"]["turnover"] for x in g]),
                     float(m.mean()),
                     float(np.mean([s.mean() / s.std(ddof=1) for s in per_ic])),
                     bench_g.corr(book)))
    rows.append(_cell("Gradient-boosted control", "repr_xgb_ranknet__x_int"))

    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[The naive benchmark and the linear anchors]{Three reference points "
         r"against the fitted models, at the headline width and weighting over April "
         r"2003 to November 2025: a 12--1 momentum sort, the two linear anchors of "
         r"\Cref{sec:meth-linear}, and the gradient-boosted control. All run through the "
         r"identical universe, sector demeaning, selection rule, weighting and cost "
         r"stack; the momentum sort alone is a fixed rule with no training, folds or "
         r"seeds. Every row but the two neural ones is a single estimated "
         r"specification. The neural rows average the five per-objective figures, the "
         r"information ratio included, with the sole exception of the final column, which correlates the objective-averaged series; they are not otherwise the composite book of "
         r"\Cref{tab:subperiods}. Columns marked $g$ are gross, and raw rather than "
         r"rescaled, since the difference in realised "
         r"risk is part of the comparison. Only the two Sharpe columns are stated in "
         r"both regimes, so the drawdown beside a net Sharpe ratio is not that book's "
         r"--- the neural inverse-normal book draws down $-41.2\%$ net against the "
         r"$-38.8\%$ shown, and neither had recovered at the last observation "
         r"(\Cref{tab:drawdown-episode}). The final column "
         r"correlates each row's gross monthly returns with the benchmark's.}",
         r"\label{tab:benchmark}", r"\scriptsize",
         r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
         r"\textbf{Specification} & \textbf{SR gross} & \textbf{SR net} & "
         r"\textbf{Return}$^{g}$ & \textbf{Vol.}$^{g}$ & "
         r"\textbf{Max DD}$^{g}$ & \textbf{Turnover} & \textbf{Rank IC} & "
         r"\textbf{ICIR} & \textbf{Corr.} \\", r"\midrule"]
    for nm, sg, sn, r, v, m, t, icm, icir, c in rows:
        L.append(f"{nm} & {sg:.3f} & {sn:+.3f} & {r*100:.1f}\\% & {v*100:.1f}\\% & "
                 f"{-m*100:.1f}\\% & {t:.2f} & {icm:+.4f} & {icir:+.3f} & "
                 f"{'---' if c is None else f'${c:+.3f}$'} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "benchmark.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote benchmark.tex")

    # regime split, and the correlation of the benchmark book with each model book
    cg, cn = "inverse_vol|0.1000|gross", "inverse_vol|0.1000|net"
    # Re-stamped on the month earned, since the regime bounds below are calendar
    # windows (the full-sample figures are unaffected by the re-stamping).
    _e = on_earned_month
    mg, mn = _e(_series(BENCH, cg)), _e(_series(BENCH, cn))
    ng = _e(pd.concat([_series(f"repr_mlp_{o}__x_int", cg) for o in NEURAL], axis=1).mean(axis=1))
    nn = _e(pd.concat([_series(f"repr_mlp_{o}__x_int", cn) for o in NEURAL], axis=1).mean(axis=1))

    def sr(r):
        s = r.std(ddof=1)
        return float(r.mean() / s * np.sqrt(12)) if s else float("nan")

    R = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[The benchmark by regime]{Gross and net Sharpe ratio of the "
         r"momentum benchmark and of the neural family, by the regime partition of "
         r"\Cref{tab:subperiod-defs}. The neural columns are the equally weighted "
         r"composite of the five inverse-normal books, the same object and the same "
         r"figures as \Cref{tab:subperiods}, and not the mean of the five "
         r"per-objective Sharpe ratios that \Cref{tab:benchmark} reports and that "
         r"\Cref{sec:rep-pooling} fixes as this thesis's pooled figure. Compositing "
         r"first diversifies objective-specific noise, worth $+0.12$ of full-sample "
         r"gross Sharpe ratio ($1.59$ against $1.471$), so the neural side carries a "
         r"diversification the single fixed rule beside it does not; the two "
         r"operators differ by less than $0.03$ at the Concentration regime, which "
         r"is the row \Cref{sec:rob-subperiods} reads. Neither set is tested; both "
         r"are read for the pattern across regimes.}",
         r"\label{tab:benchmark-regime}", r"\scriptsize",
         r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
         r"\textbf{Regime} & \textbf{Window} & \textbf{Mom.\ gross} & \textbf{Mom.\ net} & "
         r"\textbf{Neural gross} & \textbf{Neural net} \\", r"\midrule"]
    for name, win, lo, hi in REGIMES:
        a, b = mg.loc[lo:hi], mn.loc[lo:hi]
        if len(a) < 3:
            continue
        R.append(f"{name} & {win} & {sr(a):.2f} & {sr(b):+.2f} & "
                 f"{sr(ng.loc[lo:hi]):.2f} & {sr(nn.loc[lo:hi]):+.2f} \\\\")
    R += [r"\midrule",
          f"Full sample & 2003--2025 & {sr(mg):.2f} & {sr(mn):+.2f} & "
          f"{sr(ng):.2f} & {sr(nn):+.2f} \\\\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "benchmark_regime.tex").write_text("\n".join(R) + "\n", encoding="utf-8")
    log.info("wrote benchmark_regime.tex")

    print("\nbenchmark book correlation with each model book (monthly, gross)")
    for o in NEURAL:
        print(f"  {o:<16}{mg.corr(_series(f'repr_mlp_{o}__x_int', cg)):+.3f}")
    print(f"  {'neural mean':<16}{mg.corr(ng):+.3f}")
    print("\nbenchmark across the width grid (gross / net Sharpe)")
    for sch in ("equal", "inverse_vol"):
        cells = []
        for w in ("0.1000", "0.0500", "0.0250", "0.0100"):
            g = _grid(BENCH)[f"{sch}|{w}"]
            cells.append(f"{g['gross']['raw_Sharpe']:.3f}/{g['net']['raw_Sharpe']:+.3f}")
        print(f"  {sch:<12}" + "  ".join(cells))


def controls_table(inf: dict) -> None:
    """The identification controls: scale placebo and convergence matching.

    One table, two panels. Panel A decomposes the headline shape contrast:
    `scale` (pct -> pct_scaled) changes only the input magnitude, so any effect
    there is the optimisation channel; `shape_matched` (pct_scaled -> int)
    changes only the tail spacing at matched scale, so it is the shape effect
    proper. Panel B re-estimates the shape contrast with each cell trained to
    its own validation optimum (one-SE rule) next to the fixed-budget estimate.
    """
    controls = inf.get("controls", {})
    placebo = controls.get("placebo", {})
    cm = controls.get("convergence_matched", {})
    have_placebo = isinstance(placebo, dict) and "gross" in placebo
    cm_pooled = cm.get("pooled", {}) if isinstance(cm, dict) else {}
    have_cm = bool(cm_pooled.get("gross"))
    if not (have_placebo or have_cm):
        log.warning("no control results in results_inference.json; skipping controls.tex")
        return

    note = ""            # descriptive footnote, set below if Panel B runs
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Decomposition of the representation contrast]{Panel A splits the "
         r"total contrast into its two steps through the scale-matched arm, which "
         r"carries the percentile shape at inverse-normal scale and is abbreviated "
         r"s.m. in the step labels. "
         r"$\Delta^{\text{scale}}$ changes input magnitude alone, "
         r"$\Delta^{\text{shape}}$ their spacing at matched magnitude, and the two sum "
         r"to $\Delta^{\text{repr}}$ by construction, so the third row is an "
         r"arithmetic check rather than a third estimate. Panel B re-estimates every "
         r"step with each cell trained to its own validation optimum under the "
         r"one-SE rule, beside the fixed-budget figure, so the question it answers is "
         r"whether the budget determines how the total divides between the two steps "
         r"and not merely whether the total survives. Standard errors are "
         r"Ledoit--Wolf HAC; pooled rows carry studentised bootstrap intervals. Both "
         r"panels are unadjusted: they partition or re-estimate a quantity already "
         r"tested.}",
         r"\label{tab:controls}", r"\small",
         r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule"]

    if have_placebo:
        L += [r"\multicolumn{6}{@{}l}{\textbf{Panel A: the two steps "
              r"(pooled over the five objectives)}} \\", r"\midrule",
              r"\textbf{Step} & \textbf{Regime} & \textbf{$\Delta$SR} & "
              r"\textbf{SE} & \textbf{95\% CI} & \textbf{$p$} \\", r"\midrule"]
        for cname, lab in (("scale", r"$\Delta^{\text{scale}}$ (pct $\to$ s.m.)"),
                           ("shape_matched", r"$\Delta^{\text{shape}}$ (s.m.\ $\to$ int)")):
            for regime in ("gross", "net"):
                d = placebo.get(regime, {}).get(cname, {}).get("pooled")
                if not d:
                    continue
                se = (f"${d['se']:.3f}$" if d.get("se") is not None else "---")
                L.append(f"{lab if regime == 'gross' else ''} & {regime} & "
                         f"${d['delta_sharpe']:+.3f}$ & {se} & "
                         f"$[{d['ci_low']:+.3f},\\,{d['ci_high']:+.3f}]$ & "
                         f"{d['p_studentised']:.3f} \\\\")
        # The identity row: the two steps must sum to the primary endpoint, and
        # printing it is the cheapest guard against the decomposition being read
        # from a different sweep than the headline.
        pri = inf.get("representation", {})
        L.append(r"\addlinespace")
        for regime in ("gross", "net"):
            tot = pri.get(regime, {}).get("primary", {}).get("pooled_shape")
            parts = [placebo.get(regime, {}).get(c, {}).get("pooled")
                     for c in ("scale", "shape_matched")]
            if not tot or not all(parts):
                continue
            s = sum(x["delta_sharpe"] for x in parts)
            L.append(f"{r'$\Delta^{\text{repr}}$ (sum)' if regime == 'gross' else ''} "
                     f"& {regime} & $\\mathbf{{{s:+.3f}}}$ & "
                     + (f"${tot['se']:.3f}$" if tot.get("se") is not None else "---")
                     + f" & $[{tot['ci_low']:+.3f},\\,{tot['ci_high']:+.3f}]$ & "
                     f"{tot['p_studentised']:.3f} \\\\")
        L.append(r"\midrule")

    if have_cm:
        n_obj = max((v.get("n_objectives", 0)
                     for v in cm_pooled["gross"].values()), default=0)
        # Not an f-string: "}}" inside one collapses to a single brace and
        # silently unbalances the \multicolumn.
        L += [r"\multicolumn{6}{@{}l}{\textbf{Panel B: each step by training "
              "schedule (pooled over " + numword(n_obj)
              + " objectives)}} " + r"\\",
              r"\midrule",
              r"\textbf{Step} & \textbf{Regime} & \textbf{$\Delta$SR fixed} & "
              r"\textbf{$\Delta$SR conv.-matched} & \textbf{95\% CI} & "
              r"\textbf{$p$} \\",
              r"\midrule"]
        retained: list[str] = []
        for step, lab in (("repr", r"$\Delta^{\text{repr}}$"),
                          ("scale", r"$\Delta^{\text{scale}}$"),
                          ("shape", r"$\Delta^{\text{shape}}$")):
            for regime in ("gross", "net"):
                d = cm_pooled.get(regime, {}).get(step)
                if not d:
                    continue
                fx = d.get("delta_sharpe_fixed_budget")
                ci = ("$[%+.3f,\\,%+.3f]$" % (d["ci_low"], d["ci_high"])
                      if d.get("ci_low") is not None else "---")
                pv = ("%.3f" % d["p_studentised"]
                      if d.get("p_studentised") is not None else "---")
                L.append(f"{lab if regime == 'gross' else ''} & {regime} & "
                         + (f"${fx:+.3f}$" if fx is not None else "---")
                         + f" & ${d['delta_sharpe']:+.3f}$ & {ci} & {pv} \\\\")
                if regime == "gross" and d.get("retained_share") is not None:
                    retained.append(f"{lab} {d['retained_share']*100:.0f}\\%")
        # The retention ratio is descriptive and is stated as such. It is the
        # quotient of two estimates and carries no standard error of its own, so
        # it cannot support a claim that the two schedules differ; the columns
        # above are what can. Printing it in the grid invited exactly that
        # misreading, which is why it sits here instead.
        if retained:
            # Below the rule rather than inside it: a \multicolumn cell does not
            # wrap, so a sentence this long sets one unbreakable line and runs
            # past the text block.
            note = ("Retained, gross: " + ", ".join(retained)
                    + ". Descriptive: a ratio of two estimates, with no standard "
                      "error of its own.")

    L += [r"\bottomrule", r"\end{tabular}"]
    if note:
        L += [r"\vspace{0.3em}",
              r"\parbox{\textwidth}{\footnotesize " + note + r"}"]
    L += [r"\end{table}"]
    (TEX / "controls.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote controls.tex")


def legs_table() -> None:
    """Long/short decomposition of the traded book, by objective and arm.

    The run reports the leg split only at the headline configuration -- the
    evaluation block of each cell's summary carries one `legs` object, not one
    per traded fraction -- so this is a specification table, not a width table.
    Nothing in the artefacts supports a per-width decomposition, so the chapter
    claims none.

    Additive contributions partition the combined return by the sign of the
    weight and therefore sum to it; standalone figures renormalise each leg as
    its own portfolio and do not. Both are shown because the classification rule
    of \\Cref{sec:con-legs} is stated on the standalone leg and applied to the
    additive one.
    """
    p = REP / "table_legs.parquet"
    if not p.exists():
        log.warning("no %s; skipping legs.tex", p.name)
        return
    d = pd.read_parquet(p)
    d = d[d.regime == "gross"].set_index(["objective", "arm"])

    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Leg decomposition by specification]{Long/short decomposition of the "
         r"gross book at the headline width and weighting. Additive contributions split "
         r"the combined annualised return by the sign of the weight and sum to it "
         r"exactly; standalone Sharpe ratios renormalise each leg as its own portfolio "
         r"and are \emph{not} additive. Correlation is between the two monthly leg "
         r"series. Computed at this configuration only.}",
         r"\label{tab:legs}", r"\footnotesize",
         r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
         r"& & \multicolumn{2}{c}{\textbf{Additive}} & "
         r"\multicolumn{3}{c}{\textbf{Standalone Sharpe}} & \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
         r"\textbf{Objective} & \textbf{Arm} & \textbf{Long} & \textbf{Short} & "
         r"\textbf{Long} & \textbf{Short} & \textbf{Combined} & \textbf{Corr.} \\",
         r"\midrule"]
    for i, o in enumerate(NEURAL + ["xgb"]):
        if i:
            L.append(r"\midrule")
        for j, a in enumerate(ARMS):
            key = (o, a)
            if key not in d.index:
                log.warning("legs table: no %s row", key)
                continue
            r = d.loc[key]
            lab = OBJ_LAB.get(o, "Gradient boosting")
            L.append(f"{lab if j == 0 else '':<17} & {ARM_FULL[a]:<15} & "
                     f"${r.additive_long*100:+.2f}\\%$ & ${r.additive_short*100:+.2f}\\%$ & "
                     f"${r.long_sharpe:+.3f}$ & ${r.short_sharpe:+.3f}$ & "
                     f"${r.combined_sharpe:+.3f}$ & ${r.leg_correlation:+.3f}$ \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "legs.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote legs.tex")


def factor_table() -> None:
    """Fama-French five-factor plus momentum diagnostics for the combined book.

    The regression is run on the combined long-short series, not leg by leg, so
    this answers whether the book is directional -- the question
    \\Cref{sec:rob-legs} puts to it -- and not which leg carries the loading.
    Only the exposures the chapter argues from are shown: the intercept, the
    market loading that would make the result directional, and profitability,
    which is the dominant exposure in every cell.
    """
    # Two factor blocks exist per cell and they are NOT the same regression.
    # `evaluation.factor` runs on the raw book; `factor_attribution` runs on the
    # book after the 15% volatility normalisation, so every coefficient is
    # multiplied by that cell's rescale factor while the t-statistics and R^2,
    # being scale-free, are identical. The manuscript states all return
    # quantities on the normalised series, so this reads the normalised block --
    # quoting one and tabulating the other is what puts +18.17% in the prose
    # against +18.59% in the table.
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Factor exposures of the combined book]{Fama--French five-factor plus "
         r"momentum regressions of the gross long-short monthly series, by objective and "
         r"arm. Each series is rescaled to $15\%$ annualised volatility before fitting, "
         r"so the annualised intercept and the loadings are stated on that book. The "
         r"regression carries all six factors; the table shows the two the chapter "
         r"argues from, the market because a market-exposure reading turns on it and "
         r"profitability because it is the largest. "
         r"$t$-statistics and $R^{2}$ are invariant to the rescaling. Market exposure in "
         r"disguise would show a large market loading and a null intercept; the pattern "
         r"is the opposite. $t$-statistics in parentheses; these alphas are unadjusted "
         r"and are not members of the exploratory family.}",
         r"\label{tab:factor}", r"\small",
         r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
         r"\textbf{Objective} & \textbf{Arm} & \textbf{$\alpha$ p.a.} & "
         r"\textbf{Mkt-RF} & \textbf{RMW} & \textbf{$R^{2}$} \\", r"\midrule"]
    for i, o in enumerate(NEURAL + ["xgb"]):
        if i:
            L.append(r"\midrule")
        for j, a in enumerate(ARMS):
            p = RUNS / cell(o, a) / "summary.json"
            if not p.exists():
                log.warning("factor table: no summary for %s/%s", o, a)
                continue
            r = json.loads(p.read_text()).get("factor_attribution")
            if not r:
                log.warning("factor table: no factor_attribution for %s/%s", o, a)
                continue
            lab = OBJ_LAB.get(o, "Gradient boosting")
            L.append(f"{lab if j == 0 else '':<17} & {ARM_FULL[a]:<15} & "
                     f"${r['alpha_ann']*100:+.2f}\\%$ ({r['alpha_t']:.2f}) & "
                     f"${r['Mkt-RF_beta']:+.3f}$ ({r['Mkt-RF_t']:.2f}) & "
                     f"${r['RMW_beta']:+.3f}$ ({r['RMW_t']:.2f}) & "
                     f"{r['r_squared']:.3f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "factor.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote factor.tex")


def main() -> int:
    TEX.mkdir(parents=True, exist_ok=True)
    lev = pd.read_parquet(REP / "table_levels.parquet")
    inf = json.loads((REP / "results_inference.json").read_text())
    width_table(lev)
    representation_tables(lev, inf)
    exploratory_macros(inf, lev)
    controls_table(inf)
    mechanism_table()
    cb = pd.read_parquet(REP / "table_cost_bridge.parquet")
    net_bridge_table(cb)
    if "entry_effect_ann" in cb.columns:
        bridge_macros(cb)
    else:
        log.warning("cost bridge has no entry regime; re-run replay_evaluation.py")
    episode_macros()
    net_contrast_table(lev)
    weight_contrast_table(lev)
    legs_table()
    factor_table()
    subperiod_table()
    drawdown_table()
    if (RUNS / BENCH / "summary.json").exists():
        benchmark_table()
    else:
        log.warning("benchmark cell %s not replayed; skipping benchmark tables", BENCH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

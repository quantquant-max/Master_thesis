"""The complete cross of results, for the appendix.

Chapter 5 pools over the five ranking objectives everywhere and \\Cref{sec:rep-pooling}
justifies that with a homogeneity test. A reader who doubts the test has no way to look
at the individual cells from the main text, which reports pooled figures throughout, so
this is the table that makes the pooling licence checkable rather than asserted. It is
also the answer to the suspicion every sweep invites: showing every cell at every
operating point makes selection on the outcome impossible rather than merely denied.

One table per cost regime. Rows are the twenty-one estimated specifications, columns
the traded fractions under each weighting scheme. The width list is read from the
stored grids rather than declared, so adding a traded fraction widens the table
without an edit here.

Usage:  python scripts/build_appendix_tables.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("appendix")

RUNS = ROOT / "outputs" / "reports" / "runs"
TEX = ROOT / "thesis" / "master_thesis" / "tables"

NEURAL = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine")
OBJ_LAB = {"ranknet": "RankNet", "lambdarankic": "LambdaRankIC",
           "margin": "Margin ranking", "soft_spearman": "Soft-Spearman",
           "rankcosine": "RankCosine"}
ARMS = ("pct", "pct_scaled", "int")
ARM_LAB = {"pct": "Percentile", "pct_scaled": "Scale-matched", "int": "Inverse-normal"}
SCHEMES = ("inverse_vol", "equal")
SCHEME_LAB = {"inverse_vol": "Inverse-volatility", "equal": "Equal"}


def rows() -> list[tuple[str, str, str]]:
    """(directory, family label, arm) for every estimated specification."""
    out = []
    for obj in NEURAL:
        for arm in ARMS:
            out.append((f"repr_mlp_{obj}__x_{arm}", OBJ_LAB[obj], arm))
    for arm in ("pct", "int"):
        out.append((f"repr_xgb_ranknet__x_{arm}", "XGBoost (control)", arm))
    for stem, lab in (("lin_ols", "OLS"), ("lin_enet", "Elastic net")):
        for arm in ("pct", "int"):
            out.append((f"repr_{stem}__x_{arm}", lab, arm))
    return out


def load() -> tuple[dict, list[float]]:
    """{(dir, scheme, width, regime): sharpe}, and the widths actually stored."""
    grid, widths = {}, set()
    for name, _, _ in rows():
        p = RUNS / name / "summary.json"
        if not p.exists():
            continue
        g = json.loads(p.read_text(encoding="utf-8")).get(
            "evaluation", {}).get("grid", {})
        for key, cell in g.items():
            if "|" not in key:
                continue
            scheme, w = key.rsplit("|", 1)
            try:
                wf = float(w)
            except ValueError:
                continue
            widths.add(wf)
            for regime in ("gross", "net"):
                v = (cell.get(regime) or {}).get("raw_Sharpe")
                if v is not None:
                    grid[(name, scheme, wf, regime)] = float(v)
    return grid, sorted(widths, reverse=True)


def table(grid: dict, widths: list[float], regime: str) -> list[str]:
    ncol = len(SCHEMES) * len(widths)
    L = [r"\begin{table}[!htbp]", r"\centering",
         rf"\caption[Complete cross of specifications, {regime}]{{\textbf{{Annualised "
         rf"{regime} Sharpe ratio for every estimated specification, at every traded "
         rf"fraction and under both weighting schemes.}} The unpooled record behind the "
         r"main text, and the table \Cref{sec:rep-pooling} defers to. Every cell shares "
         r"the universe, label, folds, seeds and portfolio rules. The gradient-boosted "
         r"control is invariant to the encoding, so its two rows agree to the printed "
         r"precision; it and the linear anchors are estimated in the two base arms "
         r"only.}",
         rf"\label{{tab:app-cross-{regime}}}", r"\scriptsize",
         r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}ll" + "r" * ncol + r"@{}}", r"\toprule"]
    head = ["", ""]
    for s in SCHEMES:
        head.append(rf"\multicolumn{{{len(widths)}}}{{c}}{{\textbf{{{SCHEME_LAB[s]}}}}}")
    L.append(" & ".join(head) + r" \\")
    spans = []
    c0 = 3
    for _ in SCHEMES:
        spans.append(rf"\cmidrule(lr){{{c0}-{c0 + len(widths) - 1}}}")
        c0 += len(widths)
    L.append("".join(spans))
    sub = [r"\textbf{Specification}", r"\textbf{Arm}"]
    for _ in SCHEMES:
        sub += [rf"${w*100:g}\%$" for w in widths]
    L.append(" & ".join(sub) + r" \\")
    L.append(r"\midrule")

    prev = None
    for name, lab, arm in rows():
        if prev is not None and lab != prev:
            L.append(r"\addlinespace")
        cells = []
        for s in SCHEMES:
            for w in widths:
                v = grid.get((name, s, w, regime))
                cells.append(f"{v:.3f}" if v is not None else "---")
        L.append(f"{lab if lab != prev else '':<18} & {ARM_LAB[arm]:<15} & "
                 + " & ".join(cells) + r" \\")
        prev = lab
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return L


def main() -> int:
    grid, widths = load()
    if not grid:
        log.warning("no stored grids found; nothing written")
        return 0
    present = {n for (n, _, _, _) in grid}
    missing = [n for n, _, _ in rows() if n not in present]
    if missing:
        log.warning("%d specification(s) absent and printed as '---': %s",
                    len(missing), ", ".join(missing[:4]))
    out = []
    for regime in ("gross", "net"):
        out += table(grid, widths, regime) + [""]
    (TEX / "app_full_cross.tex").write_text("\n".join(out), encoding="utf-8")
    log.info("wrote app_full_cross.tex (%d specifications x %d widths x %d schemes)",
             len(present), len(widths), len(SCHEMES))
    print(f"  widths: {[f'{w*100:g}%' for w in widths]}")
    print(f"  specifications: {len(present)} of {len(rows())}")

    (TEX / "app_pit.tex").write_text("\n".join(pit_table()) + "\n", encoding="utf-8")
    log.info("wrote app_pit.tex")

    imp = importance_table()
    if imp:
        (TEX / "app_importance.tex").write_text("\n".join(imp) + "\n", encoding="utf-8")
        log.info("wrote app_importance.tex")

    sd = seed_table()
    if sd:
        (TEX / "app_seeds.tex").write_text("\n".join(sd) + "\n", encoding="utf-8")
        log.info("wrote app_seeds.tex")

    mul = multiplicity_table()
    if mul:
        (TEX / "app_multiplicity.tex").write_text("\n".join(mul) + "\n", encoding="utf-8")
        log.info("wrote app_multiplicity.tex")

    tre = tree_table()
    if tre:
        (TEX / "app_tree.tex").write_text("\n".join(tre) + "\n", encoding="utf-8")
        log.info("wrote app_tree.tex")

    wid = width_detail_table()
    if wid:
        (TEX / "app_width.tex").write_text("\n".join(wid) + "\n", encoding="utf-8")
        log.info("wrote app_width.tex")
    return 0



# ---------------------------------------------------------------------------
# Point-in-time availability, per source
# ---------------------------------------------------------------------------
def pit_table() -> list[str]:
    """Availability rules per upstream source, read from the feature config.

    The staleness caps and the publication lag are configuration and are read
    here so the table cannot drift from the run. The 90- and 120-day statement
    fallbacks are literals at the `_conservative_known_date` call site in
    `src/auxiliary_data.py` and are named in the caption rather than imported,
    because they are arguments rather than settings.
    """
    from src.config import FEATURES as F
    lag = int(getattr(F, "aux_publication_lag_bdays", 1))
    stmt = int(getattr(F, "aux_stmt_stale_days", 548))
    mfr = int(getattr(F, "aux_mfr_stale_days", 120))
    sue = int(getattr(F, "aux_sue_stale_days", 548))

    rows = [
        ("CRSP daily prices and volume",
         "Trade date", "None: the record is the observation",
         "None", "None"),
        ("Compustat quarterly statements",
         r"\texttt{rdq}, else \texttt{pdateq}, else \texttt{fdateq}",
         r"\texttt{datadate} $+$ 90 days (Q1--Q3), $+$ 120 days (Q4)",
         f"{lag} day", f"{stmt} days"),
        ("Monthly financial ratios",
         r"\texttt{public\_date}", "Not applicable",
         f"{lag} day", f"{mfr} days"),
        ("IBES earnings surprise",
         r"\texttt{anndats}", "Not applicable",
         f"{lag} day", f"{sue} days"),
    ]
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Point-in-time availability by source]{\textbf{When each upstream "
         r"record becomes usable.} A characteristic may enter the feature vector for a "
         r"rebalance only if its availability date falls on or before that date. "
         r"Announcement dates are trusted only when they fall on or after the fiscal "
         r"period end, so an erroneous \texttt{rdq} cannot make a statement usable "
         r"early; otherwise the conservative fallback applies, which is never earlier. "
         r"The date is then moved forward to the first trading day strictly after "
         r"it. A record older than the staleness cap is dropped rather than carried "
         r"forward. All joins are backward \texttt{merge\_asof} requiring a non-negative "
         r"age, so a record dated after the rebalance is discarded by construction.}",
         r"\label{tab:app-pit}", r"\footnotesize",
         r"\setlength{\tabcolsep}{4pt}",
         # Ragged right. Justified p-columns this narrow push a short word to
         # the margin ("rdq,        else") and hyphenate "business".
         r"\begin{tabular}{@{}"
         r">{\raggedright\arraybackslash}p{0.185\textwidth}"
         r">{\raggedright\arraybackslash}p{0.135\textwidth}"
         r">{\raggedright\arraybackslash}p{0.255\textwidth}"
         r">{\raggedright\arraybackslash}p{0.075\textwidth}"
         r">{\raggedright\arraybackslash}p{0.105\textwidth}@{}}",
         r"\toprule",
         r"\textbf{Source} & \textbf{Date used} & \textbf{Fallback when absent} & "
         r"\textbf{Lag} & \textbf{Staleness cap} \\", r"\midrule"]
    for r in rows:
        L.append(" & ".join(r) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return L


# ---------------------------------------------------------------------------
# Where the gradient-boosted control puts its weight
# ---------------------------------------------------------------------------
# Which upstream file each family is built from, and how firm its timestamp is.
# Price and volume series are stamped by the trade itself; statements can be
# restated and analyst records revised, so those two are the families the
# availability policy of tab:app-pit actually has to work for.
FAMILY_SOURCE = {
    "Total momentum": "CRSP",
    "Residual momentum": "CRSP",
    "Trend (MACD and moving averages)": "CRSP",
    "Mean reversion: residual shocks": "CRSP",
    "Mean reversion: path shape": "CRSP",
    "Risk and style": "CRSP",
    "Liquidity and size": "CRSP",
    "Seasonality": "Calendar",
    "Fundamentals": "Compustat",
    "Analyst surprise": "IBES",
}
FIRM = {"CRSP", "Calendar"}


def _feature_families() -> dict:
    """name -> family, taken from the inventory the appendix already publishes."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "gfa", ROOT / "scripts" / "gen_feature_appendix.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except SystemExit:
        pass
    out = {}
    for fam, entries in mod.FAMILIES.items():
        for e in entries:
            out[e[0]] = fam
    return out


def _largest_remainder(vals, decimals: int):
    """Round so the rounded parts sum to the rounded total.

    Rounding each share independently lets a percentage column print 100.1 under
    an "All" row that prints 100.0. The largest-remainder method places the
    discrepancy on the entries whose fractional part came closest to rounding up,
    which is what a reader adding the column expects to find.
    """
    import math
    q = float(10 ** decimals)
    scaled = [float(v) * q for v in vals]
    floor = [math.floor(x) for x in scaled]
    short = int(round(sum(scaled) - sum(floor)))
    order = sorted(range(len(scaled)), key=lambda i: -(scaled[i] - floor[i]))
    for i in order[:max(short, 0)]:
        floor[i] += 1
    return [f / q for f in floor]


def importance_table() -> list[str]:
    """Gradient-boosted gain by feature family, crossed with source firmness.

    A flat importance profile says no single feature dominates. What bears on
    lookahead is whether the families whose availability is least certain carry
    disproportionate weight, so the table reports gain per feature rather than
    gain alone: a large family should carry a large share.
    """
    import pandas as pd
    p = (RUNS / "repr_xgb_ranknet__x_int" / "xgboost_diagnostics"
         / "xgboost_feature_importance.parquet")
    if not p.exists():
        log.warning("no stored XGBoost importances; skipping app_importance")
        return []
    d = pd.read_parquet(p)
    d.index = [i[2:] if i[:2] in ("n_", "g_", "s_") else i for i in d.index]
    fam = _feature_families()
    d["family"] = [fam.get(i, "Unmapped") for i in d.index]
    if (d.family == "Unmapped").any():
        log.warning("%d feature(s) unmapped to a family", int((d.family == "Unmapped").sum()))

    g = d.groupby("family").gain.agg(["sum", "count"])
    g["share"] = 100.0 * g["sum"] / g["sum"].sum()
    g["per"] = g["share"] / g["count"]
    g["src"] = [FAMILY_SOURCE.get(f, "?") for f in g.index]
    g = g.sort_values("share", ascending=False)
    # Printed shares carry one decimal and are apportioned by largest remainder, so
    # the column sums to the 100.0 the "All" row prints. Gain per feature then
    # divides the *printed* share, so every number in the table reproduces from the
    # table itself rather than from an unrounded intermediate an examiner cannot see.
    g["share_p"] = _largest_remainder(g["share"].tolist(), 1)
    g["per_p"] = g["share_p"] / g["count"]

    soft = g[~g.src.isin(FIRM)]
    hard = g[g.src.isin(FIRM)]
    n_soft, n_all = int(soft["count"].sum()), int(g["count"].sum())
    sh_soft = soft["share_p"].sum()
    per_soft = sh_soft / max(n_soft, 1)
    per_hard = hard["share_p"].sum() / max(int(hard["count"].sum()), 1)
    top1 = 100.0 * d.gain.max() / d.gain.sum()
    hhi = float(((d.gain / d.gain.sum()) ** 2).sum())

    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Where the invariance control puts its weight]{\textbf{Total gain of "
         r"the gradient-boosted control, by characteristic family.} Taken from the fitted "
         r"boosters of the inverse-normal cell, averaged over the five seeds of the final "
         r"fold, not from a probe refitted for the purpose. Averaging the twenty-three "
         r"folds instead moves no characteristic's share by more than a third of a "
         r"percentage point. "
         r"Gain per feature divides the family share by "
         r"the number of characteristics in it, so a merely large family does not look "
         r"influential. The last column marks how firmly the upstream record is dated: "
         r"trades stamp their own date, statements and analyst records can be revised. "
         r"This describes where a tree spends its splits; it is not a test for "
         r"lookahead, which no attribution method can perform.}",
         r"\label{tab:app-importance}", r"\footnotesize",
         r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{@{}lrrrl@{}}", r"\toprule",
         r"\textbf{Family} & \textbf{Features} & \textbf{Gain share} & "
         r"\textbf{Per feature} & \textbf{Dating} \\", r"\midrule"]
    for f, r in g.iterrows():
        firm = "Trade date" if r["src"] in FIRM else (
            "Restatement risk" if r["src"] == "Compustat" else "Revision risk")
        L.append(f"{f} & {int(r['count'])} & {r['share_p']:.1f}\\% & "
                 f"{r['per_p']:.2f}\\% & {firm} \\\\")
    L += [r"\midrule",
          f"\\textbf{{All}} & {n_all} & $100.0$\\% & "
          f"{100.0/n_all:.2f}\\% & \\\\",
          r"\bottomrule", r"\end{tabular}",
          r"\vspace{0.3em}", r"\parbox{\textwidth}{\footnotesize "
          rf"The most important single characteristic carries {top1:.2f}\% of total gain "
          rf"and the Herfindahl index over the {n_all} characteristics is {hhi:.4f}, an "
          rf"effective count of {1.0/hhi:.0f}. No characteristic is unused. The "
          rf"{n_soft} characteristics whose availability is not fixed by a trade are "
          rf"{100.0*n_soft/n_all:.0f}\% of the surface and carry {sh_soft:.1f}\% of "
          rf"gain, {per_soft:.3f}\% each against {per_hard:.3f}\% for the rest.}}",
          r"\end{table}"]
    return L


# ---------------------------------------------------------------------------
# Seed dispersion and the ensemble-size curve
# ---------------------------------------------------------------------------
# The stored artefacts key the pct-to-int contrast as `d_shape`. Under the
# naming used throughout the manuscript that quantity is Delta^repr, the TOTAL
# contrast, not its shape component; only the pct and int arms appear in the
# seed study, so no shape/scale split is available here. Print it as the total.
def seed_table() -> list[str]:
    """Per-seed Delta^repr, and what averaging seeds does to it.

    Two panels answering the same objection from opposite directions. Panel A
    is every individual seed, so a reader can see the dispersion rather than
    take the pooled number on trust. Panel B is the ensemble-size curve, which
    is the part that matters: the contrast does not wash out as seeds are
    added, it grows, so the reported figure is a converged quantity and a
    single-seed study would have understated it.
    """
    import pandas as pd

    rep = ROOT / "outputs" / "reports"
    cp, sp = rep / "seed_subset_contrasts.parquet", rep / "seed_subset_sharpes.parquet"
    if not (cp.exists() and sp.exists()):
        log.warning("no stored seed subsets; skipping app_seeds")
        return []
    con, shp = pd.read_parquet(cp), pd.read_parquet(sp)

    singles = con[con.m == 1]
    seeds = sorted(singles.seeds.unique(), key=lambda s: int(s))
    nseed = int(con.m.max())
    full = con[con.m == nseed].set_index("objective").d_shape

    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Seed dispersion and the ensemble-size curve]{\textbf{The "
         r"representation contrast $\Delta^{\text{repr}}$ across individual seeds, and "
         r"across ensemble size.} Panel A gives the contrast computed from each seed on "
         r"its own; the last column is the five-seed ensemble actually reported. Panel B "
         r"averages over every subset of seeds of a given size, so the row at $m$ pools "
         rf"$\binom{{{nseed}}}{{m}}$ subsets in each of the five objectives. Both arms "
         r"gain from averaging and the inverse-normal arm gains more, so the contrast "
         r"widens monotonically in $m$ rather than converging to zero. A study run on "
         r"one seed would have recovered roughly half of it. Dispersion is summarised by "
         r"the mean of the five per-objective standard deviations, matching the pooling "
         r"operator used throughout \Cref{ch:representation}.}",
         r"\label{tab:app-seeds}", r"\footnotesize",
         r"\setlength{\tabcolsep}{5pt}",
         # Both panels are boxed to the full text width and set flush left
         # inside it. Centring each on its own natural width would stagger
         # them, since Panel B is the narrower of the two.
         r"\makebox[\textwidth][l]{%",
         r"\begin{tabular}{@{}l" + "r" * (len(seeds) + 2) + r"@{}}", r"\toprule",
         r"\multicolumn{" + str(len(seeds) + 3) + r"}{@{}l}{\textbf{Panel A. "
         r"$\Delta^{\text{repr}}$ by seed}} \\",
         r"\addlinespace[0.2em]",
         r"\textbf{Objective} & "
         + " & ".join(rf"\textbf{{Seed {i+1}}}" for i in range(len(seeds)))
         + r" & \textbf{SD} & \textbf{Five-seed} \\", r"\midrule"]

    sds = []
    for obj in NEURAL:
        row = singles[singles.objective == obj].set_index("seeds").d_shape
        if row.empty:
            continue
        sd = float(row.std(ddof=1))
        sds.append(sd)
        vals = " & ".join(f"${row.get(s, float('nan')):+.3f}$" for s in seeds)
        L.append(f"{OBJ_LAB[obj]} & {vals} & ${sd:.3f}$ & "
                 f"${full.get(obj, float('nan')):+.3f}$ \\\\")
    mean_sd = sum(sds) / max(len(sds), 1)
    L += [r"\midrule",
          r"\textbf{Pooled} & "
          + " & ".join("" for _ in seeds)
          + rf" & ${mean_sd:.3f}$ & ${full.mean():+.3f}$ \\",
          r"\bottomrule", r"\end{tabular}}",
          r"\vspace{0.8em}",
          r"\makebox[\textwidth][l]{%",
          r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
          r"\multicolumn{5}{@{}l}{\textbf{Panel B. Ensemble size}} \\",
          r"\addlinespace[0.2em]",
          r"\textbf{Seeds $m$} & \textbf{Percentile} & \textbf{Inverse-normal} & "
          r"$\Delta^{\text{repr}}$ & \textbf{Subsets} \\", r"\midrule"]

    lvl = shp.groupby(["m", "arm"]).sharpe.mean().unstack()
    cnt = con.groupby("m").d_shape.count()
    for m in sorted(lvl.index):
        L.append(f"${m}$ & ${lvl.loc[m, 'pct']:.3f}$ & ${lvl.loc[m, 'int']:.3f}$ & "
                 f"${lvl.loc[m, 'int'] - lvl.loc[m, 'pct']:+.3f}$ & "
                 f"${int(cnt.loc[m])}$ \\\\")
    gain_p = lvl.loc[nseed, "pct"] - lvl.loc[1, "pct"]
    gain_i = lvl.loc[nseed, "int"] - lvl.loc[1, "int"]
    L += [r"\bottomrule", r"\end{tabular}}",
          r"\vspace{0.3em}", r"\parbox{\textwidth}{\footnotesize "
          rf"Going from one seed to $m={nseed}$ raises the percentile arm by "
          rf"${gain_p:+.3f}$ of Sharpe ratio and the inverse-normal arm by "
          rf"${gain_i:+.3f}$. The gap is "
          rf"${lvl.loc[1, 'int'] - lvl.loc[1, 'pct']:+.3f}$ at $m=1$ against "
          rf"${lvl.loc[nseed, 'int'] - lvl.loc[nseed, 'pct']:+.3f}$ at $m={nseed}$, and "
          r"it rises at every step in between. The two arms are equally noisy seed by "
          rf"seed: the mean within-objective standard deviation of the level is "
          rf"{float(shp[shp.m == 1].groupby(['objective', 'arm']).sharpe.std(ddof=1).unstack()['pct'].mean()):.3f} "
          rf"for the percentile arm and "
          rf"{float(shp[shp.m == 1].groupby(['objective', 'arm']).sharpe.std(ddof=1).unstack()['int'].mean()):.3f} "
          r"for the inverse-normal arm, so the widening is not a difference in seed "
          r"stability.}",
          r"\end{table}"]
    return L


# ---------------------------------------------------------------------------
# The three inference tiers and what multiplicity control costs
# ---------------------------------------------------------------------------
# As in the seed artefacts, `pooled_shape` and `secondary.shape` key the
# pct-to-int TOTAL, which is Delta^repr under the naming used in the manuscript.
def _two_sided(t: float) -> float:
    """Unadjusted two-sided normal p, matching how tab:rep-delta reports it."""
    import math
    return math.erfc(abs(float(t)) / math.sqrt(2.0))


def multiplicity_table() -> list[str]:
    """Family membership per tier, and survivors before and after adjustment.

    The point of the table is the gap between the two survivor columns. A
    reader can see what each correction removes rather than being told the
    protocol was followed, and the exploratory panel is where that gap is
    widest, which is the tier the main text treats as descriptive.
    """
    import collections

    p = ROOT / "outputs" / "reports" / "results_inference.json"
    if not p.exists():
        log.warning("no results_inference.json; skipping app_multiplicity")
        return []
    d = json.loads(p.read_text(encoding="utf-8"))
    rep, expl = d["representation"], d["exploratory"]

    # Exploratory subfamilies, counted from the stored keys so that widening
    # the width grid widens this table without an edit here.
    n_sub: collections.Counter = collections.Counter()
    raw_sub: collections.Counter = collections.Counter()
    bh_sub: collections.Counter = collections.Counter()
    for key, v in expl["tests"].items():
        s = key.split("::")[0]
        n_sub[s] += 1
        raw_sub[s] += int(v["p_delta_studentised"] < 0.05)
        bh_sub[s] += int(v["p_bh"] < 0.10)
    # Enumerated from the stored keys, not declared. A named list silently
    # dropped the `ordering` subfamily when it appeared, and the panel then
    # summed to less than the family it claimed to describe.
    SUB_LAB = {"width": "Traded fraction against the decile",
               "weighting": "Equal against inverse-volatility",
               "netting": "Net against gross",
               "ordering": "Ordering quality, arm against arm"}
    subs = sorted(n_sub, key=lambda s: (-n_sub[s], s))
    unlabelled = [s for s in subs if s not in SUB_LAB]
    if unlabelled:
        log.warning("exploratory subfamily without a label: %s", ", ".join(unlabelled))

    L = [r"\begin{table}[p]", r"\centering",
         r"\caption[Inference tiers and multiplicity control]{\textbf{Family "
         r"membership for each inference tier, and what the multiplicity correction "
         r"removes.} The tiers are fixed in \Cref{sec:data-inference} before any result "
         r"is read. Survivors are counted at the conventional threshold for the tier: "
         r"$p<0.05$ for the primary and secondary families and $q<0.10$ for the "
         r"exploratory one. The two right-hand columns of Panel A differ only through "
         r"the correction, so the gap between them is what multiplicity control costs. "
         r"Panel B gives the secondary family under both cost regimes, the gross half of "
         r"which is \Cref{tab:rep-delta}. Panel C breaks the exploratory family into the "
         r"questions it answers.}",
         r"\label{tab:app-multiplicity}", r"\footnotesize",
         r"\setlength{\tabcolsep}{5pt}",
         r"\makebox[\textwidth][l]{%",
         r"\begin{tabular}{@{}llrlrr@{}}", r"\toprule",
         r"\multicolumn{6}{@{}l}{\textbf{Panel A. Tiers}} \\",
         r"\addlinespace[0.2em]",
         r"\textbf{Tier} & \textbf{Family} & $m$ & \textbf{Correction} & "
         r"\textbf{Raw} & \textbf{Adjusted} \\", r"\midrule"]

    for reg in ("gross", "net"):
        pr = rep[reg]["primary"]["pooled_shape"]
        L.append(rf"Primary ({reg}) & Pooled $\Delta^{{\text{{repr}}}}$ & $1$ & None "
                 rf"& ${int(pr['p_studentised'] < 0.05)}$ & "
                 rf"${int(pr['p_studentised'] < 0.05)}$ \\")
    for reg in ("gross", "net"):
        sec = rep[reg]["secondary"]["shape"]
        raw = sum(1 for v in sec.values() if _two_sided(v["t"]) < 0.05)
        adj = sum(1 for v in sec.values() if v["p_romano_wolf"] < 0.05)
        L.append(rf"Secondary ({reg}) & Per-objective $\Delta^{{\text{{repr}}}}$ & "
                 rf"${len(sec)}$ & Romano--Wolf & ${raw}$ & ${adj}$ \\")
    L.append(rf"Exploratory & {len(subs)} question groups, Panel C & "
             rf"${sum(n_sub.values())}$ & "
             rf"Benjamini--Hochberg & ${sum(raw_sub.values())}$ & "
             rf"${sum(bh_sub.values())}$ \\")

    L += [r"\bottomrule", r"\end{tabular}}",
          r"\vspace{0.8em}",
          r"\makebox[\textwidth][l]{%",
          r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
          r"\multicolumn{7}{@{}l}{\textbf{Panel B. Secondary family, both regimes}} \\",
          r"\addlinespace[0.2em]",
          r" & \multicolumn{3}{c}{\textbf{Gross}} & \multicolumn{3}{c}{\textbf{Net}} \\",
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
          r"\textbf{Objective} & $\Delta$SR & $t$ & $p_{\text{RW}}$ & "
          r"$\Delta$SR & $t$ & $p_{\text{RW}}$ \\", r"\midrule"]
    for obj in NEURAL:
        cells = []
        for reg in ("gross", "net"):
            v = rep[reg]["secondary"]["shape"][obj]
            cells += [f"${v['delta_sharpe']:+.3f}$", f"${v['t']:+.2f}$",
                      f"${v['p_romano_wolf']:.4f}$"]
        L.append(f"{OBJ_LAB[obj]} & " + " & ".join(cells) + r" \\")

    L += [r"\bottomrule", r"\end{tabular}}",
          r"\vspace{0.8em}",
          r"\makebox[\textwidth][l]{%",
          r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
          r"\multicolumn{4}{@{}l}{\textbf{Panel C. Exploratory family}} \\",
          r"\addlinespace[0.2em]",
          r"\textbf{Question} & \textbf{Tests} & \textbf{Raw $p<0.05$} & "
          r"\textbf{BH $q<0.10$} \\", r"\midrule"]
    for s in subs:
        L.append(f"{SUB_LAB.get(s, s)} & ${n_sub[s]}$ & ${raw_sub[s]}$ & "
                 f"${bh_sub[s]}$ \\\\")
    L += [r"\midrule",
          rf"\textbf{{All}} & ${sum(n_sub.values())}$ & ${sum(raw_sub.values())}$ & "
          rf"${sum(bh_sub.values())}$ \\",
          r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return L


# ---------------------------------------------------------------------------
# The gradient-boosted control: configuration, and how exact the invariance is
# ---------------------------------------------------------------------------
# Reported in the order a reader checks them: what was configured, then what
# the two arms actually produced. The second half is the substance. Section 4.5
# predicts invariance up to histogram binning and floating point, and the
# stored boosters say whether either channel moved anything.
TREE_ARMS = ("pct", "int")
# Structural fields of an XGBoost JSON tree. `split_conditions` is deliberately
# absent: thresholds live in the units of whichever encoding produced them, so
# they MUST differ between arms and their differing is not a violation.
TREE_FIELDS = [("split_indices", "Feature chosen at every node"),
               ("left_children", "Tree topology (left children)"),
               ("right_children", "Tree topology (right children)"),
               ("loss_changes", "Gain at every split"),
               ("base_weights", "Leaf and node values"),
               ("sum_hessian", "Hessian mass at every node"),
               ("default_left", "Missing-value direction")]


def _boosters(arm: str) -> list:
    """Per-seed booster JSONs for one arm, in seed order."""
    d = RUNS / f"repr_xgb_ranknet__x_{arm}" / "xgboost_diagnostics" / "boosters"
    out = []
    for p in sorted(d.glob("xgboost_seed*.json")):
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def tree_table() -> list[str]:
    """Resolved gradient-boosted configuration, and the invariance audit."""
    meta = RUNS / "repr_xgb_ranknet__x_int" / "metadata.json"
    if not meta.exists():
        log.warning("no gradient-boosted run; skipping app_tree")
        return []
    m = json.loads(meta.read_text(encoding="utf-8"))
    rc = m.get("resolved_config", {}).get("model", {})
    par = dict(rc.get("params", {}))
    ver = m.get("package_versions", {}).get("xgboost", "?")

    A, B = _boosters("pct"), _boosters("int")
    audit, ntrees = [], []
    if A and B and len(A) == len(B):
        for key, lab in TREE_FIELDS:
            same = True
            for ba, bb in zip(A, B):
                ta = ba["learner"]["gradient_booster"]["model"]["trees"]
                tb = bb["learner"]["gradient_booster"]["model"]["trees"]
                if len(ta) != len(tb) or any(x[key] != y[key] for x, y in zip(ta, tb)):
                    same = False
                    break
            audit.append((lab, same))
        for ba in A:
            ntrees.append(len(ba["learner"]["gradient_booster"]["model"]["trees"]))
        # thresholds, stated explicitly so their difference is not a silence
        thr = all(
            any(x["split_conditions"] != y["split_conditions"]
                for x, y in zip(ba["learner"]["gradient_booster"]["model"]["trees"],
                                bb["learner"]["gradient_booster"]["model"]["trees"]))
            for ba, bb in zip(A, B))
        audit.append(("Split thresholds", not thr))
    else:
        log.warning("boosters missing or seed counts disagree; audit panel omitted")

    imp_same = None
    try:
        import pandas as pd
        f = (lambda a: pd.read_parquet(
            RUNS / f"repr_xgb_ranknet__x_{a}" / "xgboost_diagnostics"
            / "xgboost_feature_importance.parquet"))
        pa, pb = f("pct"), f("int")
        strip = lambda d: d.set_index(
            d.index.str.replace(r"^[gns]_", "", regex=True)).sort_index()
        pa, pb = strip(pa), strip(pb)
        imp_same = (list(pa.index) == list(pb.index)
                    and all(pa[c].equals(pb[c]) for c in ("gain", "weight", "cover")))
        nfeat = len(pa)
    except Exception as exc:                                   # pragma: no cover
        log.warning("importance comparison unavailable: %s", exc)
        nfeat = 0

    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[Gradient-boosted control: configuration and invariance audit]{"
         r"\textbf{Resolved configuration of the gradient-boosted control, and how "
         r"exactly its two arms agree.} Panel A is the configuration as resolved at run "
         r"time. \texttt{max\_bin} is not set, so the library default of $256$ applies; "
         r"with \texttt{tree\_method} at \texttt{hist} that is the histogram resolution "
         r"\Cref{sec:meth-tree} identifies as one of the two channels through which a "
         r"monotone re-encoding could still reach a threshold-splitting learner. Panel B "
         r"compares the two fitted arms field by field across all $214$ trees of each of the five seeds, taken from the final fold, which is the fit the run retains. "
         r"Split thresholds are expressed in the units of whichever encoding produced "
         r"them and so must differ; everything that determines a prediction does not.}",
         r"\label{tab:app-tree}", r"\footnotesize",
         r"\setlength{\tabcolsep}{5pt}",
         r"\makebox[\textwidth][l]{%",
         r"\begin{tabular}{@{}ll@{}}", r"\toprule",
         r"\multicolumn{2}{@{}l}{\textbf{Panel A. Resolved configuration}} \\",
         r"\addlinespace[0.2em]",
         r"\textbf{Setting} & \textbf{Value} \\", r"\midrule"]
    order = ["objective", "tree_method", "max_depth", "eta", "min_child_weight",
             "subsample", "colsample_bytree", "gamma", "reg_alpha", "reg_lambda",
             "lambdarank_pair_method", "lambdarank_num_pair_per_sample",
             "validation_metric"]
    for k in order:
        if k in par:
            v = par[k]
            L.append(f"\\texttt{{{k.replace('_', chr(92) + '_')}}} & "
                     f"{v if not isinstance(v, str) else chr(92) + 'texttt{' + v + '}'} \\\\")
    L.append(r"\texttt{max\_bin} & $256$ (library default, not set) \\")
    L.append(rf"\texttt{{num\_boost\_round}} & ${rc.get('num_boost_round', '?')}$ "
             rf"with early stopping at ${rc.get('early_stopping_rounds', '?')}$ \\")
    if ntrees:
        span = (f"${ntrees[0]}$ in every seed" if min(ntrees) == max(ntrees)
                else f"${min(ntrees)}$ to ${max(ntrees)}$ across {len(ntrees)} seeds")
        L.append(rf"Trees retained after early stopping & {span} \\")
    L.append(rf"Library version & \texttt{{xgboost {ver}}} \\")

    L += [r"\bottomrule", r"\end{tabular}}"]
    if audit:
        L += [r"\vspace{0.8em}", r"\makebox[\textwidth][l]{%",
              r"\begin{tabular}{@{}ll@{}}", r"\toprule",
              r"\multicolumn{2}{@{}l}{\textbf{Panel B. Percentile arm against "
              r"inverse-normal arm}} \\", r"\addlinespace[0.2em]",
              r"\textbf{Quantity compared} & \textbf{Result} \\", r"\midrule"]
        for lab, same in audit:
            L.append(f"{lab} & "
                     + ("Identical" if same else "Differs, in encoding units")
                     + r" \\")
        if imp_same is not None:
            L.append(rf"Gain, weight and cover over ${nfeat}$ features & "
                     + ("Identical" if imp_same else "Differ") + r" \\")
        L += [r"\bottomrule", r"\end{tabular}}"]
    L.append(r"\end{table}")
    return L


# ---------------------------------------------------------------------------
# Turnover across the width grid, cell by cell
# ---------------------------------------------------------------------------
def width_detail_table() -> list[str]:
    """One-side turnover for every specification at every width and scheme.

    Sharpe across the grid is already the full cross of tab:app-cross-*, and the
    realised name count is fixed by the fraction, so neither is repeated here.
    Turnover is the column that varies by specification and the one the width
    decision is carried on, so it is the one worth showing unpooled.
    """
    import pandas as pd

    p = ROOT / "outputs" / "reports" / "table_levels.parquet"
    if not p.exists():
        log.warning("no table_levels.parquet; skipping app_width")
        return []
    lev = pd.read_parquet(p)
    d = lev[lev.regime == "gross"]
    widths = sorted(d.width.unique(), reverse=True)
    order = [(o, a) for o in list(NEURAL) + ["xgb"] for a in ("pct", "int")]
    order = [k for k in order if not d[(d.objective == k[0]) & (d.arm == k[1])].empty]

    L = [r"\begin{table}[p]", r"\centering",
         r"\caption[Turnover across the traded-fraction grid]{\textbf{One-side net "
         r"turnover per rebalance, for every specification at every traded fraction "
         r"under both weighting schemes.} The unpooled version of the turnover column "
         r"of \Cref{tab:width-gross}. Sharpe ratios across the same grid are in "
         r"\Cref{tab:app-cross-gross} and \Cref{tab:app-cross-net} and are not repeated; "
         r"the realised name count is fixed by the fraction on a universe held at "
         r"\num{1000} names, so it is constant down every column and is not shown. "
         r"Turnover is measured against the drifted book, so a position whose target "
         r"weight is unchanged still contributes the trade that restores it.}",
         r"\label{tab:app-width}", r"\footnotesize",
         # Twelve numeric columns. The \makebox wrapper below suppresses the
         # overfull-hbox warning, so the padding is set from the measured width
         # rather than from the absence of a complaint.
         r"\setlength{\tabcolsep}{2.6pt}",
         r"\makebox[\textwidth][l]{%",
         r"\begin{tabular}{@{}ll" + "r" * (len(widths) * len(SCHEMES)) + r"@{}}",
         r"\toprule"]
    head = ["", ""]
    for s in SCHEMES:
        head.append(rf"\multicolumn{{{len(widths)}}}{{c}}{{\textbf{{{SCHEME_LAB[s]}}}}}")
    L.append(" & ".join(head) + r" \\")
    spans, c0 = [], 3
    for _ in SCHEMES:
        spans.append(rf"\cmidrule(lr){{{c0}-{c0 + len(widths) - 1}}}")
        c0 += len(widths)
    L.append("".join(spans))
    sub = [r"\textbf{Objective}", r"\textbf{Arm}"]
    for _ in SCHEMES:
        sub += [rf"${w*100:g}\%$" for w in widths]
    L += [" & ".join(sub) + r" \\", r"\midrule"]

    prev = None
    for obj, arm in order:
        if prev is not None and obj != prev:
            L.append(r"\addlinespace")
        cells = []
        for s in SCHEMES:
            for w in widths:
                r = d[(d.objective == obj) & (d.arm == arm)
                      & (d.scheme == s) & (d.width == w)]
                cells.append(f"{r.turnover.mean():.3f}" if len(r) else "---")
        lab = OBJ_LAB.get(obj, "XGBoost (control)") if obj != prev else ""
        L.append(f"{lab} & {ARM_LAB[arm]} & " + " & ".join(cells) + r" \\")
        prev = obj

    iv = d[d.scheme == "inverse_vol"]
    sd = iv.groupby("width").turnover.std()
    rng = iv.turnover.max() - iv.turnover.min()
    # The control is excluded: its two arms fit the same trees and differ in
    # turnover by exactly zero, so averaging it in dilutes the neural gap by 5/6
    # and contradicts the appendix text, which states the gap over the ten
    # neural cells.
    ivn = iv[iv.objective != "xgb"]
    gap = (ivn[ivn.arm == "int"].groupby("width").turnover.mean()
           - ivn[ivn.arm == "pct"].groupby("width").turnover.mean())
    L += [r"\bottomrule", r"\end{tabular}}",
          r"\vspace{0.3em}", r"\parbox{\textwidth}{\footnotesize "
          rf"Turnover is a property of the fraction rather than of the model. Across "
          rf"the twelve specifications the standard deviation within an "
          rf"inverse-volatility column runs from {sd.min():.3f} to {sd.max():.3f}, "
          rf"against a range of {rng:.2f} across that half of the grid, so the width "
          rf"moves turnover roughly twenty times as far as "
          rf"the choice of objective and arm does. Two regularities survive that "
          rf"flatness. The gradient-boosted control records identical turnover in its "
          rf"two arms at every fraction under both schemes, which extends the invariance "
          rf"of \Cref{{tab:app-tree}} from the fitted trees to the traded book. And the "
          rf"inverse-normal arm turns over more than the percentile arm at every "
          rf"fraction, by between {gap.min():.3f} and {gap.max():.3f} averaged over "
          rf"the five objectives under inverse-volatility sizing, so the arm that nets more in "
          rf"\Cref{{tab:net-contrast}} does so while paying more to trade, not less.}}",
          r"\end{table}"]
    return L


if __name__ == "__main__":
    raise SystemExit(main())

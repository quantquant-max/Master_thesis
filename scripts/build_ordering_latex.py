"""Ordering-quality tables for Chapter 5, emitted as LaTeX.

Answers one question and deliberately not another: does the representation arm
change how well the model ORDERS the cross-section? Whether a better ordering
translates into better economic performance is exactly the non-equivalence that
eq. (criteria-chain) asserts, so no performance statistic appears here. Mixing
the two into one table would beg the question the chapter is trying to settle.

Emits two tables:

  tab:rep-quality           the full 12-cell grid (five neural objectives plus the
                            tree control, in each of the two arms) -- full-sample
                            rank IC, rank IC
                            computed WITHIN each traded tail, and precision/recall
                            of each tail against the realised decile. No
                            position-discounted statistic: see the note at the
                            NDCG block below.
  tab:rep-ordering-delta    the inference. Levels pooled across the five neural
                            objectives with Newey-West HAC standard errors, and
                            the shape contrast (int - pct) as a paired per-date
                            test with the same HAC treatment used everywhere else
                            in the study.

The universe is exactly 1000 names per rebalance, so k=100 is literally the top
decile and the no-skill precision benchmark is exactly 0.10. That makes the
precision columns readable as lift without further normalisation.
"""
from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CACHE_DIR                                # noqa: E402
from src.inference import (                                     # noqa: E402
    hac_covariance, joint_family_test, newey_west_lag_rule)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ordering-tex")

RUNS = ROOT / "outputs" / "reports" / "runs"
OUT = ROOT / "outputs" / "reports"
TEX = ROOT / "thesis" / "master_thesis" / "tables"
NEURAL = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine")
# Three arms, in the order of the decomposition: the scale-matched cell sits
# between the two base arms because that is where it sits in eq. (delta-decomp).
ARMS = ("pct", "placebo", "int")
ARM_DIR = {"pct": "pct", "placebo": "pct_scaled", "int": "int"}
# The scale-matched arm is a five-cell neural addition; no gradient-boosted
# counterpart to it exists, so the control is read across the two base arms.
XGB_ARMS = ("pct", "int")
STEPS = (("scale", "pct", "placebo"), ("shape", "placebo", "int"),
         ("repr", "pct", "int"))
K = 100
LABEL = {"ranknet": "RankNet", "lambdarankic": "LambdaRankIC", "margin": "Margin ranking",
         "soft_spearman": "Soft-Spearman", "rankcosine": "RankCosine", "xgb": "XGBoost (control)"}
ARM_LABEL = {"pct": "Percentile", "placebo": "Scale-matched", "int": "Inverse-normal"}
ARM_SHORT = {"pct": "pct.", "placebo": "s.m.", "int": "int."}
STEP_HEAD = {"scale": r"$\Delta^{\text{scale}}$", "shape": r"$\Delta^{\text{shape}}$",
             "repr": r"$\Delta^{\text{repr}}$"}


def arms_for(obj: str) -> tuple[str, ...]:
    return XGB_ARMS if obj == "xgb" else ARMS


def drop_placebo() -> None:
    """Fall back to the two base arms when the scale-matched cells were not run.

    `--placebo` is optional on the sweep generator, so a reproduction without it
    is legitimate and must not fail here. Both module-level lists are rewritten
    together: leaving STEPS three-wide against a two-arm ARMS would index a cell
    that does not exist, halfway through the second table.
    """
    global ARMS, STEPS
    ARMS = XGB_ARMS
    STEPS = (("repr", "pct", "int"),)


def cell(obj: str, arm: str) -> str:
    stem = "xgb_ranknet" if obj == "xgb" else f"mlp_{obj}"
    return f"repr_{stem}__x_{ARM_DIR[arm]}"


def per_date(obj: str, arm: str) -> dict[str, pd.Series]:
    """Per-date ordering statistics for one grid cell."""
    sp = RUNS / cell(obj, arm) / "scores.parquet"
    s = pd.read_parquet(sp)
    sc = s["score"] if "score" in s.columns else s.iloc[:, 0]
    ic, top, bot, pl, rl, ps, rs = ({} for _ in range(7))
    for tau, g in sc.groupby(level="rebalance_date"):
        g = g.droplevel(0)
        if tau not in FWD.index.get_level_values(0):
            continue
        f = FWD.loc[tau]["fwd_ret"]
        common = g.index.intersection(f.index)
        n = len(common)
        if n < 2 * K:
            continue
        sv, fv = g.loc[common], f.loc[common]
        ic[tau] = spearmanr(sv.values, fv.values).statistic
        sr, fr = sv.rank(ascending=False), fv.rank(ascending=False)
        L, S = sv.index[sr <= K], sv.index[sr > n - K]
        rL, rS = fv.index[fr <= K], fv.index[fr > n - K]
        top[tau] = spearmanr(sv.loc[L].values, fv.loc[L].values).statistic
        bot[tau] = spearmanr(sv.loc[S].values, fv.loc[S].values).statistic
        pl[tau] = len(set(L) & set(rL)) / max(len(L), 1)
        rl[tau] = len(set(L) & set(rL)) / max(len(rL), 1)
        ps[tau] = len(set(S) & set(rS)) / max(len(S), 1)
        rs[tau] = len(set(S) & set(rS)) / max(len(rS), 1)
    f_ = lambda d: pd.Series(d, dtype=float).sort_index()
    return {"IC": f_(ic), "IC_top": f_(top), "IC_bot": f_(bot),
            "prec_top": f_(pl), "rec_top": f_(rl),
            "prec_bot": f_(ps), "rec_bot": f_(rs)}


def nw(x) -> tuple[float, float, float, int]:
    """Mean, Newey-West HAC standard error of the mean, t, T."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    lag = newey_west_lag_rule(T)
    var = float(hac_covariance((x - x.mean()).reshape(-1, 1), lag)[0, 0]) / T
    se = float(np.sqrt(var))
    return float(x.mean()), se, (float(x.mean()) / se if se > 0 else np.nan), T


def stars(p: float) -> str:
    return "$^{***}$" if p < 0.01 else "$^{**}$" if p < 0.05 else "$^{*}$" if p < 0.10 else ""


_STAR_RE = re.compile(r"\$\^\{(\*{1,3})\}\$")


def align_star_columns(rows: list[str]) -> list[str]:
    """Pad significance stars with \\phantom so decimal points line up.

    The numeric columns are plain `r`, which right-aligns the whole cell
    including its stars, so a cell carrying no star sits one star-width to the
    right of its starred neighbours and the decimal points fall out of line.
    Padding each cell up to the maximum star count *of its own column* fixes
    the alignment without changing any column's width: the widest cell in each
    column is the one that already carries that maximum, so it is untouched and
    the table's overall width is unchanged.
    """
    split = [r.rstrip().removesuffix(r"\\").split("&") for r in rows]
    width = max(len(cells) for cells in split)
    most = [0] * width
    for cells in split:
        for j, c in enumerate(cells):
            m = _STAR_RE.search(c)
            most[j] = max(most[j], len(m.group(1)) if m else 0)
    out = []
    for cells in split:
        padded = []
        for j, c in enumerate(cells):
            m = _STAR_RE.search(c)
            short = most[j] - (len(m.group(1)) if m else 0)
            c = c.strip()
            if short > 0:
                c += r"\phantom{$^{" + "*" * short + r"}$}"
            padded.append(c)
        out.append(" & ".join(padded) + r" \\")
    return out


def main() -> int:
    global FWD
    FWD = pd.read_parquet(CACHE_DIR / "fwd.parquet")
    TEX.mkdir(parents=True, exist_ok=True)

    # Decide the arm list before anything is cached or computed. The scale-matched
    # arm is all-or-nothing: a partial set would silently pool a decomposition over
    # a different subset of objectives in each row.
    have = [o for o in NEURAL
            if (RUNS / cell(o, "placebo") / "scores.parquet").exists()]
    if len(have) != len(NEURAL):
        if have:
            log.warning("scale-matched cells present for only %d of %d objectives (%s); "
                        "dropping the arm rather than pooling over a partial set",
                        len(have), len(NEURAL), ", ".join(have))
        else:
            log.info("no scale-matched cells; building the two-arm tables")
        drop_placebo()

    # The per-date pass is the expensive part (three Spearman correlations and
    # two set intersections per date per cell), so it is cached -- but the cache
    # is keyed on the runs it was built from, not merely on its own existence.
    # Keyed on nothing, a file left over from an earlier sweep reproduced that
    # sweep's per-date IC and precision series, with their HAC inference, into
    # two manuscript tables while every other table was rebuilt fresh.
    cache_path = OUT / "ordering_per_date.parquet"
    cache_key_path = OUT / "ordering_per_date.key.json"
    key = {}
    for obj in NEURAL + ("xgb",):
        for arm in arms_for(obj):
            meta = RUNS / cell(obj, arm) / "metadata.json"
            if meta.exists():
                try:
                    key[cell(obj, arm)] = json.loads(
                        meta.read_text(encoding="utf-8")).get("config_hash")
                except Exception:
                    key[cell(obj, arm)] = None
    stored = None
    if cache_key_path.exists():
        try:
            stored = json.loads(cache_key_path.read_text(encoding="utf-8"))
        except Exception:
            stored = None
    if cache_path.exists() and stored != key:
        log.warning("per-date cache was built from different runs; recomputing")
        cache_path.unlink()

    series: dict[tuple[str, str], dict[str, pd.Series]] = {}
    if cache_path.exists():
        flat = pd.read_parquet(cache_path)
        for (obj, arm), g in flat.groupby(["objective", "arm"]):
            series[(obj, arm)] = {c: g.set_index("rebalance_date")[c].sort_index()
                                  for c in g.columns
                                  if c not in ("objective", "arm", "rebalance_date")}
        log.info("loaded per-date cache (%d cells)", len(series))
    else:
        frames = []
        for obj in NEURAL + ("xgb",):
            for arm in arms_for(obj):
                if not (RUNS / cell(obj, arm) / "scores.parquet").exists():
                    log.warning("missing %s", cell(obj, arm))
                    continue
                series[(obj, arm)] = per_date(obj, arm)
                f = pd.DataFrame(series[(obj, arm)])
                f.index.name = "rebalance_date"
                frames.append(f.reset_index().assign(objective=obj, arm=arm))
                log.info("  %-14s %-8s done", obj, arm)
        if not frames:
            raise SystemExit(
                f"no scored cells found under {RUNS}: the ordering tables are "
                "built from scores.parquet, so there is nothing to compute. Run "
                "the sweep first."
            )
        pd.concat(frames, ignore_index=True).to_parquet(cache_path, index=False)
        cache_key_path.write_text(json.dumps(key, indent=2, sort_keys=True),
                                  encoding="utf-8")

    # NDCG is deliberately NOT reported. It is position-discounted, so it rewards
    # placing the best names earliest WITHIN the traded tail, and an equally
    # weighted fractile book pays for membership alone -- the ordering inside the
    # tail is worth nothing to it. Reporting a metric the portfolio does not
    # consume would invite exactly the criterion mismatch this thesis is about.
    # The statistic is still computed upstream in `table_ranking.parquet` for
    # anyone who wants it; it simply has no place in the results tables.
    rank_tab = pd.read_parquet(OUT / "table_ranking.parquet").set_index(["objective", "arm"])

    # Both tables assume the full grid. A cell missing here silently drops a row
    # from tab:rep-quality and would raise a KeyError halfway through
    # tab:rep-ordering-delta -- after the first table has already been written.
    # Fail before anything reaches disk.
    expected = [(o, a) for o in NEURAL + ("xgb",) for a in arms_for(o)]
    absent = [k for k in expected if k not in series]
    if absent:
        raise SystemExit(
            f"{len(absent)} of {len(expected)} grid cells are missing "
            f"({', '.join(cell(o, a) for o, a in absent)}); both ordering tables "
            "describe the full grid, so neither is written. The scale-matched arm "
            "requires --placebo on the representation generator."
        )

    # Cross-check: the IC and precision computed here must agree with the
    # pipeline's table for the same cells, else the two disagree about the data.
    # This is FATAL, not a log line. The per-date pass above is cached in a file
    # keyed on nothing, so the one thing standing between a leftover cache from
    # a previous sweep and two silently stale manuscript tables is this
    # comparison against freshly built artifacts.
    drift = []
    for (o, a) in series:
        if (o, a) not in rank_tab.index:
            continue
        for mine, theirs in (("IC", "IC_mean"), ("prec_top", "precision_long"),
                             ("prec_bot", "precision_short")):
            d = abs(series[(o, a)][mine].mean() - float(rank_tab.loc[(o, a), theirs]))
            if d > 1e-6:
                drift.append(f"{o}/{a} {mine}: {d:.8f}")
    if drift:
        raise SystemExit(
            "per-date statistics disagree with table_ranking.parquet:\n  "
            + "\n  ".join(drift)
            + f"\nThis normally means {cache_path} is left over from an earlier "
              "sweep. Delete it and re-run; no table has been written."
        )

    # ---------------- Table 1: the 18-cell grid ----------------
    L = []
    L.append(r"\begin{table}[!htbp]")
    L.append(r"\centering")
    L.append(r"\caption[Ordering quality across objectives and representation arms]{"
             r"\textbf{Ordering quality, measured on the score vectors alone.} "
             r"$\mathrm{IC}$ is the mean per-date Spearman correlation over the full "
             r"cross-section, $\mathrm{sd}$ its dispersion across dates and "
             r"$\mathrm{IR}$ their ratio. $\mathrm{IC}_L$ and $\mathrm{IC}_S$ are the "
             r"same coefficient computed \emph{within} the $k=100$ names selected on "
             r"each side; $P_L$ and $P_S$ are the precision of each predicted tail "
             r"against the realised decile. The universe is exactly $1000$ names, so a "
             r"no-skill model scores $0.100$. Recall matches precision to within "
             r"$0.0002$ and is not printed. The scale-matched arm has no "
             r"gradient-boosted counterpart.}")
    L.append(r"\label{tab:rep-quality}")
    L.append(r"\scriptsize")
    L.append(r"\begin{tabular}{@{}llrrrrrrr@{}}")
    L.append(r"\toprule")
    L.append(r"& & \multicolumn{3}{c}{\textbf{Rank IC, full cross-section}} & "
             r"\multicolumn{2}{c}{\textbf{Within tail}} & "
             r"\multicolumn{2}{c}{\textbf{Precision}} \\")
    L.append(r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}")
    L.append(r"\textbf{Objective} & \textbf{Arm} & mean & $\mathrm{sd}$ & $\mathrm{IR}$ "
             r"& $\mathrm{IC}_L$ & $\mathrm{IC}_S$ & $P_L$ & $P_S$ \\")
    L.append(r"\midrule")
    for obj in NEURAL + ("xgb",):
        if obj == "xgb":
            L.append(r"\addlinespace")
        emitted = 0
        for arm in arms_for(obj):
            if (obj, arm) not in series:
                continue
            d = series[(obj, arm)]
            # Label off the emitted-row counter, not the arm index: keying on
            # `j == 0` left the objective nameless whenever its first arm was
            # the missing one, so the surviving row read as a continuation of
            # the objective above it.
            name = LABEL[obj] if emitted == 0 else ""
            emitted += 1
            sd = d["IC"].std(ddof=1)
            L.append(
                f"{name} & {ARM_LABEL[arm]} & "
                f"{d['IC'].mean():.4f} & {sd:.4f} & {d['IC'].mean()/sd:.3f} & "
                f"{d['IC_top'].mean():+.4f} & {d['IC_bot'].mean():+.4f} & "
                f"{d['prec_top'].mean():.4f} & {d['prec_bot'].mean():.4f} \\\\")
        if obj != "xgb":
            L.append(r"\addlinespace")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{table}")
    (TEX / "ordering_quality.tex").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- Table 2: levels and the paired contrast ----------------
    METS = [("IC", r"Rank IC, full cross-section"),
            ("IC_top", r"Rank IC, within top decile"),
            ("IC_bot", r"Rank IC, within bottom decile"),
            ("prec_top", r"Precision, top decile"),
            ("prec_bot", r"Precision, bottom decile")]
    rec: dict = {"levels": {}, "contrast": {}}
    M = []
    M.append(r"\begin{table}[!htbp]")
    M.append(r"\centering")
    M.append(r"\caption[Inference on the ordering statistics]{\textbf{Ordering statistics "
             r"with inference, pooled across the five neural objectives.} Levels are "
             r"given for the percentile (pct.), scale-matched (s.m.) and "
             r"inverse-normal (int.) arms of \Cref{tab:arms}. "
             r"The rank IC and precision statistics are formed per rebalance date, "
             r"averaged across objectives, and tested with "
             r"Newey--West HAC standard errors. The information ratio is not: it is a "
             r"mean over a standard deviation and cannot be formed per date, so its "
             r"levels are the mean of the five per-objective full-sample ratios and its "
             r"contrasts come from the studentised circular block bootstrap the Sharpe "
             r"contrasts use, on a Ledoit--Wolf HAC standard error. "
             + (r"The three right-hand columns are the two steps "
                r"of \eqref{eq:delta-decomp} and their sum, each a \emph{paired} per-date "
                if len(STEPS) == 3 else
                r"The right-hand column is the \emph{paired} per-date ")
             + r"difference, so common variation cancels before the test. Precision "
             r"levels are tested against $0.100$ and the rank IC rows against zero; the "
             r"information ratio levels are not tested and carry no stars. "
             r"Stars mark \emph{unadjusted} values; of the seven ordering members of the "
             r"exploratory family only the information ratio and the tail asymmetry "
             r"survive Benjamini--Hochberg. $^{***}$, $^{**}$, "
             r"$^{*}$: $p<0.01$, $0.05$, $0.10$.}")
    M.append(r"\label{tab:rep-ordering-delta}")
    M.append(r"\footnotesize")
    M.append(r"\setlength{\tabcolsep}{3pt}")
    # Column geometry is derived from ARMS and STEPS rather than written out, so
    # one arm list and one step list drive the preamble, the spans, the rules, the
    # header and the cells together. A hand-written header can carry a column no
    # data row fills, which pads every row at the end and prints each statistic
    # one column left of its heading.
    n_arm, n_step = len(ARMS), len(STEPS)
    M.append(r"\begin{tabular}{@{}l" + "r" * (n_arm + n_step) + r"@{}}")
    M.append(r"\toprule")
    M.append(rf"& \multicolumn{{{n_arm}}}{{c}}{{\textbf{{Level by arm}}}} & "
             rf"\multicolumn{{{n_step}}}{{c}}{{\textbf{{Decomposition}}}} \\")
    M.append(rf"\cmidrule(lr){{2-{n_arm + 1}}}"
             rf"\cmidrule(lr){{{n_arm + 2}-{n_arm + n_step + 1}}}")
    M.append(r"\textbf{Statistic} & "
             + " & ".join(ARM_SHORT[a] for a in ARMS) + " & "
             + " & ".join(STEP_HEAD[s] for s, _, _ in STEPS) + r" \\")
    M.append(r"\midrule")
    body: list[str] = []
    for key, lab in METS:
        lv, cells = [], {}
        for arm in ARMS:
            pooled = pd.concat([series[(o, arm)][key] for o in NEURAL], axis=1).mean(axis=1)
            null = 0.10 if key.startswith("prec") else 0.0
            mu, se, t, T = nw(pooled - null)
            p = 2 * (1 - norm.cdf(abs(t)))
            lv.append(f"{mu + null:.4f}{stars(p)}")
            cells[arm] = {"mean": mu + null, "se": se, "t": t, "p": p, "T": T}
        rec["levels"][key] = cells
        rec["contrast"][key] = {}
        dl = []
        for step, lo, hi in STEPS:
            dif = pd.concat([series[(o, hi)][key] - series[(o, lo)][key]
                             for o in NEURAL], axis=1).mean(axis=1)
            mu, se, t, T = nw(dif)
            p = 2 * (1 - norm.cdf(abs(t)))
            rec["contrast"][key][step] = {"delta": mu, "se": se, "t": t, "p": p, "T": T,
                                          "ci": [mu - 1.96 * se, mu + 1.96 * se]}
            dl.append(f"${mu:+.4f}${stars(p)}")
        body.append(f"{lab} & " + " & ".join(lv) + " & " + " & ".join(dl) + r" \\")

    # The information ratio is a mean over a standard deviation, so it is not a
    # mean difference and does not go through `nw`. It is structurally a Sharpe
    # ratio and goes through the machinery the Sharpe contrasts use, with the
    # annualisation switched off.
    #
    # The LEVEL is the mean of the five per-objective ratios, not the ratio
    # computed on the objective-averaged series. For a non-linear statistic the
    # two differ, and only the first is consistent with the pooled contrast
    # underneath it, which joint_family_test forms as a mean of per-objective
    # contrasts. Pooling the series first also collects the diversification
    # benefit of averaging five imperfectly correlated coefficient series and
    # reports it as ranking skill: it puts the percentile arm at 0.373 against
    # 0.361, and inflates the total contrast from 0.091 to 0.097.
    lv, icir_rec = [], {"levels": {}, "contrast": {}}
    for arm in ARMS:
        per = [float(series[(o, arm)]["IC"].mean() / series[(o, arm)]["IC"].std(ddof=1))
               for o in NEURAL]
        v = float(np.mean(per))
        icir_rec["levels"][arm] = v
        lv.append(f"{v:.4f}")
    dl = []
    for step, lo, hi in STEPS:
        r = joint_family_test({o: (series[(o, lo)]["IC"], series[(o, hi)]["IC"])
                               for o in NEURAL},
                              n_boot=4000, seed=0, periods_per_year=1.0)["pooled"]
        icir_rec["contrast"][step] = {"delta": r["delta_sharpe"], "se": r["se"],
                                      "t": r["t"], "p": r["p_studentised"],
                                      "ci": [r["ci_low"], r["ci_high"]]}
        dl.append(f"${r['delta_sharpe']:+.4f}${stars(r['p_studentised'])}")
    rec["ic_information_ratio"] = icir_rec
    body.append(r"IC information ratio & " + " & ".join(lv) + " & " + " & ".join(dl) + r" \\")
    # Star padding is computed over every data row at once, so each column is
    # padded to its own maximum. The information-ratio row carries no stars by
    # design, which is precisely why it needs the padding to stay in line.
    body = align_star_columns(body)
    M.extend(body[:-1])
    M.append(r"\addlinespace")
    M.append(body[-1])
    M.append(r"\bottomrule")
    M.append(r"\end{tabular}")
    M.append(r"\end{table}")
    (TEX / "ordering_inference.tex").write_text("\n".join(M) + "\n", encoding="utf-8")

    # asymmetry between the two tails, pooled over the ten neural cells
    asym = pd.concat([series[(o, a)]["prec_bot"] - series[(o, a)]["prec_top"]
                      for o in NEURAL for a in ARMS], axis=1).mean(axis=1)
    mu, se, t, T = nw(asym)
    rec["tail_asymmetry"] = {"delta": mu, "se": se, "t": t,
                             "p": 2 * (1 - norm.cdf(abs(t))), "T": T}
    rec["k"] = K
    rec["universe_per_date"] = 1000
    (OUT / "ordering_inference.json").write_text(json.dumps(rec, indent=2, default=float),
                                                 encoding="utf-8")
    log.info("wrote %s and %s", TEX / "ordering_quality.tex", TEX / "ordering_inference.tex")
    print(json.dumps(rec["contrast"], indent=2, default=float))
    print("tail asymmetry:", json.dumps(rec["tail_asymmetry"], indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

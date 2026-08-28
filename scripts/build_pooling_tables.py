"""The two tables chapter 5 needs that no other builder produces.

  tab:rep-dissociation  Each step of the representation decomposition against the
                        ordering statistic and the Sharpe component it moves. The
                        point of the table is that the two steps move DIFFERENT
                        things, so every cell is a test and not a description.

  tab:rep-pooling       Whether the five ranking objectives may be pooled. Section
                        5.8 rests on this and so, transitively, does every pooled
                        figure in chapters 6 to 9, which is why it regenerates from
                        the run artefacts rather than living in a notebook.

Two families are tested per statistic. LEVELS asks whether the objectives differ
from one another within an arm. CONTRASTS asks whether the effect of the
representation is the same across objectives, which is the question pooling
actually turns on: objectives may sit at different levels and still agree about
the treatment. For a Sharpe ratio the contrast comparison is a difference of two
Sharpe differences, which no helper in src.inference computes, so it is
bootstrapped here off the same circular block scheme.

Reads frozen scores and evaluation series; no model is refit.
"""
from __future__ import annotations

import itertools
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CACHE_DIR                      # noqa: E402
from src.inference import (                           # noqa: E402
    joint_family_test, newey_west_lag_rule, pitman_morgan_test,
    _block_length, _circular_block_index,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pooling")

RUNS = ROOT / "outputs" / "reports" / "runs"
OUT = ROOT / "outputs" / "reports"
TEX = ROOT / "thesis" / "master_thesis" / "tables"

OBJECTIVES = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine")
SHORT = {"ranknet": "RN", "lambdarankic": "LRIC", "margin": "MAR",
         "soft_spearman": "SS", "rankcosine": "RC"}
ARM_DIR = {"pct": "pct", "placebo": "pct_scaled", "int": "int"}
ARMS = ("pct", "placebo", "int")
STEPS = (("scale", "pct", "placebo"), ("shape", "placebo", "int"),
         ("total", "pct", "int"))
STEP_LAB = {"scale": r"Scale (pct $\to$ s.m.)", "shape": r"Shape (s.m.\ $\to$ int)",
            "total": r"Total (pct $\to$ int)"}
BOOK = "inverse_vol|0.1000"
K = 100
N_BOOT = 4000
ANN = 12.0


# ---------------------------------------------------------------------------
# Series assembly
# ---------------------------------------------------------------------------
def _ordering_series(scores: pd.Series, fwd: pd.DataFrame) -> pd.DataFrame:
    """Per-date ordering statistics, matching src.metrics definitions."""
    rec = {}
    for tau, s in scores.groupby(level="rebalance_date"):
        s = s.droplevel(0)
        if tau not in fwd.index.get_level_values(0):
            continue
        f = fwd.loc[tau]["fwd_ret"]
        common = s.index.intersection(f.index)
        n = len(common)
        if n < 20:
            continue
        s_v, f_v = s.loc[common], f.loc[common]
        row = {"ic": float(spearmanr(s_v.values, f_v.values).statistic)}
        if n >= 2 * K:
            sr, fr = s_v.rank(ascending=False), f_v.rank(ascending=False)
            real_l = set(f_v.index[fr <= K])
            real_s = set(f_v.index[fr > n - K])
            row["ptop"] = len(set(s_v.index[sr <= K]) & real_l) / K
            row["pbot"] = len(set(s_v.index[sr > n - K]) & real_s) / K
        rec[tau] = row
    return pd.DataFrame.from_dict(rec, orient="index").sort_index()


def load_series() -> dict:
    """{(objective, arm): DataFrame[ic, ptop, pbot, ret_gross, ret_net]}"""
    fwd = pd.read_parquet(CACHE_DIR / "fwd.parquet")
    out = {}
    for obj in OBJECTIVES:
        for arm in ARMS:
            d = RUNS / f"repr_mlp_{obj}__x_{ARM_DIR[arm]}"
            if not (d / "scores.parquet").exists():
                log.warning("missing cell %s", d.name)
                continue
            o = _ordering_series(pd.read_parquet(d / "scores.parquet")["score"], fwd)
            ev = pd.read_parquet(d / "evaluation_series.parquet")
            o["ret_gross"] = ev[f"{BOOK}|gross"].reindex(o.index)
            o["ret_net"] = ev[f"{BOOK}|net"].reindex(o.index)
            out[(obj, arm)] = o
            log.info("  %-14s %-8s n=%d", obj, arm, len(o))
    return out


def col(series, name, obj, arm):
    return series[(obj, arm)][name].dropna()


def pooled_diff_series(series, name, lo, hi):
    """Per-date difference series averaged over objectives (a linear pooling)."""
    d = []
    for o in OBJECTIVES:
        j = pd.concat([col(series, name, o, lo).rename("a"),
                       col(series, name, o, hi).rename("b")], axis=1).dropna()
        d.append((j.b - j.a).rename(o))
    return pd.concat(d, axis=1).dropna().mean(axis=1)


def hac_se_mean(d, lag=None):
    n = len(d)
    lag = newey_west_lag_rule(n) if lag is None else lag
    x = np.asarray(d, float) - np.mean(d)
    s = float(x @ x) / n
    for k in range(1, lag + 1):
        s += 2.0 * (1.0 - k / (lag + 1.0)) * (float(x[k:] @ x[:-k]) / n)
    return float(np.sqrt(max(s, 0.0) / n))


def stars(p):
    return "$^{***}$" if p < 0.01 else "$^{**}$" if p < 0.05 else "$^{*}$" if p < 0.10 else ""


# ---------------------------------------------------------------------------
# The dissociation table
# ---------------------------------------------------------------------------
def pooled_log_var_ratio(series, name, lo, hi, seed=11, n_boot=2000):
    """Mean of the five per-objective log variance ratios, one joint bootstrap.

    Pooling the STATISTIC rather than the series, to match the operator every
    other pooled figure in the study uses.
    """
    frames = {}
    for o in OBJECTIVES:
        frames[(o, 0)] = col(series, name, o, lo)
        frames[(o, 1)] = col(series, name, o, hi)
    j = pd.concat(frames, axis=1).dropna()
    n = len(j)
    A = {o: j[(o, 0)].to_numpy() for o in OBJECTIVES}
    B = {o: j[(o, 1)].to_numpy() for o in OBJECTIVES}

    def stat(idx=None):
        return float(np.mean([
            np.log(np.var(B[o] if idx is None else B[o][idx], ddof=1)
                   / np.var(A[o] if idx is None else A[o][idx], ddof=1))
            for o in OBJECTIVES]))

    L = stat()
    rng = np.random.default_rng(seed)
    blk = _block_length(n)
    bs = np.array([stat(_circular_block_index(rng, n, blk)) for _ in range(n_boot)])
    se = float(bs.std(ddof=1))
    p = float(np.mean(np.abs(bs - L) >= abs(L)))
    # per-objective count of individual rejections, Pitman-Morgan
    n_rej = sum(1 for o in OBJECTIVES
                if (pitman_morgan_test(A[o], B[o]) or {"p": 1.0})["p"] < 0.05)
    return {"log_ratio": L, "ratio": float(np.exp(L)), "se": se,
            "t": L / se if se > 0 else np.nan, "p": p, "n_reject": n_rej}


def pooled_log_var_gap(series, name, lo, mid, hi, seed=17, n_boot=2000):
    """log var(hi) - 2 log var(mid) + log var(lo), pooled over objectives.

    The dispersion analogue of shape minus scale, and the reason it needs its
    own estimator rather than arithmetic on the two rows above: the two steps
    SHARE the middle arm, so their errors are correlated and the gap has to be
    resampled jointly. Differencing the two printed standard errors would assume
    a covariance that is not there.

    Same circular-block bootstrap, same pooling operator (mean of the five
    per-objective statistics) as `pooled_log_var_ratio`, so the gap and the rows
    it summarises are estimated the same way on the same blocks.
    """
    frames = {}
    for o in OBJECTIVES:
        for k, arm in enumerate((lo, mid, hi)):
            frames[(o, k)] = col(series, name, o, arm)
    j = pd.concat(frames, axis=1).dropna()
    n = len(j)
    X = {(o, k): j[(o, k)].to_numpy() for o in OBJECTIVES for k in range(3)}

    def stat(idx=None):
        def lv(o, k):
            v = X[(o, k)] if idx is None else X[(o, k)][idx]
            return np.log(np.var(v, ddof=1))
        return float(np.mean([lv(o, 2) - 2.0 * lv(o, 1) + lv(o, 0)
                              for o in OBJECTIVES]))

    L = stat()
    rng = np.random.default_rng(seed)
    blk = _block_length(n)
    bs = np.array([stat(_circular_block_index(rng, n, blk)) for _ in range(n_boot)])
    se = float(bs.std(ddof=1))
    p = float(np.mean(np.abs(bs - L) >= abs(L)))
    return {"log_ratio": L, "ratio": float(np.exp(L)), "se": se,
            "t": L / se if se > 0 else np.nan, "p": p, "n_obs": int(n)}


def dissociation_gap(series) -> dict:
    """Shape minus scale, tested directly.

    The table tests each step against zero, and a double dissociation cannot be
    read off which of those rows carry stars. That is a comparison of
    significances rather than a test of a difference: two nearly equal estimates
    land on opposite sides of a threshold whenever their standard errors differ,
    which is exactly the situation on the return column, where the steps are
    +1.68% and +1.95% with standard errors of 1.51 and 0.80 points.

    For the two mean channels the gap is the mean of a per-date series, so its
    HAC standard error is the joint one and it reconciles with the rows above by
    construction. For the two dispersion channels see `pooled_log_var_gap`.
    """
    out: dict = {}
    for key, name, scale in (("ic_mean", "ic", 1.0), ("ret", "ret_gross", ANN)):
        d_scale = pooled_diff_series(series, name, "pct", "placebo")
        d_shape = pooled_diff_series(series, name, "placebo", "int")
        j = pd.concat([d_scale.rename("s"), d_shape.rename("h")], axis=1).dropna()
        g = (j["h"] - j["s"]).to_numpy()
        se = hac_se_mean(g)
        t = float(g.mean()) / se if se > 0 else np.nan
        out[key] = {"d": float(g.mean()) * scale, "se": se * scale, "t": t,
                    "p": float(2 * norm.sf(abs(t))), "n_obs": int(len(g))}
    out["ic_var"] = pooled_log_var_gap(series, "ic", "pct", "placebo", "int", seed=17)
    out["vol"] = pooled_log_var_gap(series, "ret_gross", "pct", "placebo", "int",
                                    seed=19)
    log.info("  gap    IC %+0.5f (p %.3f) | sd ratio %.3f (p %.4f) | "
             "ret %+.2f%% (p %.3f) | vol ratio %.3f (p %.4f)",
             out["ic_mean"]["d"], out["ic_mean"]["p"],
             np.exp(out["ic_var"]["log_ratio"] / 2), out["ic_var"]["p"],
             100 * out["ret"]["d"], out["ret"]["p"],
             np.exp(out["vol"]["log_ratio"] / 2), out["vol"]["p"])
    return out


def dissociation(series) -> dict:
    res = {}
    for name, lo, hi in STEPS:
        d = pooled_diff_series(series, "ic", lo, hi)
        se = hac_se_mean(d.to_numpy())
        t = float(d.mean()) / se
        ic_mean = {"d": float(d.mean()), "se": se, "t": t,
                   "p": float(2 * norm.sf(abs(t)))}
        ic_var = pooled_log_var_ratio(series, "ic", lo, hi)

        # Return channel, pooled as the mean of the per-objective difference
        # series. For a mean the two pooling operators coincide, so this matches
        # the mean-of-statistics convention used everywhere else.
        dr = pooled_diff_series(series, "ret_gross", lo, hi)
        se_r = hac_se_mean(dr.to_numpy())
        t_r = float(dr.mean()) / se_r
        ret = {"d_ann": float(dr.mean()) * ANN, "se_ann": se_r * ANN, "t": t_r,
               "p": float(2 * norm.sf(abs(t_r)))}
        vol = pooled_log_var_ratio(series, "ret_gross", lo, hi, seed=13)

        # The same two return-channel statistics on the costed book. The table
        # reports the gross columns; ch.5 states the net counterparts in prose,
        # and they are computed here so that sentence has a producer.
        dn = pooled_diff_series(series, "ret_net", lo, hi)
        se_n = hac_se_mean(dn.to_numpy())
        t_n = float(dn.mean()) / se_n
        ret_net = {"d_ann": float(dn.mean()) * ANN, "se_ann": se_n * ANN, "t": t_n,
                   "p": float(2 * norm.sf(abs(t_n)))}
        vol_net = pooled_log_var_ratio(series, "ret_net", lo, hi, seed=13)

        res[name] = {"ic_mean": ic_mean, "ic_var": ic_var, "ret": ret, "vol": vol,
                     "ret_net": ret_net, "vol_net": vol_net}
        log.info("  %-6s IC %+0.5f (p %.3f) | sd ratio %.3f (p %.4f) | "
                 "ret %+.2f%% (p %.3f) | vol ratio %.3f (p %.4f)",
                 name, ic_mean["d"], ic_mean["p"], np.exp(ic_var["log_ratio"] / 2),
                 ic_var["p"], 100 * ret["d_ann"], ret["p"],
                 np.exp(vol["log_ratio"] / 2), vol["p"])
    res["gap"] = dissociation_gap(series)
    return res


def write_dissociation(res: dict) -> None:
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[The two steps move different things]{\textbf{Each step of "
         r"\eqref{eq:delta-decomp} against the ordering statistic and the Sharpe "
         r"component it moves.} Steps run percentile (pct) to scale-matched (s.m.) to inverse-normal (int). Every cell is a paired test on the monthly series, "
         r"pooled as the mean of the five per-objective statistics. The rank IC columns "
         r"are measured on the score vectors and the return and volatility columns on "
         r"the resulting book at the headline decile under inverse-volatility sizing, gross, so the two halves are one intervention seen at two points "
         r"in the chain. Mean columns carry Newey--West HAC standard errors; dispersion "
         r"columns give the ratio of standard deviations and the $p$-value of a "
         r"circular block bootstrap on the pooled log variance ratio, which has a block "
         r"length rather than a bandwidth, and in parentheses how many of "
         r"the five objectives reject individually under Pitman--Morgan. The last "
         r"row tests the difference between the two steps directly: a dissociation "
         r"is a claim about a difference, and reading one off which of the rows "
         r"above carry stars would compare significances instead of testing one. "
         r"It is not the difference of the two standard errors either -- the steps "
         r"share the scale-matched arm, so their errors are correlated and the gap "
         r"is estimated jointly. "
         r"$^{***}$, $^{**}$, $^{*}$: $p<0.01$, $0.05$, $0.10$.}",
         r"\label{tab:rep-dissociation}", r"\small",
         r"\setlength{\tabcolsep}{5pt}",
         r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"& \multicolumn{2}{c}{\textbf{Ordering (score vectors)}} "
         r"& \multicolumn{2}{c}{\textbf{Economics (traded book)}} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"\textbf{Step} & mean rank IC & s.d.\ of rank IC "
         r"& ann.\ return & ann.\ volatility \\", r"\midrule"]
    for name, _, _ in STEPS:
        r = res[name]
        icm, icv, ret, vol = r["ic_mean"], r["ic_var"], r["ret"], r["vol"]
        L.append(
            f"{STEP_LAB[name]} & "
            f"${icm['d']:+.5f}${stars(icm['p'])} & "
            f"${np.exp(icv['log_ratio']/2):.3f}${stars(icv['p'])} "
            f"\\,\\scriptsize({icv['n_reject']}/5) & "
            f"${100*ret['d_ann']:+.2f}$\\%{stars(ret['p'])} & "
            f"${np.exp(vol['log_ratio']/2):.3f}${stars(vol['p'])} "
            f"\\,\\scriptsize({vol['n_reject']}/5) \\\\")
    # The contrast row. Without it a double dissociation can only be read off
    # which of the rows above carry stars, which compares significances instead
    # of testing a difference.
    g = res.get("gap")
    if g:
        L += [r"\addlinespace"]
        L.append(
            f"Shape $-$ scale & "
            f"${g['ic_mean']['d']:+.5f}${stars(g['ic_mean']['p'])} & "
            f"${np.exp(g['ic_var']['log_ratio']/2):.3f}${stars(g['ic_var']['p'])} & "
            f"${100*g['ret']['d']:+.2f}$\\%{stars(g['ret']['p'])} & "
            f"${np.exp(g['vol']['log_ratio']/2):.3f}${stars(g['vol']['p'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "rep_dissociation.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote rep_dissociation.tex")


# ---------------------------------------------------------------------------
# The pooling table
# ---------------------------------------------------------------------------
def _mean_family(pairs, n_boot=N_BOOT, seed=1):
    """Paired mean differences for a family, off one circular block bootstrap."""
    names = list(pairs)
    frames = []
    for k in names:
        a, b = pairs[k]
        frames.append(a.rename((k, "a")))
        frames.append(b.rename((k, "b")))
    j = pd.concat(frames, axis=1).dropna()
    n = len(j)
    D = {k: (j[(k, "b")] - j[(k, "a")]).to_numpy(float) for k in names}
    point = {k: float(D[k].mean()) for k in names}
    se = {k: hac_se_mean(D[k]) for k in names}
    t = {k: (point[k] / se[k] if se[k] > 0 else np.nan) for k in names}
    rng = np.random.default_rng(seed)
    blk = _block_length(n)
    tb = np.full((n_boot, len(names)), np.nan)
    for i in range(n_boot):
        idx = _circular_block_index(rng, n, blk)
        for jx, k in enumerate(names):
            d = D[k][idx]
            s = hac_se_mean(d)
            if s > 0:
                tb[i, jx] = (d.mean() - point[k]) / s
    maxt = np.nanmax(np.abs(tb), axis=1)
    p_rw = {k: float(np.mean(maxt[np.isfinite(maxt)] >= abs(t[k]))) for k in names}
    return point, t, p_rw


def _sharpe(x):
    x = np.asarray(x, float)
    return float(x.mean() * ANN / (x.std(ddof=1) * np.sqrt(ANN)))


def _dd_family(series, name, lo, hi, n_boot=N_BOOT, seed=3):
    """Difference of two Sharpe differences, all ten objective pairs."""
    frames = {}
    for o in OBJECTIVES:
        frames[(o, 0)] = col(series, name, o, lo)
        frames[(o, 1)] = col(series, name, o, hi)
    j = pd.concat(frames, axis=1).dropna()
    n = len(j)
    A = {o: j[(o, 0)].to_numpy() for o in OBJECTIVES}
    B = {o: j[(o, 1)].to_numpy() for o in OBJECTIVES}
    pairs = list(itertools.combinations(OBJECTIVES, 2))

    def dd(idx=None):
        d = {o: _sharpe(B[o] if idx is None else B[o][idx])
             - _sharpe(A[o] if idx is None else A[o][idx]) for o in OBJECTIVES}
        return np.array([d[x] - d[y] for x, y in pairs])

    point = dd()
    rng = np.random.default_rng(seed)
    blk = _block_length(n)
    Bs = np.array([dd(_circular_block_index(rng, n, blk)) for _ in range(n_boot)])
    se = Bs.std(axis=0, ddof=1)
    t = point / np.where(se > 0, se, np.nan)
    tb = (Bs - point) / np.where(se > 0, se, np.nan)
    maxt = np.nanmax(np.abs(tb), axis=1)
    p_rw = np.array([float(np.mean(maxt >= abs(ti))) for ti in t])
    return int((p_rw < 0.05).sum()), float(np.nanmax(np.abs(t)))


def pooling(series) -> dict:
    out = {"levels": {}, "contrasts": {}, "equivalence": {}, "spread": {},
           "operator": {}}

    # --- Sharpe-type statistics, both cost regimes and the IC information ratio
    for key, name, ppy in [("sharpe_gross", "ret_gross", ANN),
                           ("sharpe_net", "ret_net", ANN),
                           ("icir", "ic", 1.0)]:
        lev, mx = {}, 0.0
        for arm in ARMS:
            pr = {f"{SHORT[x]}-{SHORT[y]}": (col(series, name, x, arm),
                                             col(series, name, y, arm))
                  for x, y in itertools.combinations(OBJECTIVES, 2)}
            r = joint_family_test(pr, n_boot=N_BOOT, seed=1, periods_per_year=ppy)
            c = [r["contrasts"][k] for k in pr]
            lev[arm] = sum(1 for z in c if z["p_romano_wolf"] < 0.05)
            mx = max(mx, max(abs(z["t"]) for z in c))
        out["levels"][key] = {"counts": lev, "max_t": mx}
        if key != "icir":
            con, cmx = {}, 0.0
            for step, lo, hi in STEPS:
                nsig, m = _dd_family(series, name, lo, hi)
                con[step] = nsig
                cmx = max(cmx, m)
            out["contrasts"][key] = {"counts": con, "max_t": cmx}

    # --- mean-type statistics
    for key, name in [("ic", "ic"), ("ptop", "ptop"), ("pbot", "pbot")]:
        lev, mx = {}, 0.0
        for arm in ARMS:
            pr = {f"{SHORT[x]}-{SHORT[y]}": (col(series, name, x, arm),
                                             col(series, name, y, arm))
                  for x, y in itertools.combinations(OBJECTIVES, 2)}
            _, t, p_rw = _mean_family(pr)
            lev[arm] = sum(1 for k in pr if p_rw[k] < 0.05)
            mx = max(mx, max(abs(t[k]) for k in pr))
        out["levels"][key] = {"counts": lev, "max_t": mx}
        con, cmx = {}, 0.0
        for step, lo, hi in STEPS:
            ds = {o: (col(series, name, o, hi) - col(series, name, o, lo)).dropna()
                  for o in OBJECTIVES}
            pr = {f"{SHORT[x]}-{SHORT[y]}": (ds[x], ds[y])
                  for x, y in itertools.combinations(OBJECTIVES, 2)}
            _, t, p_rw = _mean_family(pr, seed=2)
            con[step] = sum(1 for k in pr if p_rw[k] < 0.05)
            cmx = max(cmx, max(abs(t[k]) for k in pr))
        out["contrasts"][key] = {"counts": con, "max_t": cmx}

    # --- equivalence against a margin equal to the pooled total contrast
    for key, name in [("sharpe_gross", "ret_gross"), ("sharpe_net", "ret_net")]:
        margin = abs(np.mean([_sharpe(col(series, name, o, "int"))
                              - _sharpe(col(series, name, o, "pct"))
                              for o in OBJECTIVES]))
        eq = {}
        for arm in ARMS:
            pr = {f"{SHORT[x]}-{SHORT[y]}": (col(series, name, x, arm),
                                             col(series, name, y, arm))
                  for x, y in itertools.combinations(OBJECTIVES, 2)}
            r = joint_family_test(pr, n_boot=N_BOOT, seed=1, periods_per_year=ANN)
            n_eq = 0
            for k in pr:
                v = r["contrasts"][k]
                d, se = v["delta_sharpe"], v["se"]
                if max(norm.sf((d + margin) / se), norm.sf((margin - d) / se)) < 0.05:
                    n_eq += 1
            eq[arm] = n_eq
        out["equivalence"][key] = {"margin": float(margin), "counts": eq}

    # --- magnitude and operator checks
    for key, name in [("sharpe_gross", "ret_gross"), ("sharpe_net", "ret_net")]:
        sp, bk, mn = {}, {}, {}
        for arm in ARMS:
            s = {o: _sharpe(col(series, name, o, arm)) for o in OBJECTIVES}
            sp[arm] = float(max(s.values()) - min(s.values()))
            mn[arm] = float(np.mean(list(s.values())))
            book = pd.concat([col(series, name, o, arm) for o in OBJECTIVES],
                             axis=1).dropna().mean(axis=1)
            bk[arm] = _sharpe(book)
        out["spread"][key] = sp
        out["operator"][key] = {"mean_of_sharpes": mn, "sharpe_of_book": bk}
    return out


ROW_LAB = [("sharpe_gross", "Sharpe, gross"), ("sharpe_net", "Sharpe, net"),
           ("ic", "Mean rank IC"), ("icir", "IC information ratio"),
           ("ptop", "Precision, top"), ("pbot", "Precision, bottom")]


def write_pooling(res: dict) -> None:
    L = [r"\begin{table}[!htbp]", r"\centering",
         r"\caption[May the objectives be pooled?]{\textbf{Homogeneity of the five "
         r"ranking objectives.} Arms are the percentile (pct), scale-matched (s.m.) and inverse-normal (int) encodings of \Cref{tab:arms}. Each entry counts, out of the ten pairwise objective "
         r"comparisons, how many are significant at $5\%$ after a family correction taken "
         r"off one joint circular block bootstrap. The correction is a Romano--Wolf "
         r"stepdown for the two Sharpe rows and the information ratio at the level stage; "
         r"every other entry carries a single-step maximum-statistic correction, which is "
         r"uniformly the more conservative of the two. That includes both precision rows, "
         r"which hold the only non-zero counts in the two blocks above the equivalence "
         r"tests. \emph{Levels} compares the objectives "
         r"inside an arm; \emph{contrasts} compares the effect of the representation "
         r"across them --- a difference of two Sharpe differences on the Sharpe rows, of "
         r"two mean differences on the rank IC and precision rows. A low count is what "
         r"pooling requires: objectives may sit at different levels, as they do for "
         r"precision, and still agree about the treatment. $|t|_{\max}$ is the largest "
         r"$|t|$ in that family. The lower blocks add a two-one-sided-test count of "
         r"pairs demonstrably closer than the pooled contrast, and the best-to-worst "
         r"spread within an arm, to be read against a total of $+0.370$. The "
         r"equivalence margin is the pooled contrast itself, estimated on the same "
         r"months and carrying a standard error of $0.083$ gross and $0.078$ net that "
         r"the test treats as zero; those counts are also the only ones in the table "
         r"without a family correction, so both read as upper bounds.}",
         r"\label{tab:rep-pooling}", r"\footnotesize",
         r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
         r"& \multicolumn{4}{c}{\textbf{Levels, within arm}} "
         r"& \multicolumn{4}{c}{\textbf{Contrasts, across objectives}} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"\textbf{Statistic} & pct & s.m. & int & $|t|_{\max}$ "
         r"& scale & shape & total & $|t|_{\max}$ \\", r"\midrule"]
    for key, lab in ROW_LAB:
        lv = res["levels"][key]
        cells = [f"{lv['counts'][a]}/10" for a in ARMS] + [f"{lv['max_t']:.2f}"]
        if key in res["contrasts"]:
            cn = res["contrasts"][key]
            cells += [f"{cn['counts'][s]}/10" for s, _, _ in STEPS] \
                + [f"{cn['max_t']:.2f}"]
        else:
            cells += ["---"] * 4
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    eq = res["equivalence"]["sharpe_gross"]
    eqn = res["equivalence"]["sharpe_net"]
    sp = res["spread"]["sharpe_gross"]
    # The lower blocks are three-column facts. Spanning them across the nine
    # data columns with explanatory text is what pushed this table past the text
    # block, so the explanation lives in the caption and only the numbers stay.
    L += [r"\midrule",
          r"\multicolumn{9}{@{}l}{\emph{Pairs equivalent at the $5\%$ level}} \\",
          f"\\quad gross, margin ${eq['margin']:.3f}$ & "
          + " & ".join(f"{eq['counts'][a]}/10" for a in ARMS)
          + r" & & & & & \\",
          f"\\quad net, margin ${eqn['margin']:.3f}$ & "
          + " & ".join(f"{eqn['counts'][a]}/10" for a in ARMS)
          + r" & & & & & \\",
          r"\addlinespace",
          r"\multicolumn{9}{@{}l}{\emph{Within-arm spread, gross Sharpe}} \\",
          r"\quad best $-$ worst objective & "
          + " & ".join(f"{sp[a]:.3f}" for a in ARMS)
          + r" & & & & & \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX / "rep_pooling.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote rep_pooling.tex")


# ---------------------------------------------------------------------------
def main() -> int:
    series = load_series()
    missing = [(o, a) for o in OBJECTIVES for a in ARMS if (o, a) not in series]
    if missing:
        log.warning("skipping both tables: %d cells absent (%s). The scale-control "
                    "arm requires --placebo on the sweep generator.",
                    len(missing), ", ".join(f"{o}/{a}" for o, a in missing[:4]))
        return 0

    log.info("dissociation tests ...")
    dis = dissociation(series)
    write_dissociation(dis)

    log.info("pooling tests (this is the slow one) ...")
    pool = pooling(series)
    write_pooling(pool)

    (OUT / "pooling_inference.json").write_text(
        json.dumps({"dissociation": dis, "pooling": pool}, indent=2, default=float),
        encoding="utf-8")
    log.info("wrote pooling_inference.json")

    print("\n=== pooling summary ===")
    for key, lab in ROW_LAB:
        lv = pool["levels"][key]
        s = f"  {lab:28s} levels " + " ".join(
            f"{lv['counts'][a]}/10" for a in ARMS) + f"  max|t|={lv['max_t']:.2f}"
        if key in pool["contrasts"]:
            cn = pool["contrasts"][key]
            s += "   contrasts " + " ".join(
                f"{cn['counts'][st]}/10" for st, _, _ in STEPS) + f"  max|t|={cn['max_t']:.2f}"
        print(s)
    for key in ("sharpe_gross", "sharpe_net"):
        op = pool["operator"][key]
        print(f"  {key}: mean-of-Sharpes total "
              f"{op['mean_of_sharpes']['int'] - op['mean_of_sharpes']['pct']:+.3f}"
              f"   book total "
              f"{op['sharpe_of_book']['int'] - op['sharpe_of_book']['pct']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

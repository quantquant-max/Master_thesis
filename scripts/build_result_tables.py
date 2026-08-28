"""Assemble every reported metric from the completed sweep, with inference.

Consumes the frozen run artefacts (summary.json + evaluation_series.parquet) and
emits one JSON of results plus tidy parquet tables. Nothing here re-runs a model
or a backtest; it reads what the sweep and `replay_evaluation.py` produced.

Inference follows a three-tier family structure, declared here rather than
implied, because the study makes far more inferential statements than the
handful the headline endpoint covers:

  PRIMARY (m=1)
      The pooled shape contrast: the equally weighted mean across the five
      objectives, tested by a joint circular block bootstrap that resamples
      months ONCE and recomputes every cell, so cross-objective dependence is
      carried by the bootstrap. This matches how the thesis actually reads the
      evidence -- direction and consistency across objectives -- rather than
      testing one hypothesis five times and paying a fivefold penalty for it.

  SECONDARY (m=5, Romano-Wolf stepdown, gatekept on the primary)
      The per-objective shape contrasts. Romano-Wolf rather than Holm because
      the five statistics are strongly dependent (same months, books sharing
      most of their names), which is exactly the case where stepdown beats
      Bonferroni-type bounds.

  EXPLORATORY (Benjamini-Hochberg, q=0.10, labelled as such)
      Width contrasts, weighting contrasts, gross-vs-net contrasts, rank-IC
      contrasts, and the per-cell factor alphas. These are reported as
      description, not confirmation.

Usage:  python scripts/build_result_tables.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import inference as inf   # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tables")

RUNS = ROOT / "outputs" / "reports" / "runs"
OUT = ROOT / "outputs" / "reports"
OBJECTIVES = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine")
ARMS = ("pct", "int")
# Widest first. The quintile is wider than the headline decile, so the width
# axis brackets the reported operating point instead of stopping at it.
WIDTHS = (0.20, 0.10, 0.05, 0.025, 0.01)
HEADLINE_WIDTH = 0.10
SCHEMES = ("inverse_vol", "equal")
PPY = 12.0
N_BOOT = 4000


PLACEBO_ARM = "pct_scaled"
# The convergence-matched sweep began as two objectives and now covers all
# five in all three arms. Discovered from disk rather than declared, so the
# control reports what was actually run instead of what it was once scoped to.
CM_ARMS = ("pct", PLACEBO_ARM, "int")


def _cm_objectives() -> tuple[str, ...]:
    return tuple(o for o in OBJECTIVES
                 if all((RUNS / f"cm_mlp_{o}__x_{a}" / "evaluation_series.parquet").exists()
                        for a in ("pct", "int")))


def _aligned(a: pd.Series, b: pd.Series):
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(joined) < 24:
        return None, None
    return (joined["a"].to_numpy(dtype=np.float64),
            joined["b"].to_numpy(dtype=np.float64))


def _jk_fields(a: pd.Series, b: pd.Series) -> dict:
    """Jobson-Korkie/Memmel closed form, carried beside every paired contrast.

    The protocol reports it next to the HAC delta-method headline as the test a
    reader is most likely to know (ch3); implemented in `inf.jobson_korkie_memmel`.
    """
    A, B = _aligned(a, b)
    if A is None:
        return {}
    delta, se = inf.jobson_korkie_memmel(A, B, periods_per_year=PPY)
    if not (np.isfinite(se) and se > 0):
        return {}
    from scipy.stats import norm
    t = float(delta / se)
    return {"jk_delta_sharpe": float(delta), "jk_se": float(se), "jk_t": t,
            "jk_p_normal": float(2.0 * norm.sf(abs(t)))}


def _channel_attribution(a: pd.Series, b: pd.Series) -> dict:
    """Exact return/volatility split of a Sharpe difference, with the protocol's
    descriptive tests: NW on the mean difference, HAC delta method on the log
    volatility ratio, and Pitman-Morgan as the classical comparator."""
    A, B = _aligned(a, b)
    if A is None:
        return {}
    return {
        "decomposition": inf.decompose_sharpe_difference(A, B, periods_per_year=PPY),
        "mean_difference": inf.mean_difference_test(A, B, periods_per_year=PPY),
        "log_volatility_ratio": inf.log_volatility_ratio_test(
            A, B, periods_per_year=PPY),
        "pitman_morgan": inf.pitman_morgan_test(A, B),
    }


def cell_name(obj: str, arm: str) -> str:
    return (f"repr_xgb_ranknet__x_{arm}" if obj == "xgb"
            else f"repr_mlp_{obj}__x_{arm}")


def load_all():
    summaries, series = {}, {}
    for obj in OBJECTIVES + ("xgb",):
        for arm in ARMS:
            name = cell_name(obj, arm)
            sp, ep = RUNS / name / "summary.json", RUNS / name / "evaluation_series.parquet"
            if sp.exists():
                summaries[(obj, arm)] = json.loads(sp.read_text(encoding="utf-8"))
            if ep.exists():
                series[(obj, arm)] = pd.read_parquet(ep)
    # Optional control cells: the scale placebo and the convergence-matched
    # robustness runs. Their absence is not an error -- the sections that
    # consume them are skipped.
    for obj in OBJECTIVES:
        ep = RUNS / cell_name(obj, PLACEBO_ARM) / "evaluation_series.parquet"
        if ep.exists():
            series[(obj, PLACEBO_ARM)] = pd.read_parquet(ep)
    cm_series = {}
    for obj in _cm_objectives():
        for arm in CM_ARMS:
            ep = RUNS / f"cm_mlp_{obj}__x_{arm}" / "evaluation_series.parquet"
            if ep.exists():
                cm_series[(obj, arm)] = pd.read_parquet(ep)
    return summaries, series, cm_series


# ---------------------------------------------------------------------------
def table_levels(summaries) -> pd.DataFrame:
    """Headline levels per cell, gross and net, at every width x scheme."""
    rows = []
    for (obj, arm), s in summaries.items():
        grid = s.get("evaluation", {}).get("grid", {})
        for scheme in SCHEMES:
            for w in WIDTHS:
                cell = grid.get(f"{scheme}|{w:.4f}")
                if not cell:
                    continue
                for regime in ("gross", "net"):
                    r = cell.get(regime, {})
                    rows.append({
                        "objective": obj, "arm": arm, "scheme": scheme, "width": w,
                        "regime": regime,
                        "sharpe": r.get("raw_Sharpe"),
                        "ret_ann": r.get("raw_E[Returns]"),
                        "vol_ann": r.get("raw_Volatility"),
                        "mdd": r.get("raw_MDD"),
                        "sortino": r.get("raw_Sortino"),
                        "calmar": r.get("raw_Calmar"),
                        "turnover": r.get("turnover"),
                        "n_long": r.get("n_long"), "n_short": r.get("n_short"),
                        "avg_cost": r.get("avg_cost"),
                        "sharpe_nw_se": r.get("raw_Sharpe_NW_SE"),
                        # scaled_* rescales to a 15% vol target using FULL-SAMPLE
                        # realised vol, so its level statistics are not attainable
                        # ex ante. Sharpe is scale-invariant and unaffected.
                        "ret_ann_scaled_expost": r.get("scaled_E[Returns]"),
                        "mdd_scaled_expost": r.get("scaled_MDD"),
                    })
    return pd.DataFrame(rows)


def table_cost_bridge(summaries) -> pd.DataFrame:
    """Gross-to-net decomposition. Components are per-rebalance mean costs.

    The bridge runs through three regimes rather than two. `entry` is the
    intermediate book -- next-open entry, every cost switched off -- so the
    entry-convention step is MEASURED as gross minus entry rather than inferred
    as whatever the four cost components fail to explain. `entry_recon_ann` is
    the reconciliation error of the whole decomposition and should be ~0; a
    non-zero value means a cost is escaping the component isolation, which the
    old residual column would have silently absorbed.
    """
    rows = []
    for (obj, arm), s in summaries.items():
        grid = s.get("evaluation", {}).get("grid", {})
        for scheme in SCHEMES:
            for w in WIDTHS:
                cell = grid.get(f"{scheme}|{w:.4f}")
                if not cell:
                    continue
                comps = cell.get("cost_components", {})
                g, n = cell.get("gross", {}), cell.get("net", {})
                e = cell.get("entry", {})
                total = n.get("avg_cost", np.nan)
                comp_sum = sum(v for v in comps.values() if v is not None)
                gross_ret, net_ret = g.get("raw_E[Returns]"), n.get("raw_E[Returns]")
                entry_ret = e.get("raw_E[Returns]")
                cost_ann = total * PPY if total is not None else np.nan
                have = gross_ret is not None and net_ret is not None
                have_e = have and entry_ret is not None
                rows.append({
                    "objective": obj, "arm": arm, "scheme": scheme, "width": w,
                    "gross_ret_ann": gross_ret, "entry_ret_ann": entry_ret,
                    "net_ret_ann": net_ret,
                    "gross_sharpe": g.get("raw_Sharpe"),
                    "entry_sharpe": e.get("raw_Sharpe"),
                    "net_sharpe": n.get("raw_Sharpe"),
                    **{f"cost_{k}_ann": (v * PPY) for k, v in comps.items()},
                    "cost_total_ann": cost_ann,
                    "cost_component_sum_ann": comp_sum * PPY,
                    "gross_minus_net_ann": (gross_ret - net_ret) if have else np.nan,
                    # MEASURED: the executable entry costs this much before any
                    # friction is charged.
                    "entry_effect_ann": (gross_ret - entry_ret) if have_e else np.nan,
                    # Reconciliation check, not a component: gross - net should
                    # equal the entry step plus the charged stack.
                    "entry_recon_ann": (
                        (gross_ret - net_ret) - (gross_ret - entry_ret) - cost_ann
                        if (have_e and np.isfinite(cost_ann)) else np.nan),
                    "turnover": n.get("turnover"),
                })
    return pd.DataFrame(rows)


def table_legs(summaries) -> pd.DataFrame:
    rows = []
    for (obj, arm), s in summaries.items():
        legs = s.get("evaluation", {}).get("legs", {})
        for regime in ("gross", "net"):
            blk = legs.get(regime, {})
            if not blk:
                continue
            row = {"objective": obj, "arm": arm, "regime": regime,
                   "leg_correlation": blk.get("leg_correlation")}
            for which in ("combined", "long_standalone", "short_standalone"):
                d = blk.get(which, {})
                pre = which.replace("_standalone", "")
                row[f"{pre}_sharpe"] = d.get("raw_Sharpe", d.get("Sharpe"))
                row[f"{pre}_ret_ann"] = d.get("raw_E[Returns]", d.get("E[Returns]"))
                row[f"{pre}_vol_ann"] = d.get("raw_Volatility", d.get("Volatility"))
                row[f"{pre}_mdd"] = d.get("raw_MDD", d.get("MDD"))
            add = blk.get("additive_annualised", {})
            for k, v in (add.items() if isinstance(add, dict) else []):
                row[f"additive_{k}"] = v
            rows.append(row)
    return pd.DataFrame(rows)


def table_subperiods(summaries) -> pd.DataFrame:
    rows = []
    for (obj, arm), s in summaries.items():
        for name, d in (s.get("subperiods") or {}).items():
            rows.append({"objective": obj, "arm": arm, "subperiod": name,
                         **{k: v for k, v in d.items() if isinstance(v, (int, float))}})
    return pd.DataFrame(rows)


def table_ranking(summaries) -> pd.DataFrame:
    rows = []
    for (obj, arm), s in summaries.items():
        r = s.get("evaluation", {}).get("ranking", {})
        rows.append({"objective": obj, "arm": arm, **r})
    return pd.DataFrame(rows)


def table_factor(summaries) -> pd.DataFrame:
    rows = []
    for (obj, arm), s in summaries.items():
        fac = s.get("evaluation", {}).get("factor", {})
        for regime in ("gross", "net"):
            d = fac.get(regime)
            if d:
                rows.append({"objective": obj, "arm": arm, "regime": regime, **d})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def representation_inference(series) -> dict:
    """Primary + secondary families for the representation contrasts."""
    out = {}
    for regime, col in (("gross", "pnl_gross"), ("net", "pnl_net")):
        shape_pairs = {}
        for obj in OBJECTIVES:
            try:
                pct = series[(obj, "pct")][col]
                intr = series[(obj, "int")][col]
            except KeyError:
                continue
            shape_pairs[obj] = (pct, intr)     # int - pct
        if not shape_pairs:
            continue
        shape = inf.joint_family_test(shape_pairs, n_boot=N_BOOT, seed=11,
                                      periods_per_year=PPY)
        # Each per-objective contrast also carries the Jobson-Korkie/Memmel
        # closed form and the return/volatility channel attribution the
        # protocol promises.
        for obj, (a, b) in shape_pairs.items():
            c = shape["contrasts"].get(obj)
            if c:
                c.update(_jk_fields(a, b))
                c["channels"] = _channel_attribution(a, b)
        # PRIMARY: the single pooled shape contrast (m=1, no correction needed).
        # SECONDARY: five per-objective contrasts, Romano-Wolf stepdown.
        out[regime] = {
            "primary": {
                "pooled_shape": dict(shape["pooled"]),
                "family_size": 1, "correction": "none (single pre-specified contrast)",
            },
            "secondary": {
                "shape": shape["contrasts"],
                "family_size": len(shape["contrasts"]),
                "correction": "Romano-Wolf stepdown",
                "gatekept_on": "primary",
            },
            "n_obs": shape.get("n_obs"), "block_length": shape.get("block_length"),
        }
    return out


def controls_inference(series, cm_series) -> dict:
    """Mechanism controls: the scale placebo and the convergence-matched runs.

    Placebo (when its five cells exist): the shape effect decomposes exactly --
      scale         pct -> pct_scaled   zero shape change by construction
      shape_matched pct_scaled -> int   shape change at matched scale
    If `scale` carries the headline contrast and `shape_matched` is null, the
    effect is the 3.46x input magnitude interacting with the training budget,
    not the tail spacing. Reported unadjusted: these are controls that can
    only threaten the primary claim, not members of its family.

    Convergence-matched (when its four cells exist): the per-objective shape
    contrast re-estimated with each cell trained to its own validation optimum
    under the one-SE rule. If the contrast survives at both operating points,
    the fixed budget favoured neither arm; if it flips, the effect is an
    optimisation artifact.
    """
    out: dict = {}

    placebo_ready = all((obj, PLACEBO_ARM) in series for obj in OBJECTIVES)
    if placebo_ready:
        placebo: dict = {}
        for regime, col in (("gross", "pnl_gross"), ("net", "pnl_net")):
            entry = {}
            for cname, arm_a, arm_b in (("scale", "pct", PLACEBO_ARM),
                                        ("shape_matched", PLACEBO_ARM, "int")):
                pairs = {}
                for obj in OBJECTIVES:
                    try:
                        pairs[obj] = (series[(obj, arm_a)][col],
                                      series[(obj, arm_b)][col])
                    except KeyError:
                        continue
                if pairs:
                    jt = inf.joint_family_test(
                        pairs, n_boot=N_BOOT, seed=33, periods_per_year=PPY)
                    for obj, (a, b) in pairs.items():
                        c = jt["contrasts"].get(obj)
                        if c:
                            c.update(_jk_fields(a, b))
                    entry[cname] = jt
            placebo[regime] = entry
        out["placebo"] = placebo
    else:
        out["placebo"] = {"skipped": "pct_scaled cells not run"}

    if cm_series:
        # Each step of eq. (5.1) re-estimated with every cell trained to its own
        # validation optimum. Reported per step, because the fixed-budget result
        # is a statement about the two steps separately and a total that agrees
        # would hide either one moving.
        STEPS = (("repr", "pct", "int"), ("scale", "pct", PLACEBO_ARM),
                 ("shape", PLACEBO_ARM, "int"))
        cm: dict = {}
        for obj in _cm_objectives():
            per_obj: dict = {}
            for step, lo, hi in STEPS:
                if (obj, lo) not in cm_series or (obj, hi) not in cm_series:
                    continue
                for regime, col in (("gross", "pnl_gross"), ("net", "pnl_net")):
                    r = inf.paired_sharpe_test(
                        cm_series[(obj, lo)][col], cm_series[(obj, hi)][col],
                        n_boot=N_BOOT, seed=44, periods_per_year=PPY)
                    if not r:
                        continue
                    r.update(_jk_fields(cm_series[(obj, lo)][col],
                                        cm_series[(obj, hi)][col]))
                    # Side-by-side with the fixed-budget estimate so the
                    # operating-point comparison is one lookup, not a join.
                    fixed = None
                    if (obj, lo) in series and (obj, hi) in series:
                        fx = inf.paired_sharpe_test(
                            series[(obj, lo)][col], series[(obj, hi)][col],
                            n_boot=500, seed=45, periods_per_year=PPY)
                        fixed = fx.get("delta_sharpe") if fx else None
                    r["delta_sharpe_fixed_budget"] = fixed
                    r["retained_share"] = (
                        r["delta_sharpe"] / fixed if fixed else None)
                    per_obj.setdefault(regime, {})[step] = r
            cm[obj] = per_obj

        # Pooled by the mean of per-objective statistics, the operator used
        # everywhere else. Never the mean of a family book.
        #
        # These six rows carry the same inference as the thirty per-objective
        # rows beside them -- standard error, interval and p-value -- which is
        # what the caption above them advertises.
        # They were the only pooled contrasts in the study without inference,
        # and the manuscript quotes it for them anyway: ch5 gives the pooled
        # standard error as 0.136 and the two steps as 0.104 and 0.076, and both
        # ch5 and ch9 quote p-values. `joint_family_test` returns exactly that,
        # off one circular-block bootstrap shared across the objectives, and its
        # pooled point estimate is the same mean-of-per-objective operator used
        # above -- verified to machine precision, and asserted below rather than
        # assumed, because a silent disagreement would mean the interval belongs
        # to a different estimand than the estimate it brackets.
        pooled: dict = {}
        for regime, col in (("gross", "pnl_gross"), ("net", "pnl_net")):
            for step, lo, hi in STEPS:
                vals = [cm[o][regime][step] for o in cm
                        if regime in cm[o] and step in cm[o][regime]]
                if not vals:
                    continue
                fx = [v["delta_sharpe_fixed_budget"] for v in vals
                      if v.get("delta_sharpe_fixed_budget") is not None]
                d_cm = sum(v["delta_sharpe"] for v in vals) / len(vals)
                d_fx = sum(fx) / len(fx) if fx else None
                block = {
                    "delta_sharpe": d_cm,
                    "delta_sharpe_fixed_budget": d_fx,
                    "retained_share": (d_cm / d_fx) if d_fx else None,
                    "n_objectives": len(vals),
                }
                pairs = {o: (cm_series[(o, lo)][col], cm_series[(o, hi)][col])
                         for o in _cm_objectives()
                         if (o, lo) in cm_series and (o, hi) in cm_series}
                if pairs:
                    jt = inf.joint_family_test(pairs, n_boot=N_BOOT, seed=46,
                                               periods_per_year=PPY)
                    p = jt.get("pooled") or {}
                    if p:
                        if abs(p["delta_sharpe"] - d_cm) > 1e-9:
                            log.warning(
                                "cm pooled %s/%s: bootstrap pools to %+.6f but the "
                                "per-objective mean is %+.6f; the objectives do not "
                                "share a date index, so the interval would bracket a "
                                "different estimand -- inference withheld",
                                regime, step, p["delta_sharpe"], d_cm)
                        else:
                            for k in ("se", "t", "p_studentised",
                                      "ci_low", "ci_high", "nw_lag"):
                                if k in p:
                                    block[k] = p[k]
                pooled.setdefault(regime, {})[step] = block
        # The contrast of contrasts. Panel B answers "does the total survive?"
        # per step; the question the chapter actually asks is whether the SPLIT
        # between the two steps is a property of the training budget. That is
        #
        #     (shape_cm - scale_cm) - (shape_fx - scale_fx)
        #
        # and since shape - scale = SR(int) - 2 SR(sm) + SR(pct), it is a
        # weighted combination of Sharpe ratios at weights (1, -2, 1) per
        # objective, differenced across the two schedules. It was previously
        # answered by comparing two retention ratios, which are quotients of
        # estimates and carry no standard error; and it cannot be assembled from
        # the two step standard errors either, because the steps share the
        # scale-matched arm and their errors are correlated. Estimated jointly,
        # on the dates both schedules cover.
        split_shift: dict = {}
        ARMS3 = (("int", 1.0), (PLACEBO_ARM, -2.0), ("pct", 1.0))
        for regime, col in (("gross", "pnl_gross"), ("net", "pnl_net")):
            objs = [o for o in _cm_objectives()
                    if all((o, a) in cm_series and (o, a) in series
                           for a, _ in ARMS3)]
            if not objs:
                continue
            frames = {(tag, o, a): src[(o, a)][col]
                      for o in objs
                      for tag, src in (("fx", series), ("cm", cm_series))
                      for a, _ in ARMS3}
            joined = pd.DataFrame(frames).dropna()
            if len(joined) < 24:
                log.warning("split_shift %s: only %d shared dates", regime, len(joined))
                continue
            arms_fx, arms_cm, wts = [], [], []
            for o in objs:
                for a, wt in ARMS3:
                    arms_fx.append(joined[("fx", o, a)].to_numpy(dtype=float))
                    arms_cm.append(joined[("cm", o, a)].to_numpy(dtype=float))
                    wts.append(wt / len(objs))
            r = inf.contrast_shift_test(arms_fx, arms_cm, wts, n_boot=N_BOOT,
                                        seed=48, periods_per_year=PPY)
            if r:
                r["n_objectives"] = len(objs)
                split_shift[regime] = r
        out["convergence_matched"] = {"objectives": cm, "pooled": pooled,
                                      "split_shift": split_shift}
    else:
        out["convergence_matched"] = {"skipped": "cm_mlp cells not run"}

    return out


def _ordering_family() -> dict[str, float]:
    """The ordering contrasts, read from `ordering_inference.json`.

    They are members of the exploratory family under the rule stated in the
    inference protocol, and are included in the Benjamini-Hochberg adjustment, so
    a claim about them surviving it refers to an adjustment actually computed
    over them.

    Only the TOTAL contrast of each statistic enters. The scale and shape steps
    partition a quantity that is already a member, which is the same attribution
    carve-out the protocol applies to the Sharpe decomposition: reporting where
    an effect came from does not add a hypothesis. Level statistics tested
    against a no-skill null and the per-cell factor alphas stay out for a
    different reason -- they are not comparisons between specifications, no
    selection operates among them, and their p-values are small enough that
    including them would occupy the lowest ranks of the step-up and RELAX the
    threshold for every contrast that is a member. Leaving them out is the
    conservative choice, not a convenient one.
    """
    path = OUT / "ordering_inference.json"
    if not path.exists():
        log.warning("ordering_inference.json absent; exploratory family will "
                    "omit the ordering contrasts")
        return {}
    j = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, float] = {}
    for stat, node in j.get("contrast", {}).items():
        p = node.get("repr", {}).get("p")
        if p is not None:
            out[f"ordering::{stat}|repr"] = float(p)
    p = j.get("ic_information_ratio", {}).get("contrast", {}).get("repr", {}).get("p")
    if p is not None:
        out["ordering::ICIR|repr"] = float(p)
    p = j.get("tail_asymmetry", {}).get("p")
    if p is not None:
        out["ordering::tail_asym"] = float(p)
    return out


def exploratory_inference(series) -> dict:
    """Width, weighting, gross-vs-net and ordering contrasts. BH, descriptive."""
    tests: dict[str, dict] = {}
    raw_p: dict[str, float] = {}

    for (obj, arm), df in series.items():
        if obj == "xgb":
            continue
        # width contrasts, inverse_vol, gross: every other width against the
        # headline. Selecting them positionally (WIDTHS[1:]) silently compared
        # the headline with itself as soon as a width wider than it was added.
        base = f"inverse_vol|{HEADLINE_WIDTH:.4f}|gross"
        if base not in df.columns:
            continue
        for w in (x for x in WIDTHS if x != HEADLINE_WIDTH):
            col = f"inverse_vol|{w:.4f}|gross"
            if col not in df.columns:
                continue
            k = f"width::{obj}|{arm}|{w:.4f}_vs_{HEADLINE_WIDTH:.2f}"
            r = inf.paired_sharpe_test(df[base], df[col], n_boot=1000, seed=3,
                                       periods_per_year=PPY)
            if r:
                r.update(_jk_fields(df[base], df[col]))
                tests[k] = r
                raw_p[k] = r["p_delta_studentised"]
        # weighting contrast at 10%
        eq = f"equal|{HEADLINE_WIDTH:.4f}|gross"
        if eq in df.columns:
            k = f"weighting::{obj}|{arm}|equal_vs_invvol"
            r = inf.paired_sharpe_test(df[base], df[eq], n_boot=1000, seed=4,
                                       periods_per_year=PPY)
            if r:
                r.update(_jk_fields(df[base], df[eq]))
                tests[k] = r
                raw_p[k] = r["p_delta_studentised"]
        # gross vs net at the headline cell
        if "pnl_gross" in df.columns and "pnl_net" in df.columns:
            k = f"netting::{obj}|{arm}|net_vs_gross"
            r = inf.paired_sharpe_test(df["pnl_gross"], df["pnl_net"], n_boot=1000,
                                       seed=5, periods_per_year=PPY)
            if r:
                r.update(_jk_fields(df["pnl_gross"], df["pnl_net"]))
                tests[k] = r
                raw_p[k] = r["p_delta_studentised"]

    # The ordering contrasts join the same family before the adjustment, so the
    # correction is computed over every member the protocol names.
    for k, p in _ordering_family().items():
        tests[k] = {"p_delta_studentised": float(p), "source": "ordering_inference.json"}
        raw_p[k] = float(p)

    bh = inf.benjamini_hochberg(raw_p, q=0.10)
    for k in tests:
        tests[k]["p_bh"] = bh.get(k, np.nan)
    return {"tests": tests, "family_size": len(tests),
            "correction": "Benjamini-Hochberg q=0.10", "tier": "exploratory"}


def main() -> int:
    summaries, series, cm_series = load_all()
    log.info("loaded %d summaries, %d series, %d convergence-matched series",
             len(summaries), len(series), len(cm_series))
    have_full = sum(1 for d in series.values() if d.shape[1] > 3)
    log.info("%d/%d runs carry the full per-cell series", have_full, len(series))

    tables = {
        "levels": table_levels(summaries),
        "cost_bridge": table_cost_bridge(summaries),
        "legs": table_legs(summaries),
        "subperiods": table_subperiods(summaries),
        "ranking": table_ranking(summaries),
        "factor": table_factor(summaries),
    }
    for name, df in tables.items():
        p = OUT / f"table_{name}.parquet"
        df.to_parquet(p, index=False)
        log.info("wrote %-14s %s", name, df.shape)

    log.info("representation inference (joint bootstrap, %d reps) ...", N_BOOT)
    rep = representation_inference(series)
    log.info("controls inference (placebo + convergence-matched) ...")
    controls = controls_inference(series, cm_series)
    log.info("exploratory inference ...")
    expl = exploratory_inference(series) if have_full else {"skipped": "series incomplete"}

    results = {
        "representation": rep,
        "controls": controls,
        "exploratory": expl,
        "protocol": {
            "primary_endpoint": "paired difference in annualised Sharpe ratio",
            "primary_test": "Ledoit-Wolf HAC delta-method SE with studentised "
                            "circular block bootstrap",
            "primary_family": "1 pooled contrast (shape)",
            "secondary_family": "5 per-objective contrasts, Romano-Wolf stepdown",
            "exploratory_family": "width / weighting / netting contrasts, BH q=0.10",
            "n_boot": N_BOOT, "periods_per_year": PPY,
        },
    }
    (OUT / "results_inference.json").write_text(
        json.dumps(results, indent=2, default=float), encoding="utf-8")
    log.info("wrote results_inference.json")

    for regime in ("gross", "net"):
        r = rep.get(regime)
        if not r:
            continue
        print(f"\n=== {regime.upper()} — PRIMARY (m=1) ===")
        d = r["primary"]["pooled_shape"]
        print(f"  pooled_shape   D={d['delta_sharpe']:+.3f}  se={d['se']:.3f}  "
              f"t={d['t']:+.2f}  p={d['p_studentised']:.4f}  "
              f"CI[{d['ci_low']:+.3f},{d['ci_high']:+.3f}]")
        print(f"--- SECONDARY (Romano-Wolf, m=5) ---")
        for obj, d in r["secondary"]["shape"].items():
            print(f"  shape  {obj:14s} D={d['delta_sharpe']:+.3f}  "
                  f"t={d['t']:+.2f}  p_RW={d['p_romano_wolf']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

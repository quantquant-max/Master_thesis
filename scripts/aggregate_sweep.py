"""Cross-specification diagnostics for the representation sweep.

Single-run quantities live in each run's ``summary.json`` (written by the
one-pass evaluation surface in ``run_backtest.py``). This script computes the
quantities that need PAIRS of runs and cannot live inside any single one:

  * per-objective paired Sharpe contrasts (pct -> int, plus the placebo
    decomposition when its cells exist), gross and net, estimated with the
    SAME machinery as the confirmatory layer -- the Ledoit-Wolf HAC
    delta-method SE with a studentised CIRCULAR block bootstrap from
    ``src.inference.paired_sharpe_test``;
  * paired per-date rank-IC differences with a HAC t-test;
  * cross-arm score alignment: per-date Spearman correlation between the two
    arms' score vectors and the overlap of their traded tails.

These are DESCRIPTIVE diagnostics. The confirmatory inference -- the pooled
primary endpoint and the Romano-Wolf-adjusted per-objective family -- lives in
``scripts/build_result_tables.py`` -> ``results_inference.json`` and nowhere
else, so the study carries exactly one multiplicity-adjusted answer per
hypothesis.

Usage (after the sweep cells have been run):
    python scripts/aggregate_sweep.py
    python scripts/aggregate_sweep.py --prefix repr_mlp --out outputs/reports/sweep_aggregate.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import inference as inf  # noqa: E402
from src import metrics as mt  # noqa: E402
from src.config import STATS, PERIODS_PER_YEAR  # noqa: E402

RUNS = ROOT / "outputs" / "reports" / "runs"

OBJECTIVES = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine")
ARMS = ("pct", "int")
# The scale-placebo arm is optional (generator --placebo). When its runs
# exist, two further contrasts identify where the shape effect lives:
#   scale         pct -> pct_scaled   zero shape change, scale change only
#   shape_matched pct_scaled -> int   shape change at MATCHED scale
PLACEBO_ARM = "pct_scaled"
CONTRASTS = (("shape", "pct", "int"),)
PLACEBO_CONTRASTS = (("scale", "pct", PLACEBO_ARM),
                     ("shape_matched", PLACEBO_ARM, "int"))
TAIL_FRACTION = 0.10


def find_run_dir(prefix: str, obj: str, arm: str) -> Path | None:
    """Latest run directory for a cell: `{prefix}_{obj}__x_{arm}` with the
    highest numeric suffix winning, so re-runs supersede earlier attempts."""
    stem = f"{prefix}_{obj}__x_{arm}"
    candidates = []
    for d in RUNS.glob(f"{stem}*"):
        if not d.is_dir():
            continue
        m = re.fullmatch(re.escape(stem) + r"(?:_(\d+))?", d.name)
        if m:
            candidates.append((int(m.group(1) or 1), d))
    if not candidates:
        return None
    return max(candidates)[1]


def load_series(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "evaluation_series.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing -- the run predates the one-pass evaluation "
            "surface; re-run the cell (its scores are checkpointed)"
        )
    return pd.read_parquet(path)


def check_same_specification(dirs: dict) -> list[str]:
    """All cells must come from one panel and one cache signature family."""
    notes = []
    stamps = {}
    for key, d in dirs.items():
        meta = d / "metadata.json"
        if not meta.exists():
            notes.append(f"{key}: no metadata.json")
            continue
        m = json.loads(meta.read_text(encoding="utf-8"))
        stamps[key] = (
            (m.get("resolved_config", {}).get("paths", {}) or {}).get("data_source"),
            (m.get("resolved_config", {}).get("paths", {}) or {}).get("data_file"),
        )
    if len(set(stamps.values())) > 1:
        notes.append(f"cells disagree on data source/file: {sorted(set(stamps.values()))}")
    for key, (src, _) in stamps.items():
        if src != "crsp_parquet":
            notes.append(f"{key}: data_source={src!r}, expected 'crsp_parquet'")
    return notes


def paired_rank_ic(a: pd.Series, b: pd.Series) -> dict:
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    n = len(joined)
    if n < 24:
        return {}
    d = (joined["b"] - joined["a"]).to_numpy()
    se = np.sqrt(mt._newey_west_var(d, lag=int(STATS.newey_west_lag)) / n)
    t = float(d.mean() / se) if se > 0 else float("nan")
    from scipy.stats import t as t_dist
    return {
        "n_obs": int(n),
        "ic_a": float(joined["a"].mean()),
        "ic_b": float(joined["b"].mean()),
        "delta_ic": float(d.mean()),
        "t_hac": t,
        "p_hac": float(2.0 * t_dist.sf(abs(t), df=n - 1)) if np.isfinite(t) else float("nan"),
    }


def score_alignment(dir_a: Path, dir_b: Path, k_frac: float = TAIL_FRACTION) -> dict:
    """Per-date Spearman between the arms' scores + traded-tail overlap."""
    sa = pd.read_parquet(dir_a / "scores.parquet")["score"]
    sb = pd.read_parquet(dir_b / "scores.parquet")["score"]
    corrs, top_ov, bot_ov = [], [], []
    dates = sa.index.get_level_values("rebalance_date").unique().intersection(
        sb.index.get_level_values("rebalance_date").unique()
    )
    for tau in dates:
        a_tau, b_tau = sa.loc[tau], sb.loc[tau]
        common = a_tau.index.intersection(b_tau.index)
        if len(common) < 20:
            continue
        a_tau, b_tau = a_tau.loc[common], b_tau.loc[common]
        corrs.append(float(a_tau.rank().corr(b_tau.rank())))
        k = max(1, int(round(k_frac * len(common))))
        top_ov.append(len(a_tau.nlargest(k).index.intersection(b_tau.nlargest(k).index)) / k)
        bot_ov.append(len(a_tau.nsmallest(k).index.intersection(b_tau.nsmallest(k).index)) / k)
    if not corrs:
        return {}
    return {
        "n_dates": int(len(corrs)),
        "score_spearman_mean": float(np.mean(corrs)),
        "score_spearman_median": float(np.median(corrs)),
        "top_tail_overlap_mean": float(np.mean(top_ov)),
        "bottom_tail_overlap_mean": float(np.mean(bot_ov)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prefix", default="repr_mlp",
                        help="run-name prefix of the MLP sweep cells")
    parser.add_argument("--out", default=str(ROOT / "outputs" / "reports" / "sweep_aggregate.json"))
    # Matches build_result_tables.N_BOOT so the two layers' bootstrap
    # resolution is identical; the studentised interval converges fast enough
    # that more replications buy nothing at this sample size.
    parser.add_argument("--n-boot", type=int, default=4_000)
    parser.add_argument("--allow-missing", action="store_true",
                        help="aggregate over whatever cells exist instead of failing")
    args = parser.parse_args()

    dirs: dict[str, Path] = {}
    missing: list[str] = []
    for obj in OBJECTIVES:
        for arm in ARMS:
            d = find_run_dir(args.prefix, obj, arm)
            if d is None:
                missing.append(f"{obj}/{arm}")
            else:
                dirs[f"{obj}/{arm}"] = d
        # Placebo cells are optional and all-or-nothing per objective: absent
        # cells simply skip their contrasts below.
        d = find_run_dir(args.prefix, obj, PLACEBO_ARM)
        if d is not None:
            dirs[f"{obj}/{PLACEBO_ARM}"] = d
    if missing:
        msg = f"missing sweep cells: {', '.join(missing)}"
        if not args.allow_missing:
            print(f"FAIL: {msg} (use --allow-missing to aggregate a partial sweep)")
            return 1
        print(f"WARNING: {msg} -- aggregating a PARTIAL sweep; the diagnostic "
              "contrasts cover only the cells that exist")

    provenance_notes = check_same_specification(dirs)
    for note in provenance_notes:
        print(f"PROVENANCE WARNING: {note}")

    series: dict[str, pd.DataFrame] = {}
    stale: list[str] = []
    for key, d in list(dirs.items()):
        try:
            series[key] = load_series(d)
        except FileNotFoundError as exc:
            stale.append(f"{key}: {exc}")
            dirs.pop(key)
    if stale:
        print("cells without an evaluation surface (re-run them; legacy "
              "pre-surface runs are also pre-CRSP and must not be aggregated):")
        for line in stale:
            print(f"  - {line}")
        if not args.allow_missing:
            print("FAIL: aggregation refused on an incomplete sweep "
                  "(use --allow-missing for a partial aggregate)")
            return 1

    out: dict = {
        "prefix": args.prefix,
        "run_dirs": {k: str(v) for k, v in dirs.items()},
        "provenance_warnings": provenance_notes,
        "periods_per_year": int(PERIODS_PER_YEAR),
        # Descriptive per-pair diagnostics only. The multiplicity-adjusted
        # confirmatory answers (pooled primary + Romano-Wolf secondary) are
        # produced by scripts/build_result_tables.py in results_inference.json,
        # from the same estimator, so the two files cannot disagree on method.
        "inference_note": "diagnostic, unadjusted; confirmatory inference lives "
                          "in results_inference.json",
        "contrasts": {},
        "score_alignment": {},
    }

    has_placebo = any(k.endswith(f"/{PLACEBO_ARM}") for k in series)
    all_contrasts = CONTRASTS + (PLACEBO_CONTRASTS if has_placebo else ())

    for obj in OBJECTIVES:
        out["contrasts"][obj] = {}
        for cname, arm_a, arm_b in all_contrasts:
            key_a, key_b = f"{obj}/{arm_a}", f"{obj}/{arm_b}"
            if key_a not in series or key_b not in series:
                continue
            entry: dict = {}
            for regime, col in (("gross", "pnl_gross"), ("net", "pnl_net")):
                # Same estimator as the confirmatory layer: Ledoit-Wolf HAC
                # delta-method SE, studentised circular block bootstrap. Any
                # other choice would give the same hypothesis a second,
                # methodologically different p-value.
                entry[regime] = inf.paired_sharpe_test(
                    series[key_a][col], series[key_b][col],
                    n_boot=args.n_boot, seed=0,
                    periods_per_year=float(PERIODS_PER_YEAR),
                )
            entry["rank_ic"] = paired_rank_ic(
                series[key_a]["rank_ic"], series[key_b]["rank_ic"]
            )
            out["contrasts"][obj][cname] = entry
            out["score_alignment"][f"{obj}:{cname}"] = score_alignment(
                dirs[key_a], dirs[key_b]
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"wrote {out_path}")
    n_pairs = sum(len(v) for v in out["contrasts"].values())
    print(f"  {n_pairs} contrasts x (gross + net + rank IC), unadjusted "
          "diagnostics; confirmatory inference in results_inference.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

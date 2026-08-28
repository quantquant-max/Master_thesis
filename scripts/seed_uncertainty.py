"""Seed-level uncertainty of the representation contrast.

The reported cells average five seeds before a single backtest is run, so every
standard error in the study describes return-series noise only: the treatment
effect itself is estimated from ONE realisation of the 5-seed ensemble and
carries no estimation-noise term. That is the gap this script closes, using the
per-seed score vectors that every run already stores -- no retraining.

Three quantities are produced.

1. Per-seed contrasts. Each seed is run as a standalone strategy, giving the
   distribution of the representation effect across single-seed models. The
   spread of that distribution is the NOISE FLOOR: a treatment effect smaller
   than the spread across initialisations is not separable from initialisation.

2. The seed-count curve. The contrast is recomputed for every subset of m seeds,
   m = 1..5 (31 ensembles per cell). If the effect is a property of the encoding
   it should be present at m=1; if it grows with m it is a property of the
   ENSEMBLE, i.e. the encoding produces more diverse members whose errors cancel.
   These two readings imply different theses, and the curve separates them.

3. The seed-by-arm variance component. An additive seed effect cancels in a
   paired contrast because seeds are shared across arms, so the quantity that
   actually inflates the standard error is the seed x arm interaction. This
   script MEASURES that dispersion and writes it out; it does NOT combine it
   with the time-series standard error, and nothing downstream does either.
   `implied_ensemble_se_if_independent` is the per-cell figure (single-seed
   dispersion / sqrt(5)), an upper bound on the interaction rather than an
   estimate of it, since sharing seeds across arms cancels the common part.
   Any quadrature combination is therefore a reporting decision still to be
   taken, and the manuscript says so rather than claiming it was made.

Aggregation matches production: `ensemble_method: rank` means seeds are combined
by averaging WITHIN-DATE RANKS, not scores, so subsets are combined the same way
here. Combining them any other way would not reproduce the reported cell at m=5.
"""
from __future__ import annotations

import argparse
import itertools
import json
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
from src import inference as inf            # noqa: E402
from src import metrics as mt               # noqa: E402
from src.config import BACKTEST, CACHE_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("seeds")

RUNS = ROOT / "outputs" / "reports" / "runs"
OBJECTIVES = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine")
ARMS = ("pct", "int")
PPY = 12.0


def _rank_average(per_seed: pd.DataFrame, seeds) -> pd.Series:
    """Combine seeds exactly as `model_common.aggregate_seed_predictions` does
    under `ensemble_method: rank`: within-date average rank across seeds."""
    cols = [f"score_seed_{s}" for s in seeds]
    ranks = [per_seed[c].groupby(level="rebalance_date").rank(method="average")
             for c in cols]
    return sum(ranks) / float(len(ranks))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=float, default=0.10)
    ap.add_argument("--scheme", default="inverse_vol")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    t0 = time.time()
    panel, rdates, sel = data_loader.load_all(use_cache=True)
    fwd = pd.read_parquet(CACHE_DIR / "fwd.parquet")

    cells = {(o, a): f"repr_mlp_{o}__x_{a}" for o in OBJECTIVES for a in ARMS}
    per_seed = {}
    for key, name in cells.items():
        p = RUNS / name / "per_seed_scores.parquet"
        if p.exists():
            per_seed[key] = pd.read_parquet(p)
    if not per_seed:
        # The per-seed score vectors are not part of the shipped artifact
        # tier (only retraining regenerates them; see README
        # "Reproducibility boundaries"). When every run lacks them but the
        # three artifacts this script produces are present, keep the shipped
        # artifacts -- they are covered by the provenance freeze -- rather
        # than failing the reproduction chain.
        shipped = (RUNS.parent / "seed_subset_sharpes.parquet",
                   RUNS.parent / "seed_subset_contrasts.parquet",
                   RUNS.parent / "seed_uncertainty.json")
        if all(p.exists() for p in shipped):
            log.warning(
                "no per_seed_scores.parquet under any run: keeping the "
                "shipped seed-uncertainty artifacts (retrain to regenerate "
                "the per-seed tier and recompute them)")
            return 0
        log.error("no per_seed_scores.parquet found")
        return 1
    log.info("loaded per-seed scores for %d cells", len(per_seed))

    any_df = next(iter(per_seed.values()))
    n_seeds = sum(1 for c in any_df.columns if c.startswith("score_seed_"))
    eval_dates = pd.DatetimeIndex(
        sorted(any_df.index.get_level_values("rebalance_date").unique()))
    permnos = pd.Index(sorted(any_df.index.get_level_values("permno").unique()))
    cfg = replace(BACKTEST, long_pct=args.width, short_pct=args.width,
                  weight_scheme=args.scheme, apply_tx_costs=False)
    cache = bt_mod.build_backtest_cache(panel, eval_dates, cfg=cfg, permnos=permnos)
    log.info("inputs ready in %.0fs; %d seeds", time.time() - t0, n_seeds)

    def sharpe_of(subset_scores: pd.Series) -> tuple[float, pd.Series]:
        res = bt_mod.run_portfolio(panel, subset_scores, fwd, cfg=cfg, risk_cache=cache)
        return float(mt.perf_summary(res.pnl)["Sharpe"]), res.pnl

    # ---- 1 & 2: subset curve --------------------------------------------
    records = []
    pnl_cache: dict[tuple, pd.Series] = {}
    for (obj, arm), df in per_seed.items():
        for m in range(1, n_seeds + 1):
            for subset in itertools.combinations(range(n_seeds), m):
                sc = _rank_average(df, subset)
                sr, pnl = sharpe_of(sc)
                pnl_cache[(obj, arm, subset)] = pnl
                records.append({"objective": obj, "arm": arm, "m": m,
                                "seeds": ",".join(map(str, subset)), "sharpe": sr})
        log.info("  %-14s %-8s done (%.0fs elapsed)", obj, arm, time.time() - t0)
    curve = pd.DataFrame(records)
    curve.to_parquet(RUNS.parent / "seed_subset_sharpes.parquet")

    # Contrasts per (objective, m, matched seed subset).
    rows = []
    for obj in OBJECTIVES:
        for m in range(1, n_seeds + 1):
            for subset in itertools.combinations(range(n_seeds), m):
                def g(arm):
                    r = curve[(curve.objective == obj) & (curve.arm == arm) &
                              (curve.seeds == ",".join(map(str, subset)))]
                    return float(r["sharpe"].iloc[0]) if len(r) else np.nan
                rows.append({"objective": obj, "m": m,
                             "seeds": ",".join(map(str, subset)),
                             "d_shape": g("int") - g("pct")})
    contrasts = pd.DataFrame(rows)
    contrasts.to_parquet(RUNS.parent / "seed_subset_contrasts.parquet")

    # ---- 3: seed x arm variance component --------------------------------
    single = contrasts[contrasts.m == 1]
    full = contrasts[contrasts.m == n_seeds]
    sd_single = float(single.groupby("objective")["d_shape"].std(ddof=1).mean())
    se_ens = sd_single / np.sqrt(n_seeds)     # if seed effects were independent

    summary = {
        "n_seeds": int(n_seeds), "width": args.width, "scheme": args.scheme,
        "seed_count_curve": {
            str(m): {
                "d_shape_mean": float(contrasts[contrasts.m == m]["d_shape"].mean()),
                "d_shape_sd_across_subsets": float(contrasts[contrasts.m == m]["d_shape"].std(ddof=1)),
                "n_subsets": int((contrasts.m == m).sum()),
            } for m in range(1, n_seeds + 1)
        },
        "noise_floor": {
            "single_seed_d_shape_sd_within_objective": sd_single,
            "implied_ensemble_se_if_independent": float(se_ens),
            "d_shape_at_m1_mean": float(single["d_shape"].mean()),
            "d_shape_at_m5_mean": float(full["d_shape"].mean()),
            "grows_with_ensemble_size": bool(
                full["d_shape"].mean() > single["d_shape"].mean()),
        },
        "per_objective": {
            obj: {
                "d_shape_m1_values": single[single.objective == obj]["d_shape"].round(4).tolist(),
                "d_shape_m1_sd": float(single[single.objective == obj]["d_shape"].std(ddof=1)),
                "d_shape_m5": float(full[full.objective == obj]["d_shape"].iloc[0]),
            } for obj in OBJECTIVES
        },
    }
    out = RUNS.parent / "seed_uncertainty.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("wrote %s in %.1f min", out, (time.time() - t0) / 60)

    print("\nseed-count curve (mean D_shape across objectives):")
    for m, v in summary["seed_count_curve"].items():
        print(f"  m={m}  D_shape={v['d_shape_mean']:+.3f}  "
              f"sd across subsets={v['d_shape_sd_across_subsets']:.3f}  "
              f"({v['n_subsets']} subsets)")
    print(f"\nnoise floor: single-seed D_shape SD within objective = {sd_single:.3f}")
    print(f"5-seed mean D_shape = {summary['noise_floor']['d_shape_at_m5_mean']:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

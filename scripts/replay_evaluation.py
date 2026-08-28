"""Recompute the full evaluation surface for every completed run.

The scores are frozen: `scores.parquet` is the model output, and everything
downstream of it -- portfolio construction, the width x scheme grid, the cost
stack, the legs, the factor regressions -- is a deterministic replay of that
vector. So the reporting surface can be rebuilt without retraining anything,
which is what makes it cheap to fix an evaluation-layer deficiency after a
10-hour sweep.

What this adds over what the sweep already stored: per-date return series for
EVERY grid cell and both legs, in both regimes, rather than for the headline
cell alone. Those series are what the paired inference in `src/inference.py`
consumes, so without them the width and weighting contrasts have point
estimates but no standard errors.

The panel, forward returns and risk cache are built once and shared across all
runs; only the score vector changes between them.

Usage:  python scripts/replay_evaluation.py [--runs NAME ...] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import backtest as bt_mod          # noqa: E402
from src import data_loader                 # noqa: E402
from src import evaluation as eval_mod      # noqa: E402
from src import labels as labels_mod        # noqa: E402
from src.config import BACKTEST, CACHE_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("replay")

RUNS = ROOT / "outputs" / "reports" / "runs"


def _json_default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None,
                    help="run directory names; default is every run with scores.parquet")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    names = args.runs or sorted(
        p.name for p in RUNS.iterdir()
        if p.is_dir() and (p / "scores.parquet").exists()
    )
    if args.limit:
        names = names[: args.limit]
    if not names:
        log.error("no runs with scores.parquet under %s", RUNS)
        return 1
    log.info("replaying %d runs", len(names))

    t0 = time.time()
    panel, rdates, sel = data_loader.load_all(use_cache=True)
    log.info("panel: %d rows", len(panel))
    lbls = pd.read_parquet(CACHE_DIR / "labels.parquet")["label"]
    fwd_cached = pd.read_parquet(CACHE_DIR / "fwd.parquet")

    # Union of evaluation dates across runs so the shared inputs cover them all.
    all_dates = set()
    score_map: dict[str, pd.Series] = {}
    for name in names:
        s = pd.read_parquet(RUNS / name / "scores.parquet")
        col = "score" if "score" in s.columns else s.columns[0]
        score_map[name] = s[col]
        all_dates |= set(s.index.get_level_values("rebalance_date").unique())
    eval_dates = pd.DatetimeIndex(sorted(all_dates))
    log.info("evaluation dates: %d (%s .. %s)", len(eval_dates),
             eval_dates.min().date(), eval_dates.max().date())

    # Gross forward returns follow the run's own convention (apply_tx_costs is
    # False for every sweep cell, so the cached frame is already the gross one).
    # `rdates` (the full grid) defines every label's exit date; `eval_dates`
    # only restricts which rebalances are emitted. Passing the evaluation
    # subset as the grid would exit each label at the next EVALUATED date.
    fwd_gross = fwd_cached if not BACKTEST.apply_tx_costs else \
        labels_mod.forward_returns_for_backtest(
            panel, rdates, replace(BACKTEST, apply_tx_costs=False),
            emit_dates=eval_dates)
    net_cfg = replace(BACKTEST, **eval_mod.REALISTIC)
    log.info("building net forward returns ...")
    fwd_net = labels_mod.forward_returns_for_backtest(
        panel, rdates, net_cfg, emit_dates=eval_dates)

    permnos = pd.Index(
        sorted({p for s in score_map.values()
                for p in s.index.get_level_values("permno").unique()})
    )
    log.info("building risk cache under the net config (%d permnos) ...", len(permnos))
    eval_cache = bt_mod.build_backtest_cache(panel, eval_dates, cfg=net_cfg,
                                             permnos=permnos)
    log.info("shared inputs ready in %.0fs", time.time() - t0)

    ok, failed = 0, []
    for i, name in enumerate(names, 1):
        run_dir = RUNS / name
        t1 = time.time()
        try:
            evaluation = eval_mod.evaluate_specification(
                panel, score_map[name], fwd_gross, fwd_net, eval_cache, labels=lbls,
                grid=rdates,
            )
            series = evaluation.pop("series")
            df = pd.DataFrame({
                "pnl_gross": series.get("gross"),
                "pnl_net": series.get("net"),
                "rank_ic": series.get("rank_ic"),
                **{k: v for k, v in series.items()
                   if k not in ("gross", "net", "rank_ic")},
            })
            df.index.name = "rebalance_date"
            df.to_parquet(run_dir / "evaluation_series.parquet")

            # Benchmark cells (a fixed rule replayed through the same pipeline)
            # have no training run and therefore no summary to merge into, so
            # one is seeded here rather than treating the absence as an error.
            summary_path = run_dir / "summary.json"
            summary = (json.loads(summary_path.read_text(encoding="utf-8"))
                       if summary_path.exists()
                       else {"run_name": name,
                             "n_rebalances": int(len(df)),
                             "model_kind": "benchmark",
                             "note": "no training run; evaluation-only cell"})
            summary["evaluation"] = evaluation
            summary_path.write_text(
                json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")

            g = evaluation["grid"].get("inverse_vol|0.1000", {})
            log.info("[%d/%d] %-34s gross %.3f  net %.3f  (%d series cols, %.0fs)",
                     i, len(names), name,
                     g.get("gross", {}).get("raw_Sharpe", float("nan")),
                     g.get("net", {}).get("raw_Sharpe", float("nan")),
                     df.shape[1], time.time() - t1)
            ok += 1
        except Exception as exc:                      # pragma: no cover
            log.exception("[%d/%d] %s FAILED: %s", i, len(names), name, exc)
            failed.append(name)

    log.info("done: %d ok, %d failed, %.1f min total", ok, len(failed),
             (time.time() - t0) / 60)
    if failed:
        log.error("failed: %s", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

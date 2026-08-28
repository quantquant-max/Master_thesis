"""Build the 12-1 momentum benchmark scores as an evaluation-only run.

The benchmark that `tab:benchmark` / `tab:benchmark-regime` compare the fitted
models against is a fixed rule, not a model: at each rebalance the score is the
log total return between 252 and 21 trading days before the rebalance -- the strict
prior 2--12 month window of the classic 12-1 sort (months 2..12, skipping the
reversal month), matching eq. (mom) in the manuscript exactly.
It involves no training, no folds and no seeds, so its run directory contains
only `scores.parquet` and `metadata.json`; `replay_evaluation.py` then carries
it through the IDENTICAL universe, sector demeaning, selection rule, weighting
schemes and cost stack as every model cell, and seeds its `summary.json`.

The score dates are taken from a completed sweep cell so the benchmark is
evaluated on exactly the out-of-sample rebalances the models are -- run this
after the sweep, before the replay (run_thesis.py sequences it correctly).

Run:  python scripts/build_momentum_benchmark.py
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

from src import data_loader                                    # noqa: E402
from src.config import DATA_FILE, DATA_SOURCE                  # noqa: E402
from src.panel_ops import dense_pivot                          # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("bench-mom")

RUNS = ROOT / "outputs" / "reports" / "runs"
RUN_NAME = "bench_mom_12_1"
FORMATION_DAYS = 252
SKIP_DAYS = 21
# Any completed MLP cell defines the out-of-sample rebalance dates; they are
# identical across cells by construction (same folds, same calendar).
DATE_SOURCE_RUN = "repr_mlp_ranknet__x_int"


def main() -> int:
    date_source = RUNS / DATE_SOURCE_RUN / "scores.parquet"
    if not date_source.exists():
        log.error("no completed sweep cell at %s; run the sweep first", date_source)
        return 1
    eval_dates = pd.DatetimeIndex(sorted(
        pd.read_parquet(date_source).index.get_level_values("rebalance_date").unique()
    ))
    log.info("benchmark on %d rebalances (%s .. %s)", len(eval_dates),
             eval_dates.min().date(), eval_dates.max().date())

    panel, rdates, selectable = data_loader.load_all(use_cache=True)
    prices = dense_pivot(panel, "adj_price")
    trading_days = prices.index

    pieces: list[pd.Series] = []
    for tau in eval_dates:
        loc = trading_days.get_indexer([tau])[0]
        if loc < FORMATION_DAYS:
            continue
        p_skip = prices.iloc[loc - SKIP_DAYS]
        p_form = prices.iloc[loc - FORMATION_DAYS]
        mom = np.log(p_skip / p_form).replace([np.inf, -np.inf], np.nan).dropna()
        names = selectable.get(tau)
        if names is None:
            continue
        mom = mom.reindex(pd.Index(names)).dropna()
        if mom.empty:
            continue
        mom.index = pd.MultiIndex.from_product([[tau], mom.index],
                                               names=["rebalance_date", "permno"])
        pieces.append(mom.astype(np.float32))

    if not pieces:
        log.error("no benchmark scores produced; check the panel and dates")
        return 1
    scores = pd.concat(pieces).rename("score").to_frame()

    run_dir = RUNS / RUN_NAME
    run_dir.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(run_dir / "scores.parquet")
    (run_dir / "metadata.json").write_text(json.dumps({
        "run_name": RUN_NAME,
        "kind": "benchmark_momentum_12_1",
        "formation_days": FORMATION_DAYS,
        "skip_days": SKIP_DAYS,
        "date_source_run": DATE_SOURCE_RUN,
        "n_rebalances": int(scores.index.get_level_values(0).nunique()),
        "resolved_config": {"paths": {"data_source": str(DATA_SOURCE),
                                      "data_file": str(DATA_FILE)}},
        "note": "fixed rule; no training. Evaluation surface is produced by "
                "scripts/replay_evaluation.py through the identical pipeline.",
    }, indent=2), encoding="utf-8")
    log.info("wrote %s (%d rows, %d dates)", run_dir / "scores.parquet",
             len(scores), scores.index.get_level_values(0).nunique())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

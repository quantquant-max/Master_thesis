"""Traded notional priced by each of the three spread tiers.

The cost stack charges a name its own quoted half-spread on the rebalance date.
Where no quote exists it falls back to that name's last observed half-spread,
and where a name has never been quoted it falls back to the commission floor
alone. Chapter 7 states how much of the traded book each tier prices, and
nothing else in the pipeline measures it: the quantity lives in the backtest's
inner loop -- the per-rebalance weight change against the half-spread snapshot
-- and is summed into a scalar cost before any artefact is written.

The tally therefore has to be taken while the book is being formed. This script
replays one cell's frozen scores through the production portfolio rules under
the realistic cost config, reconstructs the traded notional the cost engine
charges, and classifies every traded name-date by the branch that prices it.
It trains nothing and re-estimates nothing.

The branch test mirrors `backtest._execution_costs` exactly, including its
carry: `hs_carry` accumulates each name's last seen quote across rebalances, so
a name absent from today's snapshot is priced at its own most recent spread
rather than at the floor.

Output:
    outputs/reports/spread_coverage.json
    thesis/master_thesis/tables/spread_macros.tex
"""
from __future__ import annotations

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
from src import labels as labels_mod        # noqa: E402
from src.config import BACKTEST             # noqa: E402

log = logging.getLogger("spread_coverage")

REPORTS = ROOT / "outputs" / "reports"
RUNS = REPORTS / "runs"
TABLES = ROOT / "thesis" / "master_thesis" / "tables"

# Quote coverage is a property of the panel and the calendar, not of the
# objective: every cell trades the same universe on the same dates and differs
# only in which names it picks. One cell measures it; the spread across cells is
# reported so that assumption is visible rather than asserted.
CELLS = ("repr_mlp_lambdarankic__x_int", "repr_mlp_ranknet__x_pct")


def _tiers(traded: pd.Series, hs_tau: pd.Series | None,
           hs_carry: pd.Series | None) -> dict:
    """Traded notional under each pricing branch, for one rebalance."""
    idx = traded.index
    own = pd.Series(False, index=idx)
    if hs_tau is not None and len(hs_tau):
        q = pd.to_numeric(hs_tau.reindex(idx), errors="coerce")
        own = q.notna() & np.isfinite(q)
    carried = pd.Series(False, index=idx)
    if hs_carry is not None and len(hs_carry):
        c = pd.to_numeric(hs_carry.reindex(idx), errors="coerce")
        carried = (~own) & c.notna() & np.isfinite(c)
    floor = ~(own | carried)
    return {"quoted": float(traded[own].sum()),
            "carried": float(traded[carried].sum()),
            "floor": float(traded[floor].sum()),
            "floor_names": int(floor.sum())}


def coverage(cell: str, panel, scores, fwd, cache, cfg) -> dict:
    res = bt_mod.run_portfolio(panel, scores, fwd, cfg, risk_cache=cache)
    # `weights` is a one-column frame on a (rebalance_date, permno) MultiIndex.
    weights = res.weights["weight"]
    stamps = list(weights.index.get_level_values(0).unique())
    hs = cache.half_spread

    tot = {"quoted": 0.0, "carried": 0.0, "floor": 0.0}
    hs_carry, w_prev, prev_tau = None, None, None
    floor_dates: list[str] = []

    for tau in stamps:
        w = weights.loc[tau]
        hs_tau = None
        if hs is not None:
            try:
                hs_tau = hs.loc[tau]
            except KeyError:
                hs_tau = pd.Series(dtype=np.float32)
            hs_carry = hs_tau.combine_first(hs_carry) if hs_carry is not None else hs_tau

        if w_prev is None:
            prev = pd.Series(dtype=float)          # opening trade: everything is new
        else:
            try:
                ret_prev = fwd.loc[prev_tau]["fwd_ret"]
            except KeyError:
                ret_prev = None
            prev = bt_mod._drifted_weights(w_prev, ret_prev)

        keys = w.index.union(prev.index)
        delta = w.reindex(keys).fillna(0.0) - prev.reindex(keys).fillna(0.0)
        traded = delta.abs()
        traded = traded[traded > 0]
        if len(traded):
            part = _tiers(traded, hs_tau, hs_carry)
            for k in tot:
                tot[k] += part[k]
            if part["floor"] > 0:
                floor_dates.append(str(pd.Timestamp(tau).date()))
        w_prev, prev_tau = w, tau

    total = sum(tot.values())
    return {"traded_notional": total,
            "notional": tot,
            "share": {k: (v / total if total else 0.0) for k, v in tot.items()},
            "rebalances": len(stamps),
            "rebalances_using_the_floor": len(floor_dates),
            "last_rebalance_using_the_floor": floor_dates[-1] if floor_dates else None}


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    panel, rdates, _sel = data_loader.load_all(use_cache=True)

    score_map, all_dates = {}, set()
    for cell in CELLS:
        s = pd.read_parquet(RUNS / cell / "scores.parquet")
        col = "score" if "score" in s.columns else s.columns[0]
        score_map[cell] = s[col]
        all_dates |= set(s.index.get_level_values("rebalance_date").unique())
    eval_dates = pd.DatetimeIndex(sorted(all_dates))

    # The tiers describe what the COSTED book pays, so the replay runs under the
    # realistic config, exactly as scripts/replay_evaluation.py does.
    net_cfg = replace(BACKTEST, **eval_mod.REALISTIC)
    fwd = labels_mod.forward_returns_for_backtest(panel, rdates, net_cfg,
                                                  emit_dates=eval_dates)
    permnos = pd.Index(sorted({p for s in score_map.values()
                               for p in s.index.get_level_values("permno").unique()}))
    cache = bt_mod.build_backtest_cache(panel, eval_dates, cfg=net_cfg, permnos=permnos)
    log.info("shared inputs ready in %.0fs", time.time() - t0)

    out = {}
    for cell in CELLS:
        out[cell] = coverage(cell, panel, score_map[cell], fwd, cache, net_cfg)
        sh = out[cell]["share"]
        log.info("%-32s quoted %6.3f%%  carried %6.3f%%  floor %6.4f%%",
                 cell, sh["quoted"] * 100, sh["carried"] * 100, sh["floor"] * 100)

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "spread_coverage.json").write_text(
        json.dumps({"cells": out}, indent=1), encoding="utf-8")

    head = out[CELLS[0]]["share"]
    # Two decimals, apportioned by largest remainder so the three printed
    # shares sum to 100.00 exactly. A decomposition that does not add up is the
    # first thing a reader checks.
    import math
    scaled = [head[k] * 10000 for k in ("quoted", "carried", "floor")]
    floors = [math.floor(x) for x in scaled]
    for i in sorted(range(3), key=lambda i: -(scaled[i] - floors[i]))[
            :int(round(sum(scaled) - sum(floors)))]:
        floors[i] += 1
    q, c, f = (v / 100 for v in floors)
    assert abs(q + c + f - 100.0) < 1e-9, (q, c, f)

    B = chr(92)
    lines = ["% generated by scripts/build_spread_coverage.py -- do not edit",
             f"% share of traded notional by spread tier, measured on {CELLS[0]}",
             f"{B}newcommand{{{B}SpreadQuoted}}{{{q:.2f}{B}%}}",
             f"{B}newcommand{{{B}SpreadCarried}}{{{c:.2f}{B}%}}",
             f"{B}newcommand{{{B}SpreadFloor}}{{{f:.2f}{B}%}}"]
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "spread_macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("wrote spread_coverage.json and spread_macros.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

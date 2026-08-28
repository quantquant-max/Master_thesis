"""Walk-forward cross-validation with a purge.

The design is walk-forward only: each fold trains on the history preceding its
test block, separated from it by a purge gap.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from .config import SPLITS

import logging

log = logging.getLogger("splits")



def _purge_gap(cfg) -> pd.Timedelta:
    """Calendar gap that removes exactly one rebalance period at each boundary.

    Labels on this grid are rebalance-to-rebalance and therefore do not overlap
    each other: the label formed at tau is realised over (tau, tau_next], so
    consecutive labels share only an endpoint. The only training observation
    that can reach into a later block is the one whose window terminates on
    that block's first date, and dropping a single rebalance period removes it.
    That is the whole purge requirement here, and it is what this gap does.

    NO EMBARGO IS ADDED. An embargo removes training observations that FOLLOW a
    test block, to stop serial correlation leaking backwards across the split;
    that is a k-fold / CPCV condition. Under a walk-forward schedule training
    always precedes validation and validation always precedes test, so no
    training observation ever follows an evaluation block and the embargo has
    nothing to protect. A combinatorial-CV design, where train blocks DO follow
    test blocks, would need one -- no such path exists in this repository.
    `embargo_days` is retained so an ablation could request one; at the thesis
    value of 0 it is inert.

    Implementation note. The gap is calendar time while the grid is monthly, so
    it must be long enough to always skip one rebalance and short enough to
    never skip two. On the month-end calendar of this sample, one-period
    spacing runs 28-33 days and two-period spacing starts at 57, so any gap in
    (33, 57) drops exactly one period. `label_horizon_days` counts TRADING
    days, so it is converted at 7/5 with a five-day holiday cushion: 23 -> 38,
    comfortably inside that band. `walk_forward_purged` checks the realised
    drop rather than trusting this arithmetic.
    """
    horizon_cal = int(np.ceil(cfg.label_horizon_days * 7.0 / 5.0)) + 5
    return pd.Timedelta(days=max(horizon_cal, cfg.label_horizon_days) + cfg.embargo_days)


@dataclass
class Fold:
    k: int
    train_idx: pd.DatetimeIndex
    val_idx: pd.DatetimeIndex
    test_idx: pd.DatetimeIndex


def walk_forward_purged(
    rebalance_dates: pd.DatetimeIndex,
    cfg=SPLITS,
) -> Iterator[Fold]:
    rb = pd.DatetimeIndex(sorted(rebalance_dates))
    # The final rebalance is not scoreable: its label window has no closing
    # date, so `labels.forward_returns` iterates `range(len(rb) - 1)` and emits
    # nothing for it. Emitting it as a test date would put a date in a test
    # block that silently disappears downstream -- scores are intersected with
    # the forward returns -- leaving the fold geometry claiming one more
    # evaluated rebalance than any artifact can contain. The return earned over
    # that last month is still evaluated: it is the label of the second-to-last
    # rebalance, which IS scored.
    rb = rb[:-1]
    n = len(rb)
    gap = _purge_gap(cfg)
    k = 0
    while True:
        ts_pos = cfg.min_train_periods + k * cfg.test_periods
        if ts_pos >= n:
            return
        # The final block is scored even when fewer than `test_periods` months
        # remain. Requiring a full block silently discarded up to
        # `test_periods - 1` of the most RECENT months -- nine of them on the
        # production calendar, the whole of April-December 2025 -- which is the
        # one part of the sample a reader is most likely to ask about. A short
        # block is a smaller test set, not an invalid one: the fold is built by
        # the identical rule and its months tile the timeline without overlap.
        te_pos = min(ts_pos + cfg.test_periods, n)
        test_idx = rb[ts_pos:te_pos]

        train_cutoff = test_idx[0] - gap
        train_all = rb[rb <= train_cutoff]
        if len(train_all) <= cfg.val_periods:
            k += 1
            continue
        val_idx = train_all[-cfg.val_periods:]
        val_cutoff = val_idx[0] - gap
        train_idx = train_all[train_all <= val_cutoff]
        if cfg.max_train_periods is not None:
            train_idx = train_idx[-int(cfg.max_train_periods):]
        if len(train_idx) < int(cfg.min_train_after_purge):
            log.info(
                "fold %d skipped: %d train months < %d after purge; its test "
                "block %s..%s is never scored",
                k, len(train_idx), int(cfg.min_train_after_purge),
                test_idx.min().date(), test_idx.max().date(),
            )
            k += 1
            continue

        # Raises, not asserts: `python -O` strips asserts and these are the
        # only runtime purge invariants.
        if not test_idx.min() > val_idx.max():
            raise ValueError(f"fold {k}: test overlaps validation")
        if not val_idx.min() > train_idx.max():
            raise ValueError(f"fold {k}: validation overlaps training")
        # The calendar gap is an IMPLEMENTATION of "drop one rebalance period";
        # check the realisation rather than trusting the day arithmetic, which
        # would silently stop purging under a different rebalance frequency.
        for lo, hi, name in ((train_idx.max(), val_idx.min(), "train/validation"),
                             (val_idx.max(), test_idx.min(), "validation/test")):
            purged = int(((rb > lo) & (rb < hi)).sum())
            if purged < 1:
                raise ValueError(
                    f"fold {k}: no rebalance purged at the {name} boundary "
                    f"({lo.date()} -> {hi.date()}); the last label window of the "
                    f"earlier block terminates inside the later one"
                )
        yield Fold(k=k, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)
        k += 1

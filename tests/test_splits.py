"""Leakage guards for the walk-forward purge.

This is the property an examiner probes first and the one the repo had no test
for. `walk_forward_purged` raises only on block ORDERING (test after validation,
validation after training); those checks would pass with a zero-day gap, because
ordering says nothing about whether a training label window reaches forward into
the test block.

The label window of a rebalance runs to the NEXT rebalance in the grid, so the
question these tests answer is: does the label of the last training (or
validation) date terminate strictly before the first test date? The deployed fit
trains on training and validation CONCATENATED, so the validation boundary is
the binding one.

`label_horizon_days` is a TIGHT bound on this calendar -- 23 trading days is
attained, never exceeded -- so the margin is asserted rather than assumed.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import splits as sp
from src.config import SPLITS


def _grid(periods: int = 340, start: str = "1996-01-01") -> pd.DatetimeIndex:
    """A business-month-end rebalance calendar, the production cadence."""
    return pd.DatetimeIndex(pd.date_range(start, periods=periods, freq="BME"))


def _label_end(grid: pd.DatetimeIndex, tau: pd.Timestamp) -> pd.Timestamp:
    """Where the label of `tau` closes: the next rebalance in the grid."""
    pos = grid.searchsorted(tau)
    assert grid[pos] == tau, "tau must be on the grid"
    assert pos + 1 < len(grid), "tau must have a successor for the test to mean anything"
    return grid[pos + 1]


# ---------------------------------------------------------------------------
# The gap itself
# ---------------------------------------------------------------------------
def test_production_purge_gap_is_38_calendar_days_and_carries_no_embargo():
    """ceil(23 * 7/5) + 5 = 38 calendar days: one rebalance period, no embargo.

    The embargo was removed because it protects against training observations
    that FOLLOW a test block, which a walk-forward schedule never produces.
    """
    assert SPLITS.label_horizon_days == 23
    assert SPLITS.embargo_days == 0
    assert sp._purge_gap(SPLITS) == pd.Timedelta(days=38)


def test_the_gap_drops_exactly_one_rebalance_at_every_boundary():
    """The calendar gap implements a grid rule; pin the realisation.

    It must always skip one rebalance (widest month-end spacing 33 days) and
    never two (narrowest two-period spacing 57 days).
    """
    grid = _grid()
    folds = list(sp.walk_forward_purged(grid, SPLITS))
    assert folds
    for f in folds:
        tv = int(((grid > f.train_idx.max()) & (grid < f.val_idx.min())).sum())
        vt = int(((grid > f.val_idx.max()) & (grid < f.test_idx.min())).sum())
        assert tv == 1, f"fold {f.k}: {tv} rebalances purged at train/validation"
        assert vt == 1, f"fold {f.k}: {vt} rebalances purged at validation/test"


def test_a_gap_that_purges_nothing_is_refused_at_runtime():
    """The runtime invariant catches a purge that stops purging."""
    grid = _grid()
    none_at_all = replace(SPLITS, label_horizon_days=0, embargo_days=0)
    assert sp._purge_gap(none_at_all) < pd.Timedelta(days=10)
    with pytest.raises(ValueError, match="no rebalance purged"):
        list(sp.walk_forward_purged(grid, none_at_all))


def test_every_labellable_rebalance_after_the_burn_in_is_scored():
    """The trailing months must not be silently discarded.

    A final block shorter than `test_periods` is scored rather than dropped;
    requiring a full block threw away up to `test_periods - 1` of the most
    recent months. The one date legitimately left out is the last rebalance on
    the grid, which has no successor and therefore no label.
    """
    grid = _grid()
    scoreable = grid[:-1]
    folds = list(sp.walk_forward_purged(grid, SPLITS))
    scored = pd.DatetimeIndex(sorted(set().union(*[set(f.test_idx) for f in folds])))
    assert scored.max() == scoreable.max(), (
        f"{int((scoreable > scored.max()).sum())} labellable trailing rebalance(s) never scored"
    )
    # contiguous from the first scored date to the last labellable one
    assert list(scored) == list(scoreable[scoreable >= scored.min()])


def test_a_short_final_block_is_still_a_valid_fold():
    """The partial block obeys every rule a full block obeys."""
    grid = _grid(periods=341)          # forces a remainder
    folds = list(sp.walk_forward_purged(grid, SPLITS))
    last = folds[-1]
    assert 0 < len(last.test_idx) <= SPLITS.test_periods
    assert last.test_idx.min() > last.val_idx.max()
    assert len(last.val_idx) == SPLITS.val_periods
    assert _label_end(grid, last.val_idx[-1]) < last.test_idx[0]


def test_the_horizon_bound_covers_every_window_on_a_month_end_calendar():
    """23 trading days is tight: attained, never exceeded."""
    days = pd.DatetimeIndex(pd.bdate_range("1995-01-01", "2025-12-31"))
    pe = pd.date_range(days.min(), days.max(), freq="BME")
    pos = days.searchsorted(pe, side="right") - 1
    rb = days[np.unique(pos[pos >= 0])]
    spans = np.diff(days.searchsorted(rb))
    assert spans.max() <= SPLITS.label_horizon_days, (
        f"a {spans.max()}-day window exceeds the {SPLITS.label_horizon_days}-day "
        "purge bound; the gap no longer covers the label"
    )


# ---------------------------------------------------------------------------
# The leakage property
# ---------------------------------------------------------------------------
def test_no_training_label_window_reaches_the_validation_block():
    grid = _grid()
    folds = list(sp.walk_forward_purged(grid, SPLITS))
    assert folds, "fixture must produce folds"
    for f in folds:
        assert _label_end(grid, f.train_idx[-1]) < f.val_idx[0], (
            f"fold {f.k}: the last training label closes at or after validation")


def test_no_validation_label_window_reaches_the_test_block():
    """The binding constraint: the deployed fit trains on train + validation."""
    grid = _grid()
    folds = list(sp.walk_forward_purged(grid, SPLITS))
    for f in folds:
        assert _label_end(grid, f.val_idx[-1]) < f.test_idx[0], (
            f"fold {f.k}: the last validation label closes at or after test")


def test_the_leakage_margin_is_reported_and_positive():
    """Not just non-negative -- there must be real slack at every boundary."""
    grid = _grid()
    margins = []
    for f in sp.walk_forward_purged(grid, SPLITS):
        margins.append((f.test_idx[0] - _label_end(grid, f.val_idx[-1])).days)
    assert min(margins) > 0
    # On this calendar the realised slack is comfortably positive; a change that
    # silently ate it would trip here long before it produced leakage.
    assert min(margins) >= 20, f"leakage margin fell to {min(margins)} days"


def test_the_leakage_assertion_is_not_vacuous():
    """A gap that purges nothing WOULD leak, which is why the check exists.

    The runtime invariant now refuses such a configuration, so the leak is
    demonstrated on the fold geometry directly rather than through the driver.
    """
    grid = _grid()
    # Blocks laid out with no purge at all: validation's last label closes ON
    # the first test date.
    val_end = grid[100]
    test_start = grid[101]
    assert _label_end(grid, val_end) >= test_start, (
        "with no purged rebalance the last validation label reaches the test "
        "block; this is the condition the 38-day gap removes"
    )


# ---------------------------------------------------------------------------
# Block structure
# ---------------------------------------------------------------------------
def test_test_blocks_tile_forward_without_overlap():
    grid = _grid()
    folds = list(sp.walk_forward_purged(grid, SPLITS))
    seen: set = set()
    prev_end = None
    for f in folds:
        # every block is full except possibly the last, which absorbs the remainder
        expected = SPLITS.test_periods if f is not folds[-1] else len(f.test_idx)
        assert len(f.test_idx) == expected
        assert 0 < len(f.test_idx) <= SPLITS.test_periods
        assert not (set(f.test_idx) & seen), f"fold {f.k}: test dates reused"
        seen |= set(f.test_idx)
        if prev_end is not None:
            assert f.test_idx[0] > prev_end
        prev_end = f.test_idx[-1]


def test_blocks_never_share_a_date():
    grid = _grid()
    for f in sp.walk_forward_purged(grid, SPLITS):
        assert not (set(f.train_idx) & set(f.val_idx))
        assert not (set(f.val_idx) & set(f.test_idx))
        assert not (set(f.train_idx) & set(f.test_idx))


def test_validation_is_the_tail_of_the_purged_history():
    grid = _grid()
    for f in sp.walk_forward_purged(grid, SPLITS):
        assert len(f.val_idx) == SPLITS.val_periods
        assert f.val_idx[-1] < f.test_idx[0]
        assert len(f.train_idx) >= SPLITS.min_train_after_purge


def test_training_history_expands_across_folds():
    grid = _grid()
    folds = list(sp.walk_forward_purged(grid, SPLITS))
    starts = [f.train_idx[0] for f in folds]
    lengths = [len(f.train_idx) for f in folds]
    assert len(set(starts)) == 1, "expanding window: every fold starts at the same date"
    assert lengths == sorted(lengths), "training history must not shrink"


def test_every_emitted_test_date_can_carry_a_label():
    """A test date with no label is a date that silently vanishes downstream.

    `labels.forward_returns` iterates `range(len(rb) - 1)`, so the final
    rebalance never receives a label: its window has no closing date. Emitting
    it as a test date made the fold geometry claim one more evaluated rebalance
    than scores.parquet could ever contain, because scores are intersected with
    the forward returns before the backtest sees them.
    """
    grid = _grid()
    labellable = set(grid[:-1])
    folds = list(sp.walk_forward_purged(grid, SPLITS))
    emitted = set().union(*[set(f.test_idx) for f in folds])
    assert emitted <= labellable, (
        f"{sorted(emitted - labellable)} cannot be labelled but are scheduled for scoring"
    )
    # ...and nothing labellable after the burn-in is left out.
    scored = pd.DatetimeIndex(sorted(emitted))
    tail = [d for d in grid[:-1] if d > scored.max()]
    assert not tail, f"{len(tail)} labellable rebalance(s) never scored"


def test_training_and_validation_dates_are_labellable_too():
    """Every fitted observation needs a label, not just every scored one."""
    grid = _grid()
    labellable = set(grid[:-1])
    for f in sp.walk_forward_purged(grid, SPLITS):
        assert set(f.train_idx) <= labellable, f"fold {f.k}: unlabellable training date"
        assert set(f.val_idx) <= labellable, f"fold {f.k}: unlabellable validation date"

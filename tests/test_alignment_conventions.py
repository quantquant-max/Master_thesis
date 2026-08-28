"""Pins for the three alignment conventions.

1. Turnover is measured against the DRIFTED book, not the book as it was set.
2. A per-date series is stamped at the rebalance that FORMED the book, so any
   calendar slicing must run on the month the return was EARNED.
3. A factor bin closes at the next REBALANCE, taken from the grid, not at the
   next date that survived into the PnL series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import backtest as bt
from src import factor_regression as fr
from src.metrics import earned_month, on_earned_month


# ---------------------------------------------------------------------------
# 1. Weight drift
# ---------------------------------------------------------------------------
def test_drift_formula_matches_hand_calculation():
    w = pd.Series({1: 0.5, 2: -0.5})
    r = pd.Series({1: 0.20, 2: -0.10})          # long +20%, short -10% => both win
    nav = 1.0 + (0.5 * 0.20 + -0.5 * -0.10)     # 1.15
    got = bt._drifted_weights(w, r)
    assert got.loc[1] == pytest.approx(0.5 * 1.20 / nav)
    assert got.loc[2] == pytest.approx(-0.5 * 0.90 / nav)
    # A winning long grows as a share of the book; a winning short shrinks.
    assert got.loc[1] > 0.5
    assert abs(got.loc[2]) < 0.5


def test_drift_is_identity_when_nothing_moves():
    w = pd.Series({1: 0.5, 2: -0.5})
    r = pd.Series({1: 0.0, 2: 0.0})
    pd.testing.assert_series_equal(bt._drifted_weights(w, r), w)


def test_drift_preserves_gross_only_when_returns_are_flat():
    """Drift changes the gross exposure -- that is the whole point of it."""
    w = pd.Series({1: 2.0, 2: -2.0})
    moved = bt._drifted_weights(w, pd.Series({1: 0.30, 2: -0.20}))
    assert moved.abs().sum() != pytest.approx(4.0)
    flat = bt._drifted_weights(w, pd.Series({1: 0.0, 2: 0.0}))
    assert flat.abs().sum() == pytest.approx(4.0)


def test_a_name_wiped_out_carries_no_position_forward():
    # NAV stays well away from zero, so this isolates the wipeout itself.
    w = pd.Series({1: 0.5, 2: -0.5})
    got = bt._drifted_weights(w, pd.Series({1: -1.0, 2: 0.0}))
    assert got.loc[1] == pytest.approx(0.0)
    assert got.loc[2] == pytest.approx(-0.5 / 0.5)     # nav = 1 - 0.5


def test_a_nav_wiped_to_zero_falls_back_to_the_as_set_book():
    """Weights are undefined at NAV 0; the guard must not divide by it."""
    w = pd.Series({1: 1.0, 2: -1.0})
    pd.testing.assert_series_equal(
        bt._drifted_weights(w, pd.Series({1: -1.0, 2: 0.0})), w)


def test_missing_returns_are_treated_as_flat_not_dropped():
    w = pd.Series({1: 0.5, 2: -0.5})
    got = bt._drifted_weights(w, pd.Series({1: 0.0}))
    assert set(got.index) == {1, 2}
    assert got.loc[2] == pytest.approx(-0.5)


def test_carrying_a_book_unchanged_still_costs_turnover():
    """The defect this fix closes: an unchanged target used to be free."""
    w = pd.Series({1: 0.5, 2: -0.5})
    r = pd.Series({1: 0.20, 2: -0.10})
    carried = bt._drifted_weights(w, r)
    as_set_turnover = (w - w).abs().sum() / 2.0
    drifted_turnover = (w - carried).abs().sum() / 2.0
    assert as_set_turnover == pytest.approx(0.0)
    assert drifted_turnover > 0.0


# ---------------------------------------------------------------------------
# 2. Earned-month stamping
# ---------------------------------------------------------------------------
def test_earned_month_is_the_month_after_the_stamp():
    idx = pd.DatetimeIndex(["2003-04-30", "2007-12-31", "2021-12-31", "2025-03-31"])
    got = earned_month(idx)
    assert [f"{d:%Y-%m}" for d in got] == ["2003-05", "2008-01", "2022-01", "2025-04"]


def test_earned_month_survives_a_month_end_that_falls_on_a_weekend():
    """A MonthEnd offset would return the SAME month here and do nothing."""
    # 2003-05-31 was a Saturday, so the last trading day is the 30th.
    idx = pd.DatetimeIndex(["2003-05-30", "2022-12-30"])
    assert [f"{d:%Y-%m}" for d in earned_month(idx)] == ["2003-06", "2023-01"]
    naive = idx + pd.offsets.MonthEnd(1)
    assert [f"{d:%Y-%m}" for d in naive] == ["2003-05", "2022-12"]   # the bug


def test_regime_slice_moves_the_boundary_month():
    """A December stamp belongs to the following January, not to that year."""
    idx = pd.DatetimeIndex(["2021-11-30", "2021-12-31", "2022-01-31"])
    s = pd.Series([1.0, 2.0, 3.0], index=idx)
    assert s.loc["2022-01":"2022-12"].tolist() == [3.0]          # by stamp
    assert on_earned_month(s).loc["2022-01":"2022-12"].tolist() == [2.0, 3.0]


# ---------------------------------------------------------------------------
# 3. Factor bins come from the grid
# ---------------------------------------------------------------------------
def _grid():
    return pd.DatetimeIndex(["2020-01-31", "2020-02-28", "2020-03-31",
                             "2020-04-30", "2020-05-29"])


def test_forward_bins_close_at_the_next_grid_date():
    g = _grid()
    bins = fr._forward_bins(g[:3], g)
    assert bins == [(g[0], g[1]), (g[1], g[2]), (g[2], g[3])]
    # The last stamp keeps a bin, because its exit exists on the grid.
    assert bins[-1][1] == g[3]


def test_a_hole_in_the_pnl_does_not_stretch_a_bin():
    """Without the grid, dropping 2020-02-28 doubles the preceding window."""
    g = _grid()
    holed = pd.DatetimeIndex([g[0], g[2], g[3]])
    with_grid = fr._forward_bins(holed, g)
    without = fr._forward_bins(holed, None)
    assert with_grid[0] == (g[0], g[1])      # correct: one month
    assert without[0] == (g[0], g[2])        # the bug: two months


def test_forward_bins_skip_a_stamp_that_is_not_on_the_grid():
    g = _grid()
    off = pd.DatetimeIndex([g[0], pd.Timestamp("2020-02-14"), g[2]])
    assert fr._forward_bins(off, g) == [(g[0], g[1]), (g[2], g[3])]


def test_final_grid_date_has_no_bin():
    g = _grid()
    assert fr._forward_bins(pd.DatetimeIndex([g[-1]]), g) == []

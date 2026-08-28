"""Pins for the rebalance-to-rebalance label window.

The label of rebalance tau covers the period from tau to the NEXT rebalance in
the grid, under every return convention, so the label horizon and the holding
period of the book formed at tau are the same window by construction. These
tests pin that definition directly: variable window lengths, the shared exit
close across conventions, the unlabeled final rebalance, and input hygiene.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import labels as labels_mod


def _panel(n_days: int = 60) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Two names on a deterministic price path: close 100+t, open 100+t-0.5."""
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    rows = []
    for permno in (1, 2):
        for t, d in enumerate(dates):
            rows.append({"date": d, "permno": permno,
                         "price": 100.0 + t, "open": 100.0 + t - 0.5,
                         "del_flg": False, "del_reason": np.nan})
    panel = pd.DataFrame(rows)
    panel["adj_price"] = panel["price"]
    panel["adj_open"] = panel["open"]
    panel["ret"] = panel.groupby("permno", sort=False)["price"].pct_change()
    return panel, dates


def test_window_runs_to_the_next_rebalance_whatever_its_length():
    panel, dates = _panel()
    rb = pd.DatetimeIndex([dates[0], dates[19], dates[42]])
    fwd = labels_mod.forward_returns(
        panel, rb, execution_lag_days=0, return_convention="close_to_close")

    got = fwd["fwd_ret"].xs(1, level="permno")
    # 19-day window, then a 23-day window: each exits at the next grid date.
    assert got.loc[dates[0]] == pytest.approx(119.0 / 100.0 - 1.0)
    assert got.loc[dates[19]] == pytest.approx(142.0 / 119.0 - 1.0)


def test_final_rebalance_carries_no_label():
    panel, dates = _panel()
    rb = pd.DatetimeIndex([dates[0], dates[19], dates[42]])
    fwd = labels_mod.forward_returns(
        panel, rb, execution_lag_days=0, return_convention="close_to_close")
    labelled = fwd.index.get_level_values("rebalance_date").unique()
    assert dates[42] not in labelled
    assert set(labelled) == {dates[0], dates[19]}


def test_gross_and_net_conventions_share_the_exit_close():
    panel, dates = _panel()
    rb = pd.DatetimeIndex([dates[0], dates[19]])
    gross = labels_mod.forward_returns(
        panel, rb, execution_lag_days=0, return_convention="close_to_close")
    net = labels_mod.forward_returns(
        panel, rb, execution_lag_days=1, return_convention="open_to_close")
    # Same exit close (119.0); entries differ: close 100.0 vs next open 100.5.
    assert gross["fwd_ret"].loc[(dates[0], 1)] == pytest.approx(119.0 / 100.0 - 1.0)
    assert net["fwd_ret"].loc[(dates[0], 1)] == pytest.approx(119.0 / 100.5 - 1.0)


def test_unsorted_and_duplicated_grid_is_normalised():
    panel, dates = _panel()
    messy = pd.DatetimeIndex([dates[19], dates[0], dates[19], dates[42]])
    clean = pd.DatetimeIndex([dates[0], dates[19], dates[42]])
    a = labels_mod.forward_returns(
        panel, messy, execution_lag_days=0, return_convention="close_to_close")
    b = labels_mod.forward_returns(
        panel, clean, execution_lag_days=0, return_convention="close_to_close")
    pd.testing.assert_frame_equal(a, b)


def test_emit_dates_restricts_output_without_moving_the_exit():
    """The grid defines the window; emit_dates only filters which taus appear.

    This is the guard for the evaluation path: the backtest evaluates a SUBSET
    of the grid, and computing labels on that subset alone would exit each one
    at the next EVALUATED date.
    """
    panel, dates = _panel()
    grid = pd.DatetimeIndex([dates[0], dates[19], dates[42]])
    full = labels_mod.forward_returns(
        panel, grid, execution_lag_days=0, return_convention="close_to_close")
    subset = labels_mod.forward_returns(
        panel, grid, execution_lag_days=0, return_convention="close_to_close",
        emit_dates=pd.DatetimeIndex([dates[19]]))

    assert set(subset.index.get_level_values("rebalance_date")) == {dates[19]}
    pd.testing.assert_frame_equal(subset, full.loc[[dates[19]]])


def test_passing_a_subset_as_the_grid_would_move_the_exit():
    """Pins WHY emit_dates exists: the subset-as-grid call is a different window."""
    panel, dates = _panel()
    grid = pd.DatetimeIndex([dates[0], dates[19], dates[42]])
    correct = labels_mod.forward_returns(
        panel, grid, execution_lag_days=0, return_convention="close_to_close",
        emit_dates=pd.DatetimeIndex([dates[0]]))
    # Dropping the middle rebalance from the GRID stretches the first window
    # from 19 days to 42, and the frames must therefore disagree.
    stretched = labels_mod.forward_returns(
        panel, pd.DatetimeIndex([dates[0], dates[42]]),
        execution_lag_days=0, return_convention="close_to_close")
    assert correct["fwd_ret"].loc[(dates[0], 1)] == pytest.approx(119.0 / 100.0 - 1.0)
    assert stretched["fwd_ret"].loc[(dates[0], 1)] == pytest.approx(142.0 / 100.0 - 1.0)


def test_last_grid_date_keeps_its_label_when_it_is_the_last_emitted():
    """The final EVALUATED date must still be labelled if the grid runs on."""
    panel, dates = _panel()
    grid = pd.DatetimeIndex([dates[0], dates[19], dates[42]])
    fwd = labels_mod.forward_returns(
        panel, grid, execution_lag_days=0, return_convention="close_to_close",
        emit_dates=pd.DatetimeIndex([dates[0], dates[19]]))
    assert set(fwd.index.get_level_values("rebalance_date")) == {dates[0], dates[19]}


def test_emit_date_outside_the_grid_is_rejected():
    panel, dates = _panel()
    with pytest.raises(ValueError, match="absent from the rebalance grid"):
        labels_mod.forward_returns(
            panel, pd.DatetimeIndex([dates[0], dates[19]]),
            execution_lag_days=0, return_convention="close_to_close",
            emit_dates=pd.DatetimeIndex([dates[25]]))


def test_single_date_grid_yields_an_empty_frame():
    panel, dates = _panel()
    fwd = labels_mod.forward_returns(
        panel, pd.DatetimeIndex([dates[0]]),
        execution_lag_days=0, return_convention="close_to_close")
    assert fwd.empty
    assert list(fwd.index.names) == ["rebalance_date", "permno"]

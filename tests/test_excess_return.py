"""The excess-return convention: the risk-free term keys on NET investment.

A Sharpe ratio is defined on an excess return, while the backtest accumulates a
weighted sum of asset returns with no cash term. The identity relating the two,

    sum_i w_i (r_i - rf) = sum_i w_i r_i - rf * sum_i w_i,

makes the correction proportional to net investment and independent of gross
exposure. That is why the dollar-neutral book needs no correction while the
one-sided leg diagnostics do.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.metrics import excess_return, perf_summary


def _world(seed: int = 0, n: int = 240):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2004-01-31", periods=n, freq="ME")
    pnl = pd.Series(rng.normal(0.01, 0.05, n), index=idx)
    rf = pd.Series(np.full(n, 0.002), index=idx)          # 2.4%/yr, constant
    return pnl, rf


def test_dollar_neutral_book_needs_no_correction():
    """Net investment zero -> the raw series already IS the excess series."""
    pnl, rf = _world()
    out = excess_return(pnl, rf, 0.0)
    pd.testing.assert_series_equal(out, pnl)


def test_long_only_book_pays_the_risk_free_rate_on_its_net_investment():
    """A long book at gross G gives up G*rf: equity forgone plus G-1 borrowed."""
    pnl, rf = _world()
    for G in (1.0, 2.0, 4.0):
        out = excess_return(pnl, rf, +G)
        assert out.mean() == pytest.approx(pnl.mean() - G * rf.mean(), rel=1e-12)


def test_short_only_book_is_credited_because_it_is_a_net_lender():
    """A short book holds its own proceeds in cash, so the term flips sign."""
    pnl, rf = _world()
    out = excess_return(pnl, rf, -4.0)
    assert out.mean() == pytest.approx(pnl.mean() + 4.0 * rf.mean(), rel=1e-12)
    assert out.mean() > pnl.mean()


def test_corrected_sharpe_is_invariant_to_leverage():
    """The whole point: a figure struck at a leg's own scale carries over to the
    same book delevered, so the comparison at matched volatility stays valid."""
    pnl, rf = _world()
    sharpes = []
    for G in (0.5, 1.0, 4.0):
        sharpes.append(perf_summary(excess_return(G * pnl, rf, +G))["Sharpe"])
    assert sharpes[0] == pytest.approx(sharpes[1], rel=1e-9)
    assert sharpes[1] == pytest.approx(sharpes[2], rel=1e-9)


def test_absent_risk_free_series_degrades_to_the_uncorrected_convention():
    pnl, _ = _world()
    pd.testing.assert_series_equal(excess_return(pnl, None, 4.0), pnl)

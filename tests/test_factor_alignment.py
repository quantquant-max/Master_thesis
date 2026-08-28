"""Regression test for the factor-regression forward alignment.

The old implementation binned daily factors over (prev_tau, tau] -- the window
BEFORE the strategy return -- which measured a lead-lag relationship instead of
an exposure and left the systematic part of the return in alpha. This test
makes that bug's signature fail loudly if it ever returns: a strategy that IS
the forward-binned market must regress to beta 1 / alpha 0, and a strategy that
is the LAGGED bin must not.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import factor_regression as fr


@pytest.fixture()
def world(monkeypatch):
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2015-01-02", periods=1300)
    ff = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.0003, 0.01, len(days)),
            "RF": np.zeros(len(days)),
        },
        index=days,
    )
    monkeypatch.setattr(fr, "load_ff_factors", lambda **kw: ff)
    taus = pd.DatetimeIndex([m for m in pd.date_range(days[5], days[-5], freq="BME") if m in set(days)])
    assert len(taus) >= 30

    fwd_bins = {}
    for lo, hi in zip(taus[:-1], taus[1:]):
        sub = ff.loc[(ff.index > lo) & (ff.index <= hi), "Mkt-RF"]
        fwd_bins[lo] = float((1.0 + sub).prod() - 1.0)
    fwd = pd.Series(fwd_bins).sort_index()
    return ff, taus, fwd


def test_forward_binned_market_strategy_has_unit_beta_and_zero_alpha(world):
    ff, taus, fwd = world
    pnl = fwd.reindex(taus)          # the strategy IS next period's market
    out = fr.factor_regression(pnl, factors=("Mkt-RF",))
    assert out is not None
    assert out["Mkt-RF_beta"] == pytest.approx(1.0, abs=1e-6)
    assert out["alpha_ann"] == pytest.approx(0.0, abs=1e-6)
    assert out["r_squared"] > 0.999999


def test_lagged_bin_shows_no_exposure(world):
    """The old (prev_tau, tau] alignment's signature: beta driven to zero."""
    ff, taus, fwd = world
    lagged = fwd.shift(1).dropna()   # stamped one rebalance late
    out = fr.factor_regression(lagged, factors=("Mkt-RF",))
    assert out is not None
    assert abs(out["Mkt-RF_beta"]) < 0.35
    assert out["r_squared"] < 0.15


def test_bins_past_factor_coverage_are_dropped_not_mismeasured(world, caplog):
    ff, taus, fwd = world
    pnl = fwd.reindex(taus)
    # Truncate the factor history so the last windows extend past coverage.
    short_ff = ff.loc[: taus[-6]]
    import unittest.mock as mock
    with mock.patch.object(fr, "load_ff_factors", lambda **kw: short_ff):
        out = fr.factor_regression(pnl, factors=("Mkt-RF",))
    assert out is not None
    # The uncovered bins are gone rather than compounded over partial windows.
    assert out["n_obs"] < len(pnl) - 1
    assert out["Mkt-RF_beta"] == pytest.approx(1.0, abs=1e-6)

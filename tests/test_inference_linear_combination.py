"""Contract tests for the linear-combination estimator and the contrast-shift test.

`sharpe_linear_combination` exists because a decomposition raises an estimand
neither of the two older estimators covers: whether the GAP between two steps is
the same under two training schedules is a contrast of contrasts. The table that
asked that question previously answered it by comparing two retention ratios,
which carry no standard error of their own.

The estimator is only trustworthy if it is a strict generalisation, so the first
two tests pin the reductions: weights (-1, +1) must reproduce
`sharpe_difference_se` and weights (-1/K, ..., +1/K, ...) must reproduce
`pooled_sharpe_difference_se`, to floating-point tolerance and on the same lag.
The remaining tests pin the delta method against an independent circular block
bootstrap, the invariances the estimand must have, and the alignment guard.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import inference as inf


PPY = 12.0
K = 5
T = 240


def _panel(seed: int = 0, n: int = K, t: int = T, rho: float = 0.7):
    """n correlated series with mild autocorrelation, as monthly book returns are."""
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0, 0.03, t)
    out = []
    for _ in range(n):
        e = rng.normal(0.0, 0.02, t)
        x = rho * common + np.sqrt(1 - rho ** 2) * e
        x[1:] += 0.15 * x[:-1]          # serial dependence the HAC kernel must see
        out.append(x + 0.004)
    return out


def test_pairwise_weights_reduce_to_sharpe_difference_se():
    a, b = _panel(seed=1, n=2)
    d0, s0, l0 = inf.sharpe_difference_se(a, b, periods_per_year=PPY)
    d1, s1, l1 = inf.sharpe_linear_combination([a, b], [-1.0, 1.0], periods_per_year=PPY)
    assert l0 == l1
    assert d1 == pytest.approx(d0, rel=0, abs=1e-12)
    assert s1 == pytest.approx(s0, rel=0, abs=1e-12)


def test_equal_weights_reduce_to_pooled_sharpe_difference_se():
    a_list = _panel(seed=2)
    b_list = _panel(seed=3)
    d0, s0, l0 = inf.pooled_sharpe_difference_se(a_list, b_list, periods_per_year=PPY)
    d1, s1, l1 = inf.sharpe_linear_combination(
        a_list + b_list, [-1.0 / K] * K + [1.0 / K] * K, periods_per_year=PPY)
    assert l0 == l1
    assert d1 == pytest.approx(d0, rel=0, abs=1e-12)
    assert s1 == pytest.approx(s0, rel=0, abs=1e-12)


def test_point_estimate_is_the_weighted_sum_of_sharpe_ratios():
    """The delta method must not perturb the estimate it linearises around."""
    series = _panel(seed=4, n=3)
    w = [1.0, -2.0, 1.0]
    ddof1 = np.sqrt((T - 1) / T)
    manual = sum(
        wk * (x.mean() / x.std(ddof=0)) for wk, x in zip(w, series)
    ) * np.sqrt(PPY) * ddof1
    got, _, _ = inf.sharpe_linear_combination(series, w, periods_per_year=PPY)
    assert got == pytest.approx(manual, rel=1e-12)


def test_standard_error_agrees_with_a_circular_block_bootstrap():
    """The analytic SE is validated against resampling, not only against itself.

    The two estimate the same quantity by different routes, so they agree only
    up to bootstrap noise; 25% is a loose band that still fails an estimator
    with a wrong gradient or a missing cross-series covariance block.
    """
    series = _panel(seed=5, n=6, rho=0.6)
    w = [1.0, -2.0, 1.0, -1.0, 2.0, -1.0]
    _, se, lag = inf.sharpe_linear_combination(series, w, periods_per_year=PPY)

    rng = np.random.default_rng(11)
    blk = inf._block_length(T)
    draws = []
    for _ in range(600):
        idx = inf._circular_block_index(rng, T, blk)
        d_i, _, _ = inf.sharpe_linear_combination(
            [s[idx] for s in series], w, lag=lag, periods_per_year=PPY)
        draws.append(d_i)
    assert se == pytest.approx(float(np.std(draws, ddof=1)), rel=0.25)


def test_combination_ignores_series_whose_weight_is_zero():
    keep = _panel(seed=6, n=2)
    junk = [x * 40.0 for x in _panel(seed=7, n=2)]
    d0, s0, _ = inf.sharpe_linear_combination(keep, [-1.0, 1.0], periods_per_year=PPY)
    d1, s1, _ = inf.sharpe_linear_combination(
        keep + junk, [-1.0, 1.0, 0.0, 0.0], periods_per_year=PPY)
    assert d1 == pytest.approx(d0, rel=1e-10)
    assert s1 == pytest.approx(s0, rel=1e-10)


def test_misaligned_series_raise_rather_than_silently_truncate():
    a, b = _panel(seed=8, n=2)
    with pytest.raises(ValueError, match="common date index"):
        inf.sharpe_linear_combination([a, b[:-5]], [-1.0, 1.0], periods_per_year=PPY)


# ---------------------------------------------------------------------------
# contrast_shift_test
# ---------------------------------------------------------------------------
def _shift_inputs(seed: int, bump: float = 0.0):
    """Two 'schedules' over three arms, the second optionally moving one arm."""
    arms_a = _panel(seed=seed, n=3)
    arms_b = [x.copy() for x in arms_a]
    rng = np.random.default_rng(seed + 100)
    arms_b = [x + rng.normal(0.0, 0.002, T) for x in arms_b]
    arms_b[1] = arms_b[1] + bump          # move the middle arm only
    return arms_a, arms_b


def test_shift_of_an_unmoved_split_is_not_separable_from_zero():
    a, b = _shift_inputs(seed=9)
    r = inf.contrast_shift_test(a, b, [1.0, -2.0, 1.0], n_boot=400, seed=3,
                                periods_per_year=PPY)
    assert r["n_obs"] == T
    assert abs(r["t"]) < 2.0
    assert r["ci_low"] < 0.0 < r["ci_high"]
    assert r["p_studentised"] > 0.10


def test_shift_detects_a_split_that_actually_moves():
    a, b = _shift_inputs(seed=10, bump=0.010)
    r = inf.contrast_shift_test(a, b, [1.0, -2.0, 1.0], n_boot=400, seed=4,
                                periods_per_year=PPY)
    # The middle arm carries weight -2, so lifting it drives the statistic down.
    assert r["shift"] < 0.0
    assert abs(r["t"]) > 2.0
    assert r["p_studentised"] < 0.05


def test_shift_is_antisymmetric_in_its_two_regimes():
    a, b = _shift_inputs(seed=12, bump=0.004)
    w = [1.0, -2.0, 1.0]
    fwd = inf.contrast_shift_test(a, b, w, n_boot=200, seed=5, periods_per_year=PPY)
    rev = inf.contrast_shift_test(b, a, w, n_boot=200, seed=5, periods_per_year=PPY)
    assert rev["shift"] == pytest.approx(-fwd["shift"], rel=1e-10)
    assert rev["se"] == pytest.approx(fwd["se"], rel=1e-10)


def test_shift_returns_empty_on_too_short_a_sample():
    a = _panel(seed=13, n=3, t=12)
    b = _panel(seed=14, n=3, t=12)
    assert inf.contrast_shift_test(a, b, [1.0, -2.0, 1.0], n_boot=50) == {}

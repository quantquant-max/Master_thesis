"""Rolling market beta must be a matched-sample estimator.

`beta_mkt_63/252` divided a pandas rolling covariance -- which pairs off the
days both series are observed -- by the market's variance over EVERY day in the
window. Numerator and denominator were measured on different samples, so any
name with a gap inside the window (halt, suspension, late listing, the final
window of a security that stops trading) carried a beta scaled by roughly the
ratio of the two sample sizes, in either direction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import _selected_market_beta

WINDOW = 63
T = 300


def _setup(missing: int, beta_true: float = 1.0, seed: int = 1):
    dates = pd.bdate_range("2020-01-01", periods=T)
    rng = np.random.default_rng(0)
    market = pd.Series(rng.normal(0.0, 0.01, T), index=dates)
    r = np.random.default_rng(seed)
    asset = pd.Series(beta_true * market.to_numpy() + r.normal(0.0, 0.002, T), index=dates)
    if missing:
        window_rows = T - WINDOW + np.arange(WINDOW)
        asset.iloc[r.choice(window_rows, size=missing, replace=False)] = np.nan
    return asset, market, dates


def _beta(asset, market, dates):
    specs = [(T - 1, np.array([0]), pd.MultiIndex.from_tuples([(dates[-1], 1)]))]
    return float(_selected_market_beta(pd.DataFrame({0: asset}), market, specs, WINDOW, 20).iloc[0])


def _reference(asset, market):
    """OLS slope on the jointly observed days -- the definition of beta."""
    a = asset.iloc[T - WINDOW:].to_numpy()
    m = market.iloc[T - WINDOW:].to_numpy()
    ok = np.isfinite(a) & np.isfinite(m)
    return float(np.cov(a[ok], m[ok], ddof=1)[0, 1] / np.var(m[ok], ddof=1))


def _old_estimator(asset, market):
    """The previous implementation, kept to prove the test discriminates."""
    frame = pd.DataFrame({0: asset})
    var = market.rolling(WINDOW, min_periods=20).var()
    return float(frame.rolling(WINDOW, min_periods=20).cov(market).divide(var, axis=0).iloc[-1, 0])


@pytest.mark.parametrize("missing", [0, 6, 19, 30, 38])
def test_beta_matches_the_matched_sample_ols_slope(missing):
    asset, market, dates = _setup(missing)
    assert _beta(asset, market, dates) == pytest.approx(_reference(asset, market), abs=2e-3)


def test_a_complete_history_is_unchanged_by_the_correction():
    """Names with no gaps -- the bulk of the universe -- must not move."""
    asset, market, dates = _setup(0)
    assert _beta(asset, market, dates) == pytest.approx(_old_estimator(asset, market), abs=1e-5)


def test_the_old_estimator_was_biased_when_days_are_missing():
    """Pins the defect: a gap made the old beta diverge from the true slope."""
    asset, market, dates = _setup(30)
    ref = _reference(asset, market)
    assert abs(_old_estimator(asset, market) - ref) > 0.15, (
        "if this no longer holds the fixture stopped exercising the bug"
    )
    assert abs(_beta(asset, market, dates) - ref) < 2e-3


def test_a_name_below_the_observation_floor_yields_nan():
    asset, market, dates = _setup(0)
    asset.iloc[T - WINDOW:] = np.nan
    asset.iloc[-3:] = 0.01
    assert np.isnan(_beta(asset, market, dates))


def test_a_constant_market_window_yields_nan_not_a_division_blowup():
    dates = pd.bdate_range("2020-01-01", periods=T)
    market = pd.Series(0.0, index=dates)
    asset = pd.Series(np.random.default_rng(3).normal(0, 0.01, T), index=dates)
    assert np.isnan(_beta(asset, market, dates))

"""The thesis treatment transforms, including the scale-placebo mode.

`centered_scaled` must be exactly the centred percentile encoding times the
analytic constant sqrt(12): same shape (a strictly increasing function of the
same within-date rank), unit scale. That identity is what makes the placebo
arm a pure scale control.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.rank_transforms import CENTERED_SCALE, transform_by_date


def _panel_series(n_dates: int = 4, n_names: int = 401, seed: int = 7) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-29", periods=n_dates, freq="BME")
    idx = pd.MultiIndex.from_product([dates, range(n_names)],
                                     names=["rebalance_date", "permno"])
    return pd.Series(rng.normal(size=len(idx)), index=idx, name="x")


def test_centered_scale_is_sqrt_12() -> None:
    assert CENTERED_SCALE == pytest.approx(np.sqrt(12.0))


def test_centered_scaled_is_exactly_centered_times_sqrt12() -> None:
    s = _panel_series()
    centered = transform_by_date(s, "centered01")
    scaled = transform_by_date(s, "centered_scaled")
    np.testing.assert_allclose(
        scaled.to_numpy(),
        (centered.to_numpy().astype(np.float32) * np.float32(np.sqrt(12.0))),
        rtol=0, atol=1e-7,
    )


def test_centered_scaled_has_unit_scale_and_pct_shape() -> None:
    s = _panel_series(n_names=1001)
    scaled = transform_by_date(s, "centered_scaled")
    for _, group in scaled.groupby(level="rebalance_date"):
        # Population sd of a uniform on [-0.5, 0.5] is 1/sqrt(12); after the
        # sqrt(12) blow-up the per-date sd sits at 1 (finite-n correction is
        # O(1/n)).
        assert float(group.std(ddof=0)) == pytest.approx(1.0, abs=0.01)
        # Shape is uniform, not Gaussian: the extreme value of a scaled
        # uniform is bounded by sqrt(12)/2 ~ 1.73, far below the ~3.1 reach
        # of the normal score at n=1000.
        assert float(group.abs().max()) < np.sqrt(12.0) / 2 + 1e-6
        assert float(group.mean()) == pytest.approx(0.0, abs=1e-6)


def test_centered_scaled_is_monotone_in_the_raw_value() -> None:
    s = _panel_series(n_dates=1, n_names=250)
    scaled = transform_by_date(s, "centered_scaled")
    order = np.argsort(s.to_numpy())
    assert bool(np.all(np.diff(scaled.to_numpy()[order]) >= 0))


def test_normal_score_matches_inverse_normal_of_uniform_ranks() -> None:
    s = _panel_series(n_dates=1, n_names=200)
    uniform = transform_by_date(s, "uniform01")
    ns = transform_by_date(s, "normal_score")
    np.testing.assert_allclose(
        ns.to_numpy(),
        norm.ppf(np.clip(uniform.to_numpy(), 1e-6, 1 - 1e-6)).astype(np.float32),
        rtol=0, atol=2e-6,
    )


def test_all_modes_share_the_same_within_date_rank_order() -> None:
    s = _panel_series(n_dates=2, n_names=150)
    frames = {mode: transform_by_date(s, mode)
              for mode in ("uniform01", "centered01", "gaussian",
                           "normal_score", "centered_scaled")}
    base = frames["uniform01"].groupby(level="rebalance_date").rank(method="average")
    for mode, values in frames.items():
        ranks = values.groupby(level="rebalance_date").rank(method="average")
        pd.testing.assert_series_equal(ranks, base, check_names=False)


def test_unknown_mode_raises() -> None:
    s = _panel_series(n_dates=1, n_names=50)
    with pytest.raises(ValueError):
        transform_by_date(s, "winsorized_normal")

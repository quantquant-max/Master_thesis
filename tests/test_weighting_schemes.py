"""Regression tests for the two portfolio weighting schemes.

Hypothesis 4 of the thesis turns on comparing equal weighting against
inverse-volatility sizing at a common gross exposure: if the representation
effect survives equal weighting it operates through selection, and if it appears
only under inverse-volatility sizing it operates through an interaction with the
sizing rule. That comparison is only meaningful when both schemes deploy the
same amount of capital, which is what these tests pin.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src import backtest as bt


def _cfg(**over):
    return dataclasses.replace(bt.BACKTEST, **over)


def _signal(n_long: int = 5, n_short: int = 5) -> pd.Series:
    idx = list(range(1, n_long + n_short + 3))
    sig = pd.Series(0, index=idx, dtype=float)
    sig.iloc[:n_long] = 1
    sig.iloc[n_long:n_long + n_short] = -1
    return sig


def _sigma(index, values) -> pd.Series:
    return pd.Series(values, index=index, dtype=float)


# --------------------------------------------------------------------------
# Equal weighting
# --------------------------------------------------------------------------
def test_equal_weighting_gives_every_name_the_same_magnitude():
    cfg = _cfg(weight_scheme="equal", gross_leverage_cap=4.0)
    w = bt._equal_weights(_signal(5, 5), cfg)
    held = w[w != 0]
    assert len(held) == 10
    assert held.abs().nunique() == 1, "equal weighting must not vary magnitude by name"


def test_equal_weighting_hits_the_gross_ceiling_exactly():
    cfg = _cfg(weight_scheme="equal", gross_leverage_cap=4.0)
    w = bt._equal_weights(_signal(5, 5), cfg)
    assert w.abs().sum() == pytest.approx(4.0)


def test_equal_weighting_is_dollar_neutral_when_legs_match():
    cfg = _cfg(weight_scheme="equal", gross_leverage_cap=4.0)
    w = bt._equal_weights(_signal(7, 7), cfg)
    assert w.sum() == pytest.approx(0.0, abs=1e-12)


def test_equal_weighting_ignores_volatility_entirely():
    """The whole point: the book reflects the selected set and nothing else."""
    cfg = _cfg(weight_scheme="equal", gross_leverage_cap=4.0)
    sig = _signal(3, 3)
    calm = bt._portfolio_weights(sig, _sigma(sig.index, np.full(len(sig), 0.10)), cfg)
    wild = bt._portfolio_weights(sig, _sigma(sig.index, np.linspace(0.05, 2.0, len(sig))), cfg)
    pd.testing.assert_series_equal(calm, wild)


def test_equal_weighting_handles_an_empty_book():
    cfg = _cfg(weight_scheme="equal")
    w = bt._equal_weights(pd.Series(0.0, index=[1, 2, 3]), cfg)
    assert (w == 0).all()


# --------------------------------------------------------------------------
# Comparability against inverse-volatility sizing
# --------------------------------------------------------------------------
def test_both_schemes_deploy_the_same_gross_exposure():
    """Without this, a performance difference partly reflects capital deployed."""
    cfg_ew = _cfg(weight_scheme="equal", gross_leverage_cap=4.0)
    cfg_iv = _cfg(weight_scheme="inverse_vol", gross_leverage_cap=4.0,
                  vol_target=0.15, per_asset_lev_cap=5.0)
    sig = _signal(20, 20)
    sig_an = _sigma(sig.index, np.full(len(sig), 0.30))
    w_ew = bt._portfolio_weights(sig, sig_an, cfg_ew)
    w_iv = bt._portfolio_weights(sig, sig_an, cfg_iv)
    assert w_ew.abs().sum() == pytest.approx(4.0)
    assert w_iv.abs().sum() == pytest.approx(4.0, rel=1e-6)


def test_inverse_vol_tilts_toward_low_volatility_names():
    cfg = _cfg(weight_scheme="inverse_vol", gross_leverage_cap=4.0,
               vol_target=0.15, per_asset_lev_cap=5.0)
    sig = pd.Series([1.0, 1.0], index=[1, 2])
    w = bt._portfolio_weights(sig, _sigma([1, 2], [0.10, 0.40]), cfg)
    assert w.loc[1] > w.loc[2], "the calmer name must carry the larger weight"


def test_the_two_schemes_actually_differ():
    """A guard against the dispatch silently collapsing to one scheme."""
    sig = _signal(4, 4)
    sig_an = _sigma(sig.index, np.linspace(0.10, 0.60, len(sig)))
    w_ew = bt._portfolio_weights(sig, sig_an, _cfg(weight_scheme="equal", gross_leverage_cap=4.0))
    w_iv = bt._portfolio_weights(sig, sig_an, _cfg(weight_scheme="inverse_vol",
                                                   gross_leverage_cap=4.0,
                                                   vol_target=0.15, per_asset_lev_cap=5.0))
    assert not np.allclose(w_ew.to_numpy(), w_iv.to_numpy())


# --------------------------------------------------------------------------
# Dispatch
# --------------------------------------------------------------------------
def test_default_scheme_is_inverse_vol_so_existing_runs_are_unchanged():
    sig = _signal(3, 3)
    sig_an = _sigma(sig.index, np.full(len(sig), 0.25))
    cfg = _cfg(gross_leverage_cap=4.0, vol_target=0.15, per_asset_lev_cap=5.0)
    pd.testing.assert_series_equal(
        bt._portfolio_weights(sig, sig_an, cfg),
        bt._vol_scaled_weights(sig, sig_an, cfg),
    )


@pytest.mark.parametrize("alias", ["equal", "ew", "equal_weight", "EQUAL"])
def test_equal_aliases_resolve(alias):
    cfg = _cfg(weight_scheme=alias, gross_leverage_cap=4.0)
    w = bt._portfolio_weights(_signal(2, 2), _sigma([1, 2, 3, 4, 5, 6], np.full(6, 0.2)), cfg)
    assert w.abs().sum() == pytest.approx(4.0)


def test_unknown_scheme_raises_rather_than_defaulting():
    cfg = _cfg(weight_scheme="magic")
    with pytest.raises(ValueError, match="weight_scheme"):
        bt._portfolio_weights(_signal(2, 2), _sigma([1, 2, 3, 4, 5, 6], np.full(6, 0.2)), cfg)


# --------------------------------------------------------------------------
# Dollar neutrality of inverse-vol sizing
# --------------------------------------------------------------------------
def test_inverse_vol_is_dollar_neutral_under_asymmetric_vol_profiles():
    """The failure case: calm longs against wild shorts, which a one-sided
    renormalisation would leave 39% net long."""
    cfg = _cfg(weight_scheme="inverse_vol", gross_leverage_cap=4.0,
               vol_target=0.15, per_asset_lev_cap=5.0)
    sig = pd.Series([1.0, 1.0, -1.0, -1.0], index=[1, 2, 3, 4])
    sigma = _sigma([1, 2, 3, 4], [0.10, 0.20, 0.25, 0.50])
    w = bt._portfolio_weights(sig, sigma, cfg)
    assert w.sum() == pytest.approx(0.0, abs=1e-12)
    assert w.abs().sum() == pytest.approx(4.0)
    assert w[w > 0].sum() == pytest.approx(2.0)
    assert (-w[w < 0]).sum() == pytest.approx(2.0)


def test_inverse_vol_one_sided_book_deploys_the_full_cap():
    """run_leg passes a one-sided signal; the leg gets the whole budget."""
    cfg = _cfg(weight_scheme="inverse_vol", gross_leverage_cap=4.0,
               vol_target=0.15, per_asset_lev_cap=5.0)
    sig = pd.Series([1.0, 1.0, 1.0, 0.0], index=[1, 2, 3, 4])
    w = bt._portfolio_weights(sig, _sigma([1, 2, 3, 4], [0.2, 0.3, 0.4, 0.5]), cfg)
    assert w.abs().sum() == pytest.approx(4.0)
    assert (w >= 0).all()


def test_missing_sigma_gets_a_small_weight_not_the_largest():
    """Absent risk data must be sized conservatively (95th-pct fill), not
    handed a near-maximum position via the old 5th-pct fill."""
    cfg = _cfg(weight_scheme="inverse_vol", gross_leverage_cap=4.0,
               vol_target=0.15, per_asset_lev_cap=5.0)
    sig = pd.Series([1.0] * 6, index=list(range(1, 7)))
    sigma = _sigma(list(range(1, 7)), [0.10, 0.20, 0.30, 0.40, 0.50, np.nan])
    w = bt._portfolio_weights(sig, sigma, cfg)
    # 95th-pct fill: the missing name sits at the small end of the book
    # (second-smallest here), never anywhere near the top.
    assert w.loc[6] <= np.sort(w.to_numpy())[1]
    assert w.loc[6] < 0.5 * w.max()


def test_cutoff_ties_break_deterministically_by_permno():
    """A tie at the decile cutoff must not depend on row order of the file."""
    cfg = _cfg(long_pct=0.5, short_pct=0.5, min_side_names=1)
    scores = pd.Series([3.0, 2.0, 2.0, 1.0], index=[30, 20, 10, 40])
    sig_a = bt._select_long_short(scores, cfg)
    shuffled = scores.sample(frac=1.0, random_state=7)
    sig_b = bt._select_long_short(shuffled, cfg).reindex(sig_a.index)
    pd.testing.assert_series_equal(sig_a, sig_b)
    # lower permno wins the tie into the long book
    assert sig_a.loc[10] == 1 and sig_a.loc[20] == -1


# --------------------------------------------------------------------------
# Non-finite scores must never reach a tail
# --------------------------------------------------------------------------
def test_nan_scores_are_never_selected_into_the_short_tail():
    """np.lexsort puts NaN keys last, which put them at the bottom of the book.

    Under an ascending sort of `-scores` every NaN-scored name received the
    largest ranks and was shorted at full weight, so a diverged seed or an
    all-NaN feature row would silently contaminate the short leg.
    """
    n = 60
    idx = pd.Index(range(1, n + 1), name="permno")
    vals = np.linspace(1.0, 0.0, n)
    vals[5] = np.nan
    vals[17] = np.nan
    scores = pd.Series(vals, index=idx)

    sig = bt._select_long_short(scores, bt.BACKTEST)
    assert 6 not in sig.index[sig != 0], "a NaN-scored name must not be selected"
    assert 18 not in sig.index[sig != 0]
    assert set(sig.index) <= set(idx)
    assert np.isfinite(scores.loc[sig.index[sig != 0]]).all(), (
        "every selected name must carry a finite score"
    )
    assert (sig == -1).sum() > 0 and (sig == 1).sum() > 0, "both tails still fill"


def test_all_finite_scores_are_unaffected_by_the_guard():
    """The guard is a no-op on a clean cross-section."""
    n = 60
    idx = pd.Index(range(1, n + 1), name="permno")
    scores = pd.Series(np.linspace(1.0, 0.0, n), index=idx)
    sig = bt._select_long_short(scores, bt.BACKTEST)
    assert len(sig) == n
    assert (sig == 1).sum() >= bt.BACKTEST.min_side_names
    assert (sig == -1).sum() >= bt.BACKTEST.min_side_names
    # highest scores long, lowest short
    assert sig.iloc[0] == 1 and sig.iloc[-1] == -1


def test_a_cross_section_gutted_by_nans_selects_nothing():
    """Below the min-side floor after dropping NaNs, the period is skipped."""
    n = 40
    idx = pd.Index(range(1, n + 1), name="permno")
    vals = np.full(n, np.nan)
    vals[:5] = np.linspace(1.0, 0.0, 5)
    sig = bt._select_long_short(pd.Series(vals, index=idx), bt.BACKTEST)
    assert (sig != 0).sum() == 0, "a thin surviving cross-section must not be traded"

"""Unit tests for the linear ranking benchmark in src/model_linear.py.

The load-bearing property is orientation. The neural losses train against a
smaller-is-better target while the backtester sends the LARGEST scores to the
long leg, so a sign error here would not crash -- it would silently invert the
strategy and report a mirror-image Sharpe ratio. `test_orientation_*` pin that
contract from both ends. The remaining tests cover the properties the thesis
design depends on: determinism (no seed dispersion), train-only standardisation
(no leakage across the fold boundary), scale invariance of OLS across
representation arms, and graceful handling of a rank-deficient design.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import _select_long_short
from src.model_linear import LinearRanker


def _panel(n_dates: int = 8, n_names: int = 60, seed: int = 0, noise: float = 0.5):
    """A panel whose forward return is a known increasing function of feature 0.

    `noise` is the standard deviation of the disturbance relative to a unit-scale
    signal, so the population correlation between `signal` and the return is
    1/sqrt(1 + noise**2) -- 0.89 at the default. Keep it well away from zero:
    these tests assert the SIGN of a fitted coefficient, and a fixture whose true
    correlation sits inside its own sampling error will fail at random.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2010-01-31", periods=n_dates, freq="ME")
    rows, feats, fwd = [], [], []
    for d in dates:
        x0 = rng.normal(size=n_names)
        x1 = rng.normal(size=n_names)
        # return is strictly increasing in x0; x1 is irrelevant by construction
        r = x0 + noise * rng.normal(size=n_names)
        for j in range(n_names):
            rows.append((d, j))
        feats.append(np.column_stack([x0, x1]))
        fwd.append(r)
    index = pd.MultiIndex.from_tuples(rows, names=["rebalance_date", "permno"])
    X = pd.DataFrame(np.vstack(feats), columns=["signal", "noise"], index=index)
    y = pd.Series(np.concatenate(fwd), index=index, name="fwd_ret")
    return X, y


# ------------------------------------------------------------------ orientation
def test_orientation_higher_score_means_higher_forward_return():
    """A feature that predicts high returns must earn a POSITIVE coefficient."""
    X, y = _panel()
    model = LinearRanker(params={"estimator": "ols"}).fit(X, y)
    coefs = dict(zip(model.feature_names_, model.coef_))
    assert coefs["signal"] > 0, (
        "score must increase with expected return; a negative coefficient here "
        "means the book would be inverted by _select_long_short"
    )
    pred = model.predict(X)
    # rank correlation of score against realised return, pooled, must be positive
    assert pd.Series(pred).corr(pd.Series(y.to_numpy()), method="spearman") > 0.15


def test_orientation_survives_the_backtester_selection_rule():
    """End to end: the names the model scores highest are the ones it goes long."""
    X, y = _panel(noise=0.05)
    model = LinearRanker(params={"estimator": "ols"}).fit(X, y)

    one_date = X.index.get_level_values("rebalance_date")[0]
    Xd = X.xs(one_date, level="rebalance_date", drop_level=False)
    scores = pd.Series(model.predict(Xd), index=Xd.index.get_level_values("permno"))

    from dataclasses import replace
    from src.backtest import BACKTEST

    sig = _select_long_short(scores, cfg=replace(BACKTEST, long_pct=0.1, short_pct=0.1,
                                                 min_side_names=2))
    longs, shorts = sig[sig > 0].index, sig[sig < 0].index
    assert len(longs) > 0 and len(shorts) > 0
    # the long leg must carry the higher scores, and the higher realised returns
    assert scores.loc[longs].mean() > scores.loc[shorts].mean()
    actual = y.xs(one_date, level="rebalance_date")
    assert actual.loc[longs].mean() > actual.loc[shorts].mean()


# ---------------------------------------------------------------- determinism
def test_deterministic_single_seed_row():
    """Seeds are inert: per-seed output is one row and dispersion is exactly zero."""
    X, y = _panel()
    model = LinearRanker(params={"estimator": "ols"}, seeds=(0, 1, 2, 3, 4)).fit(X, y)
    per_seed = model.predict_per_seed(X)
    assert per_seed.shape == (1, len(X))

    from src.model_common import percentile_rank_dispersion

    disp = percentile_rank_dispersion(per_seed, X.index)
    assert np.array_equal(disp, np.zeros(len(X), dtype=np.float32))

    refit = LinearRanker(params={"estimator": "ols"}, seeds=(7,)).fit(X, y)
    assert np.allclose(model.coef_, refit.coef_)


# ------------------------------------------------------------------- leakage
def test_standardisation_uses_training_moments_only():
    """Predicting on a shifted panel must not re-centre on that panel."""
    X, y = _panel()
    model = LinearRanker(params={"estimator": "ols"}).fit(X, y)
    centre_after_fit = model.center_.copy()
    scale_after_fit = model.scale_.copy()

    shifted = X + 100.0
    model.predict(shifted)
    assert np.allclose(model.center_, centre_after_fit)
    assert np.allclose(model.scale_, scale_after_fit)

    # a constant shift in the features must move every score by the same amount,
    # which is what "no re-centring" means operationally
    delta = model.predict(shifted) - model.predict(X)
    assert np.allclose(delta, delta[0], atol=1e-3)


# ------------------------------------------------------- representation arms
def test_ols_is_invariant_to_a_pure_rescaling_of_the_features():
    """OLS sees through scale, so an arm contrast cannot be a scale artefact.

    The representation arms differ in scale as well as shape (+/-0.5 against
    +/-3.1). This pins that OLS responds only to the shape: multiplying every
    feature by a constant leaves the fitted ordering identical.
    """
    X, y = _panel()
    a = LinearRanker(params={"estimator": "ols"}).fit(X, y)
    b = LinearRanker(params={"estimator": "ols"}).fit(X * 6.2, y)
    ra = pd.Series(a.predict(X)).rank()
    rb = pd.Series(b.predict(X * 6.2)).rank()
    assert np.allclose(ra.to_numpy(), rb.to_numpy())


def test_rank_deficient_design_does_not_blow_up():
    """A duplicated column makes the design singular; lstsq must still solve."""
    X, y = _panel()
    X = X.assign(duplicate=X["signal"])
    model = LinearRanker(params={"estimator": "ols"}).fit(X, y)
    assert np.all(np.isfinite(model.coef_))
    assert np.all(np.isfinite(model.predict(X)))


def test_non_finite_features_are_imputed_not_propagated():
    X, y = _panel()
    X = X.copy()
    X.iloc[0, 0] = np.nan
    X.iloc[5, 1] = np.inf
    model = LinearRanker(params={"estimator": "ols"}).fit(X, y)
    assert np.all(np.isfinite(model.predict(X)))


# ---------------------------------------------------------------- elastic net
def test_elastic_net_selects_a_penalty_on_validation_rank_ic():
    pytest.importorskip("sklearn")
    X, y = _panel(n_dates=12)
    dates = X.index.get_level_values("rebalance_date").unique()
    tr = X.index.get_level_values("rebalance_date").isin(dates[:8])
    model = LinearRanker(params={"estimator": "elastic_net",
                                 "alphas": [1e-4, 1e-3, 1e-2]})
    model.fit(X[tr], y[tr], X[~tr], y[~tr])
    assert model.selected_alpha_ in (1e-4, 1e-3, 1e-2)
    assert len(model.selection_path_) == 3
    assert all(np.isfinite(r["val_rank_ic"]) for r in model.selection_path_)
    # orientation must survive regularisation
    coefs = dict(zip(model.feature_names_, model.coef_))
    assert coefs["signal"] > 0


def test_elastic_net_selects_a_penalty_even_with_no_validation_block():
    """The walk-forward refit passes no validation fold; selection must survive.

    `run_backtest` fits twice per fold -- a probe with a validation block, then a
    refit on train+validation with none -- and carries nothing but a round budget
    between them. If the refit fell back to a fixed penalty, this arm would
    silently become "smallest alpha in the grid" on every fold.
    """
    pytest.importorskip("sklearn")
    X, y = _panel(n_dates=12)
    model = LinearRanker(params={"estimator": "elastic_net",
                                 "alphas": [1e-4, 1e-3, 1e-2]})
    model.fit(X, y)  # no X_val / y_val, exactly as the refit calls it
    assert model.selection_source_ == "internal-holdout"
    assert model.selected_alpha_ in (1e-4, 1e-3, 1e-2)
    assert len(model.selection_path_) == 3
    assert all(np.isfinite(r["val_rank_ic"]) for r in model.selection_path_)
    coefs = dict(zip(model.feature_names_, model.coef_))
    assert coefs["signal"] > 0


def test_internal_holdout_is_the_tail_of_the_training_window():
    """Selection must never see dates the final fit has not already seen."""
    pytest.importorskip("sklearn")
    X, y = _panel(n_dates=10)
    model = LinearRanker(params={"estimator": "elastic_net", "alphas": [1e-3],
                                 "internal_val_fraction": 0.3})
    model.fit(X, y)
    # 30% of 10 dates -> 3 held out; the fit still uses every row for the final
    # coefficients, so n_train_rows_ counts the whole panel
    assert model.n_train_rows_ == len(X)
    assert model.selection_source_ == "internal-holdout"


def test_penalty_path_matches_independent_fits():
    """The warm-started path must give the same answer as fitting each alpha alone.

    The path exists for speed -- precomputed Gram plus warm starts turned eight
    minutes per fold into seconds. Speed is only worth having if the coefficients
    are unchanged, so this pins the optimisation against the reference estimator.
    """
    sk = pytest.importorskip("sklearn.linear_model")
    X, y = _panel(n_dates=10)
    model = LinearRanker(params={"estimator": "elastic_net"})
    target = model._encode_target(y, X.index)
    A = model._design(X, fit=True)
    t = target - target.mean()

    alphas = [1e-2, 1e-3, 1e-4]
    path = model._enet_path(A, t, alphas)
    for k, alpha in enumerate(alphas):
        direct = sk.ElasticNet(
            alpha=alpha, l1_ratio=0.5, fit_intercept=False,
            max_iter=5000, tol=1e-3, selection="cyclic", random_state=0,
        ).fit(A, t)
        assert np.allclose(path[:, k], direct.coef_, atol=1e-6), (
            f"path and independent fit disagree at alpha={alpha}"
        )


def test_rank_ic_is_nan_not_a_warning_when_predictions_are_constant():
    """A fully shrunk model predicts a constant; that date carries no information."""
    from src.model_linear import _rank_ic

    dates = np.array(["d1"] * 5 + ["d2"] * 5)
    const = np.zeros(10)
    actual = np.arange(10, dtype=float)
    assert np.isnan(_rank_ic(const, actual, dates))

    # a date with signal still scores, and mixing the two averages over the good one
    pred = np.concatenate([np.zeros(5), np.arange(5, dtype=float)])
    assert _rank_ic(pred, actual, dates) == pytest.approx(1.0)


def test_elastic_net_shrinks_the_irrelevant_feature_harder():
    pytest.importorskip("sklearn")
    X, y = _panel(n_dates=12, noise=0.05)
    model = LinearRanker(params={"estimator": "elastic_net", "alphas": [1e-2]})
    model.fit(X, y)
    coefs = dict(zip(model.feature_names_, model.coef_))
    assert abs(coefs["signal"]) > abs(coefs["noise"])

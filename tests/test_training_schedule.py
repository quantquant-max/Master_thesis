"""Training-schedule semantics: fixed budget, one-SE selection, factory dispatch.

The fixed schedule is the primary protocol: exactly `max_epochs` epochs, final
weights, nothing selected. The convergence-matched robustness spec relies on
the one-SE rule to keep validation noise from picking near-untrained models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.model_mlp import LambdaRankICMLPRanker, one_se_epoch


# ---------------------------------------------------------------------------
# one_se_epoch (pure function)
# ---------------------------------------------------------------------------

def test_one_se_picks_longest_epoch_within_band() -> None:
    # Best mean at epoch 1 (0.10, se 0.05); epochs 2 and 4 lie within
    # 0.10 + 0.05 = 0.15, epoch 3 does not. Longest eligible epoch wins.
    means = [0.30, 0.10, 0.14, 0.20, 0.15]
    ses = [0.05, 0.05, 0.05, 0.05, 0.05]
    assert one_se_epoch(means, ses) == 4


def test_one_se_reduces_to_argmin_when_se_is_zero() -> None:
    means = [0.30, 0.10, 0.14, 0.20, 0.15]
    ses = [0.0, 0.0, 0.0, 0.0, 0.0]
    assert one_se_epoch(means, ses) == 1


def test_one_se_guards_against_early_noise_peak() -> None:
    # A noisy curve whose argmin lands on epoch 0 but whose later epochs are
    # statistically indistinguishable: the rule must NOT deploy epoch 0.
    means = [0.100, 0.104, 0.101, 0.103, 0.102]
    ses = [0.02] * 5
    assert one_se_epoch(means, ses) == 4


def test_one_se_handles_nan_se() -> None:
    # A single-query validation window yields no SE; the band collapses to the
    # minimum itself.
    assert one_se_epoch([0.3, 0.1, 0.2], [float("nan")] * 3) == 1


def test_one_se_empty_curve() -> None:
    assert one_se_epoch([], []) == 0


# ---------------------------------------------------------------------------
# Fit semantics
# ---------------------------------------------------------------------------

def _toy_panel(n_dates: int, n_names: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-31", periods=n_dates, freq="BME")
    idx = pd.MultiIndex.from_product([dates, range(n_names)],
                                     names=["rebalance_date", "permno"])
    X = pd.DataFrame(rng.normal(size=(len(idx), 4)).astype(np.float32),
                     index=idx, columns=[f"f{i}" for i in range(4)])
    y = pd.Series(0.5 * X["f0"].to_numpy() + 0.1 * rng.normal(size=len(idx)),
                  index=idx, name="fwd_ret").astype(np.float32)
    return X, y


def _ranker(max_epochs: int, patience: int = 3) -> LambdaRankICMLPRanker:
    return LambdaRankICMLPRanker(
        config={"hidden_dims": (8,), "loss": "ranknet_pairwise",
                "batch_queries": 2, "learning_rate": 1e-3,
                "lr_scheduler": "none", "target_rank_mode": "gaussian"},
        max_epochs=max_epochs,
        early_stopping_rounds=patience,
        seeds=(0,),
    )


def test_fixed_fit_trains_exactly_max_epochs_and_keeps_final_weights() -> None:
    X, y = _toy_panel(6, 30)
    ranker = _ranker(max_epochs=3)
    ranker.fit(X, y)  # no validation set -> fixed schedule
    # The budget is the rule: the recorded iteration is the final epoch, not a
    # checkpointed best-training-metric epoch.
    assert ranker.best_iters_ == [2]
    assert ranker.best_iters_one_se_ == [2]


def test_fixed_fit_epochs_scale_with_budget() -> None:
    X, y = _toy_panel(6, 30)
    a = _ranker(max_epochs=1)
    a.fit(X, y)
    b = _ranker(max_epochs=4)
    b.fit(X, y)
    assert a.best_iters_ == [0]
    assert b.best_iters_ == [3]
    # More training must change the deployed function (checkpoint reversion to
    # a shared early epoch would make these identical).
    pa = a.predict_per_seed(X)
    pb = b.predict_per_seed(X)
    assert not np.allclose(pa, pb)


def test_probe_fit_records_validation_curve_and_one_se() -> None:
    X, y = _toy_panel(10, 30)
    dates = X.index.get_level_values("rebalance_date").unique()
    tr = X.index.get_level_values("rebalance_date") <= dates[6]
    ranker = _ranker(max_epochs=6, patience=6)
    ranker.fit(X[tr], y[tr], X[~tr], y[~tr])
    assert len(ranker.best_iters_) == 1
    assert len(ranker.best_iters_one_se_) == 1
    # The one-SE epoch trains at least as long as the argmin epoch.
    assert ranker.best_iteration_one_se >= ranker.best_iteration


def test_fixed_fit_is_deterministic() -> None:
    X, y = _toy_panel(6, 30)
    a = _ranker(max_epochs=2)
    a.fit(X, y)
    b = _ranker(max_epochs=2)
    b.fit(X, y)
    assert np.allclose(a.predict_per_seed(X), b.predict_per_seed(X))


# ---------------------------------------------------------------------------
# Factory dispatch
# ---------------------------------------------------------------------------

def test_factory_training_schedule_dispatch() -> None:
    from dataclasses import replace

    from src import config as cfg_mod
    from src import model_factory

    original = cfg_mod.MODEL
    try:
        cfg_mod.MODEL = replace(original, kind="mlp_lambdarank_ic",
                                mlp={**original.mlp, "training_schedule": "fixed",
                                     "fixed_epochs": 10})
        model_factory.MODEL = cfg_mod.MODEL
        assert model_factory.training_schedule() == "fixed"
        assert model_factory.fixed_training_rounds() == 10

        cfg_mod.MODEL = replace(original, kind="mlp_lambdarank_ic",
                                mlp={**original.mlp,
                                     "training_schedule": "convergence_matched"})
        model_factory.MODEL = cfg_mod.MODEL
        assert model_factory.training_schedule() == "convergence_matched"

        cfg_mod.MODEL = replace(original, kind="mlp_lambdarank_ic",
                                mlp={**original.mlp, "training_schedule": "typo"})
        model_factory.MODEL = cfg_mod.MODEL
        with pytest.raises(ValueError):
            model_factory.training_schedule()

        # Non-MLP families keep the probe mechanics.
        cfg_mod.MODEL = replace(original, kind="xgboost")
        model_factory.MODEL = cfg_mod.MODEL
        assert model_factory.training_schedule() == "probe"
    finally:
        cfg_mod.MODEL = original
        model_factory.MODEL = original

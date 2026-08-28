"""Closed-form checks for the ranking losses beyond direction tests.

LambdaRankIC already has deep math tests (bound, unbiasedness, invariance in
test_lambdarank_ic_loss.py); these pin the other objectives to their formulas
so a silent regression cannot survive as "still trains, numbers moved".
Convention throughout: target_ranks are SMALLER for BETTER names.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.stats import pearsonr, spearmanr

from src.model_neural_common import (
    margin_ranking_loss,
    rankcosine_loss,
    soft_spearman_loss,
)


# --------------------------------------------------------------------------
# RankCosine
# --------------------------------------------------------------------------
def test_rankcosine_equals_one_minus_pearson_with_goodness():
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = torch.tensor(rng.normal(size=12), dtype=torch.float64)
        t = torch.tensor(rng.permutation(12).astype(np.float64))
        loss = float(rankcosine_loss(s, t))
        expected = 1.0 - pearsonr(s.numpy(), -t.numpy()).statistic
        assert loss == pytest.approx(expected, abs=1e-10)


def test_rankcosine_is_scale_invariant():
    rng = np.random.default_rng(1)
    s = torch.tensor(rng.normal(size=15), dtype=torch.float64)
    t = torch.tensor(rng.permutation(15).astype(np.float64))
    assert float(rankcosine_loss(2.0 * s, t)) == pytest.approx(float(rankcosine_loss(s, t)), abs=1e-12)




# --------------------------------------------------------------------------
# Margin ranking
# --------------------------------------------------------------------------
def test_margin_loss_is_zero_when_every_pair_clears_the_margin():
    rng = np.random.default_rng(2)
    # Two names: after within-query z-scoring the score gap is ~1.41 > margin 1.
    s = torch.tensor([10.0, -10.0], dtype=torch.float64)
    t = torch.tensor([1.0, 2.0])           # item 0 is the better one
    loss = margin_ranking_loss(s, t, rng=rng, max_pairs=16, margin=1.0)
    assert float(loss) == pytest.approx(0.0, abs=1e-12)


def test_margin_loss_penalises_a_violated_pair_by_the_hinge():
    rng = np.random.default_rng(2)
    s = torch.tensor([-10.0, 10.0], dtype=torch.float64)   # better item scored lower
    t = torch.tensor([1.0, 2.0])
    loss = float(margin_ranking_loss(s, t, rng=rng, max_pairs=16, margin=1.0))
    # z-scores are +-sqrt(1/2)*... : for n=2, z = +-0.7071 (unbiased std), so the
    # signed diff is -1.4142 and the hinge is margin - diff = 2.4142.
    assert loss == pytest.approx(1.0 + float(np.sqrt(2.0)), abs=1e-6)


# --------------------------------------------------------------------------
# Soft-Spearman
# --------------------------------------------------------------------------
def test_soft_spearman_tracks_the_true_spearman_deficit():
    rng = np.random.default_rng(3)
    t_np = rng.permutation(30).astype(np.float64)
    t = torch.tensor(t_np)
    losses, deficits = [], []
    for _ in range(30):
        s_np = -t_np + rng.normal(0.0, 8.0, size=30)     # noisy alignment
        losses.append(float(soft_spearman_loss(torch.tensor(s_np), t, temperature=1.0)))
        deficits.append(1.0 - spearmanr(s_np, -t_np).statistic)
    corr = np.corrcoef(losses, deficits)[0, 1]
    assert corr > 0.95, f"surrogate decoupled from the Spearman deficit (corr={corr:.3f})"


def test_soft_spearman_orders_aligned_below_inverted():
    t = torch.tensor(np.arange(1.0, 21.0))
    aligned = torch.tensor(-np.arange(1.0, 21.0))
    inverted = torch.tensor(np.arange(1.0, 21.0))
    assert float(soft_spearman_loss(aligned, t, temperature=0.1)) < 0.1
    assert float(soft_spearman_loss(inverted, t, temperature=0.1)) > 1.9

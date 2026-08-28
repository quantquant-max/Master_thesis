"""Properties of the faithful LambdaRankIC surrogate (Lin, Su and Yang, Eq. 20).

The thesis repository ships exactly one LambdaRankIC: the paper's. These tests
pin the two properties the derivation actually claims -- that the surrogate
upper-bounds ``1 - rho`` when every pair is used, and that it depends on the
target only through its ranks -- plus the unbiasedness of the subsampled sum.
"""

import numpy as np
import torch
from scipy.stats import spearmanr

from src.model_neural_common import encode_targets_for_loss, lambdarank_ic_loss


def _query(n=200, seed=0, noise=1.0):
    """Return (scores, target_ranks) with the module convention: smaller target == better."""
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal(n)
    y = signal + noise * rng.standard_normal(n)
    scores = torch.as_tensor(signal, dtype=torch.float32)
    target = torch.as_tensor(-y, dtype=torch.float32)
    return scores, target


def _rank_ic(scores: torch.Tensor, target: torch.Tensor) -> float:
    # target is negated so that smaller == better; undo for the correlation.
    return float(spearmanr(scores.numpy(), -target.numpy()).statistic)


def test_loss_upper_bounds_one_minus_rank_ic() -> None:
    """Proposition 2: 1 - rho <= l_C when all pairs are used."""
    for seed in range(6):
        scores, target = _query(n=150, seed=seed)
        loss = lambdarank_ic_loss(
            scores,
            target,
            rng=np.random.default_rng(seed),
            max_pairs=0,  # no subsampling
            sigma=1.0,
            reduction="sum",
        )
        assert 1.0 - _rank_ic(scores, target) <= float(loss) + 1e-6


def test_subsampled_sum_is_unbiased_for_the_full_pair_sum() -> None:
    scores, target = _query(n=120, seed=3)
    full = float(
        lambdarank_ic_loss(
            scores, target, rng=np.random.default_rng(0), max_pairs=0, reduction="sum"
        )
    )
    draws = [
        float(
            lambdarank_ic_loss(
                scores, target, rng=np.random.default_rng(s), max_pairs=2048, reduction="sum"
            )
        )
        for s in range(40)
    ]
    assert abs(np.mean(draws) - full) / full < 0.05


def test_loss_is_invariant_to_the_target_rank_encoding() -> None:
    """The paper's weight uses integer label ranks, so any monotone encoding agrees."""
    rng = np.random.default_rng(11)
    y = rng.standard_normal(180)
    scores = torch.as_tensor(rng.standard_normal(180), dtype=torch.float32)
    values = []
    for mode in ("rank", "normal_score", "centered01", "uniform01"):
        target = torch.as_tensor(encode_targets_for_loss(y, mode), dtype=torch.float32)
        values.append(
            float(
                lambdarank_ic_loss(
                    scores, target, rng=np.random.default_rng(0), max_pairs=0, reduction="sum"
                )
            )
        )
    assert max(values) - min(values) < 1e-3


def test_mean_reduction_rescales_but_preserves_the_ordering() -> None:
    good, target = _query(n=120, seed=5)
    bad = -good
    kwargs = dict(rng=np.random.default_rng(0), max_pairs=0)
    for reduction in ("sum", "mean"):
        assert float(lambdarank_ic_loss(good, target, reduction=reduction, **kwargs)) < float(
            lambdarank_ic_loss(bad, target, reduction=reduction, **kwargs)
        )

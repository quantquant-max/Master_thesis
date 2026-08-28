from __future__ import annotations

import numpy as np
import pytest
import torch

from src.model_neural_common import (
    lambdarank_ic_loss,
    margin_ranking_loss,
    rankcosine_loss,
    ranknet_pairwise_loss,
    soft_spearman_loss,
)


TARGET_RANKS = torch.tensor([1.0, 2.0, 3.0, 4.0])
GOOD_SCORES = torch.tensor([4.0, 3.0, 2.0, 1.0], requires_grad=True)
BAD_SCORES = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)


def _loss(name: str, scores: torch.Tensor) -> torch.Tensor:
    if name == "ranknet_pairwise":
        return ranknet_pairwise_loss(
            scores, TARGET_RANKS, np.random.default_rng(0), max_pairs=0, temperature=1.0
        )
    if name == "lambdarank_ic":
        return lambdarank_ic_loss(
            scores,
            TARGET_RANKS,
            np.random.default_rng(0),
            max_pairs=0,
            sigma=1.0,
        )
    if name == "margin_ranking":
        return margin_ranking_loss(
            scores, TARGET_RANKS, np.random.default_rng(0), max_pairs=0, margin=1.0
        )
    if name == "soft_spearman":
        return soft_spearman_loss(scores, TARGET_RANKS, temperature=1.0)
    if name == "rankcosine":
        return rankcosine_loss(scores, TARGET_RANKS)
    raise AssertionError(name)


@pytest.mark.parametrize(
    "name",
    [
        "ranknet_pairwise",
        "lambdarank_ic",
        "margin_ranking",
        "soft_spearman",
        "rankcosine",
    ],
)
def test_each_thesis_loss_prefers_the_correct_order(name: str) -> None:
    good = _loss(name, GOOD_SCORES)
    bad = _loss(name, BAD_SCORES)
    assert torch.isfinite(good)
    assert torch.isfinite(bad)
    assert good.item() < bad.item()
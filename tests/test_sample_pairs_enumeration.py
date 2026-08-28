import numpy as np
import torch

from src.model_neural_common import sample_pairs


def _targets(n=120, seed=3):
    rng = np.random.default_rng(seed)
    return torch.as_tensor(-rng.standard_normal(n), dtype=torch.float32)


def test_full_enumeration_returns_every_pair():
    """The full-enumeration branch must swap discordant pairs, not drop them."""
    n = 120
    target = _targets(n)
    idx_i, idx_j = sample_pairs(target, max_pairs=10**9, rng=np.random.default_rng(0))
    assert int(idx_i.numel()) == n * (n - 1) // 2
    assert bool((target[idx_i] < target[idx_j]).all())
    keys = {(int(a), int(b)) for a, b in zip(idx_i.tolist(), idx_j.tolist())}
    assert len(keys) == n * (n - 1) // 2


def test_max_pairs_zero_enumerates_every_pair():
    n = 60
    target = _targets(n, seed=5)
    idx_i, _ = sample_pairs(target, max_pairs=0, rng=np.random.default_rng(0))
    assert int(idx_i.numel()) == n * (n - 1) // 2


def test_ties_are_dropped():
    target = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)
    idx_i, idx_j = sample_pairs(target, max_pairs=10**9, rng=np.random.default_rng(0))
    assert int(idx_i.numel()) == 2
    assert bool((target[idx_i] < target[idx_j]).all())


def test_small_n_fallback_branch_is_complete():
    """n <= full_pair_fallback_max_n with a tail sampler exercises the fallback."""
    n = 40
    target = _targets(n, seed=7)
    idx_i, idx_j = sample_pairs(
        target,
        max_pairs=n * (n - 1) // 2 - 1,
        rng=np.random.default_rng(0),
        pair_sampling="uniform",
    )
    assert bool((target[idx_i] < target[idx_j]).all())
    assert int(idx_i.numel()) == n * (n - 1) // 2 - 1

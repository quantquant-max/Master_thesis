"""Shared helpers for PyTorch query-grouped ranking models."""
from __future__ import annotations

import random
import math
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .config import GPU
from .model_common import descending_rank, query_slices, to_float32
from .rank_transforms import transform_by_date


def device() -> torch.device:
    if GPU.is_active() and torch.cuda.is_available():
        return torch.device(f"cuda:{GPU.device_id}")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # The backward pass of indexed score differences is an atomic-add on
        # CUDA and therefore nondeterministic unless forced; without these
        # flags two identical GPU runs do not reproduce scores.parquet
        # bit-for-bit (CPU runs always did). warn_only keeps ops lacking a
        # deterministic implementation usable instead of raising.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:  # pragma: no cover - torch too old for warn_only
        pass


def activation(name: str) -> nn.Module:
    key = str(name or "gelu").strip().lower()
    if key in {"leaky_relu", "lrelu", "leaky-relu"}:
        return nn.LeakyReLU(negative_slope=0.01)
    if key == "relu":
        return nn.ReLU()
    if key == "silu":
        return nn.SiLU()
    if key == "elu":
        return nn.ELU()
    return nn.GELU()


def hard_rank_desc(scores: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(scores, descending=True, stable=True)
    ranks = torch.empty(scores.shape[0], device=scores.device, dtype=torch.float32)
    ranks[order] = torch.arange(1, scores.shape[0] + 1, device=scores.device, dtype=torch.float32)
    return ranks


def corrcoef(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    eps = 1e-6
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt(x.pow(2).mean().clamp_min(eps) * y.pow(2).mean().clamp_min(eps))
    return (x * y).mean() / denom


def encode_targets_for_loss(
    targets: pd.Series | np.ndarray | Sequence[float],
    target_mode: str = "rank",
) -> np.ndarray:
    mode = str(target_mode or "rank").strip().lower()
    aliases = {"bins_10": "bins10", "decile": "bins10", "deciles": "bins10"}
    mode = aliases.get(mode, mode)
    if mode not in {"rank", "gaussian", "centered01", "uniform01", "normal_score", "bins10"}:
        raise ValueError("target_mode must be one of {'rank', 'gaussian', 'centered01', 'uniform01', 'normal_score', 'bins10'}")

    if isinstance(targets, pd.Series):
        series = pd.to_numeric(targets, errors="coerce")
    else:
        series = pd.Series(np.asarray(targets), dtype=np.float32)

    # Only "rank" and "grade" are accepted. A mode passing raw forward returns
    # through (larger = better) would violate the module-wide smaller-is-better
    # target contract every ranking loss depends on, inverting the strategy
    # without raising.
    if mode == "rank":
        return descending_rank(series.to_numpy(dtype=np.float32, copy=False))
    if mode == "bins10":
        try:
            labels = pd.qcut(series, q=10, labels=False, duplicates="drop")
        except ValueError:
            labels = pd.Series(np.nan, index=series.index)
        # Neural losses represent better forward returns with smaller targets.
        return (-pd.Series(labels, index=series.index)
                  .to_numpy(dtype=np.float32, copy=False))

    transformed = transform_by_date(series.astype(np.float32, copy=False), mode)
    return (-pd.Series(transformed, index=series.index)
              .to_numpy(dtype=np.float32, copy=False))


def _sample_rank_ordered_pairs(
    true_rank_np: np.ndarray,
    need: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(true_rank_np)
    if n < 2 or need <= 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    order = np.argsort(true_rank_np, kind="stable")
    draws = max(need * 2, need + 16)
    left_pos = rng.integers(0, n - 1, size=draws, dtype=np.int64)
    span = n - left_pos - 1
    right_pos = left_pos + 1 + np.floor(rng.random(draws) * span).astype(np.int64)
    idx_i = order[left_pos]
    idx_j = order[right_pos]
    take = min(need, len(idx_i))
    return idx_i[:take].astype(np.int64, copy=False), idx_j[:take].astype(np.int64, copy=False)


def _orient_pairs(
    true_ranks: torch.Tensor,
    idx_i: torch.Tensor,
    idx_j: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Order each pair so ``i`` is the better item, dropping ties.

    Filtering on ``true_ranks[i] < true_ranks[j]`` instead of swapping would
    silently discard roughly half of the candidate pairs.
    """
    better = true_ranks[idx_i] < true_ranks[idx_j]
    keep = better | (true_ranks[idx_i] > true_ranks[idx_j])
    out_i = torch.where(better, idx_i, idx_j)[keep]
    out_j = torch.where(better, idx_j, idx_i)[keep]
    return out_i, out_j


def sample_pairs(
    true_ranks: torch.Tensor,
    max_pairs: int,
    rng: np.random.Generator,
    full_pair_fallback_max_n: int = 512,
    pair_sampling: str = "uniform",
) -> tuple[torch.Tensor, torch.Tensor]:
    n = int(true_ranks.numel())
    device_ = true_ranks.device
    if n < 2:
        empty = torch.empty(0, device=device_, dtype=torch.long)
        return empty, empty

    total_pairs = n * (n - 1) // 2
    if max_pairs <= 0 or total_pairs <= max_pairs:
        idx_i, idx_j = torch.triu_indices(n, n, offset=1, device=device_)
        return _orient_pairs(true_ranks, idx_i, idx_j)

    true_rank_np = true_ranks.detach().cpu().numpy()
    need = int(max_pairs)
    picked_i: list[np.ndarray] = []
    picked_j: list[np.ndarray] = []

    sampling = str(pair_sampling or "uniform").strip().lower().replace("-", "_")
    if sampling != "uniform":
        raise ValueError(
            "pair_sampling must be 'uniform' in the thesis-only repository "
            f"(got {pair_sampling!r})"
        )

    for _ in range(8):
        if need <= 0:
            break
        draws = max(need * 3, need + 16)
        cand_i = rng.integers(0, n, size=draws, dtype=np.int64)
        cand_j = rng.integers(0, n, size=draws, dtype=np.int64)
        valid = cand_i != cand_j
        cand_i = cand_i[valid]
        cand_j = cand_j[valid]
        np_ordered_mask = np.asarray(true_rank_np[cand_i] < true_rank_np[cand_j], dtype=bool)
        cand_i = cand_i[np_ordered_mask]
        cand_j = cand_j[np_ordered_mask]
        take = min(need, len(cand_i))
        if take > 0:
            picked_i.append(cand_i[:take])
            picked_j.append(cand_j[:take])
            need -= take

    if need > 0:
        if n <= int(full_pair_fallback_max_n):
            tri_i, tri_j = torch.triu_indices(n, n, offset=1, device=device_)
            idx_i, idx_j = _orient_pairs(true_ranks, tri_i, tri_j)
            if idx_i.numel() > max_pairs:
                perm = torch.randperm(idx_i.numel(), device=device_)[:max_pairs]
                idx_i = idx_i[perm]
                idx_j = idx_j[perm]
            return idx_i, idx_j

        extra_i, extra_j = _sample_rank_ordered_pairs(true_rank_np, need, rng)
        if len(extra_i):
            picked_i.append(extra_i)
            picked_j.append(extra_j)

    if not picked_i:
        empty = torch.empty(0, device=device_, dtype=torch.long)
        return empty, empty

    out_i = np.concatenate(picked_i)[:max_pairs]
    out_j = np.concatenate(picked_j)[:max_pairs]
    return (
        torch.as_tensor(out_i, device=device_, dtype=torch.long),
        torch.as_tensor(out_j, device=device_, dtype=torch.long),
    )


def lambdarank_ic_loss(
    scores: torch.Tensor,
    target_ranks: torch.Tensor,
    rng: np.random.Generator,
    max_pairs: int,
    sigma: float = 1.0,
    pair_sampling: str = "uniform",
    reduction: str = "sum",
) -> torch.Tensor:
    r"""LambdaRankIC exactly as specified in Lin, Su and Yang (2026), Eq. (20).

    .. math::
        \ell_C(y, s) = \sum_{\tilde y_i < \tilde y_j}
            \frac{12\,|\hat r_j - \hat r_i|\,|\tilde y_i - \tilde y_j|}{n(n^2-1)}
            \log_2\!\bigl(1 + e^{-\sigma(s_i - s_j)}\bigr)

    Four implementation details are load-bearing for the Proposition 2 upper
    bound :math:`1-\rho \le \ell_C`; relaxing any one of them voids it.

    1. :math:`|\tilde y_i - \tilde y_j|` is a gap between **integer label
       ranks** :math:`\tilde y \in \{1,\dots,n\}`, derived here from
       ``target_ranks``, not between the encoded target values. Any strictly
       monotone encoding (``rank``, ``normal_score``, ``centered01``, ...)
       produces the same integer ranks, so this loss is invariant to
       ``target_rank_mode`` by construction. The Spearman derivation requires
       uniform rank spacing; a normal-score encoding is convex in the rank and
       would silently turn the objective into a tail-weighted one.
    2. The surrogate is :math:`\log_2(1+e^{-\sigma\Delta s})`: base two, with
       ``sigma`` multiplying the score gap and no outer rescaling.
    3. The reduction is a **sum** over pairs, not a mean. When pairs are
       subsampled the sum is rescaled by ``n_all_pairs / n_sampled`` so it stays
       an unbiased estimate of the full-pair sum and the bound holds in
       expectation.
    4. The weights are used raw. Normalizing them to unit batch mean, or
       reweighting one tail, replaces the loss by a positive multiple of a
       different function.

    ``reduction='mean'`` returns the pair mean instead. The bound no longer
    holds, but the loss magnitude becomes comparable to the other objectives,
    which matters when one learning rate is shared across a loss comparison:
    at ``n=1000`` the faithful sum is O(10^2) at initialization while RankNet
    is O(1).

    Target convention follows the rest of this module: *smaller* ``target_ranks``
    means a *better* forward return.
    """
    n = int(scores.numel())
    if n < 2:
        return scores.new_tensor(0.0)
    mode = str(reduction or "sum").strip().lower()
    if mode not in {"sum", "mean"}:
        raise ValueError("reduction must be one of {'sum', 'mean'}")

    with torch.no_grad():
        # Integer ranks 1..n, rank 1 == best for both the label and the model,
        # matching Definition 1 of the paper. ``target_ranks`` is negated because
        # this module encodes a better forward return as a smaller value.
        label_rank = hard_rank_desc(-target_ranks)
        pred_rank = hard_rank_desc(scores.detach())

        n_all_pairs = n * (n - 1) // 2
        full_enumeration = max_pairs <= 0 or n_all_pairs <= int(max_pairs)
        idx_i, idx_j = sample_pairs(
            target_ranks,
            max_pairs=max_pairs,
            rng=rng,
            pair_sampling=pair_sampling,
        )
        if idx_i.numel() == 0:
            return scores.new_tensor(0.0)
        # ``sample_pairs`` already orients pairs so i is the better item, which is
        # what the summation index of Eq. (20) requires.
        scale = 1.0 if full_enumeration else float(n_all_pairs) / float(idx_i.numel())

        delta_ic = (
            12.0
            * (pred_rank[idx_j] - pred_rank[idx_i]).abs()
            * (label_rank[idx_i] - label_rank[idx_j]).abs()
            / (n * (n * n - 1.0))
        )

    score_diff = scores[idx_i] - scores[idx_j]
    logistic = F.softplus(-float(sigma) * score_diff) / math.log(2.0)
    weighted = logistic * delta_ic
    if mode == "mean":
        return weighted.mean()
    return weighted.sum() * scale


def ranknet_pairwise_loss(
    scores: torch.Tensor,
    target_ranks: torch.Tensor,
    rng: np.random.Generator,
    max_pairs: int,
    temperature: float,
    pair_sampling: str = "uniform",
) -> torch.Tensor:
    if scores.numel() < 2:
        return scores.new_tensor(0.0)
    tau = max(float(temperature), 1e-4)
    with torch.no_grad():
        idx_i, idx_j = sample_pairs(
            target_ranks,
            max_pairs=max_pairs,
            rng=rng,
            pair_sampling=pair_sampling,
        )
        if idx_i.numel() == 0:
            return scores.new_tensor(0.0)

    score_diff = scores[idx_i] - scores[idx_j]
    logistic = tau * F.softplus(-score_diff / tau)
    return logistic.mean()


def margin_ranking_loss(
    scores: torch.Tensor,
    target_ranks: torch.Tensor,
    rng: np.random.Generator,
    max_pairs: int,
    margin: float = 1.0,
    pair_sampling: str = "uniform",
) -> torch.Tensor:
    """Pairwise hinge / margin-ranking loss.

    Shares the sampled-pair machinery with ``ranknet_pairwise_loss``: pairs are
    drawn so that ``i`` is the better item (``target_ranks[i] < target_ranks[j]``),
    and the loss pushes ``s_i`` above ``s_j`` by at least ``margin`` via the hinge
    ``max(0, margin - (s_i - s_j))``. The finite pair budget and the pair-sampling
    distribution are therefore operative exactly as for RankNet, so the loss slots
    into the pairwise analysis without any special casing.
    """
    if scores.numel() < 2:
        return scores.new_tensor(0.0)
    with torch.no_grad():
        idx_i, idx_j = sample_pairs(
            target_ranks,
            max_pairs=max_pairs,
            rng=rng,
            pair_sampling=pair_sampling,
        )
        if idx_i.numel() == 0:
            return scores.new_tensor(0.0)

    # Make the hinge scale-invariant: apply the margin to within-query z-scored
    # scores rather than to the raw output scale.
    scaled = (scores - scores.mean()) / scores.std().clamp_min(1e-6)
    score_diff = scaled[idx_i] - scaled[idx_j]
    return F.relu(float(margin) - score_diff).mean()


def hard_rank_ic_loss(scores: torch.Tensor, target_ranks: torch.Tensor) -> torch.Tensor:
    # NOT a trainable objective and not in the allowed loss set: this is the
    # VALIDATION criterion (1 - Spearman via hard ranks) that every ranking
    # loss is scored with on the validation block -- the quantity the
    # convergence-matched probe's one-SE rule selects on. The manuscript calls
    # it "validation rank IC".
    if scores.numel() < 2:
        return scores.new_tensor(0.0)
    pred_ranks = hard_rank_desc(scores)
    return 1.0 - corrcoef(pred_ranks, target_ranks)


# ---------------------------------------------------------------------------
# Alternative differentiable ranking losses (loss-sweep candidates).
#
# Convention (identical to lambdarank_ic_loss):
#   * ``scores``        -- model output, larger == better (higher predicted rank)
#   * ``target_ranks``  -- encoded target, SMALLER == better (monotone in the
#                          true forward-return rank; see encode_targets_for_loss)
# Each function returns a per-query scalar to MINIMISE.
# ---------------------------------------------------------------------------
def soft_spearman_loss(
    scores: torch.Tensor,
    target_ranks: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Differentiable Spearman/rank-IC via a soft (sigmoid) rank operator.

    The soft rank of item ``i`` is the expected number of items that beat it,
    ``sum_a sigmoid((s_a - s_i)/tau)``; it is large for low-score (worse) items.
    Because ``target_ranks`` is also large for worse items, a well-ordered book
    makes the two vectors highly correlated, so we minimise ``1 - corr``.
    """
    n = int(scores.numel())
    if n < 2:
        return scores.new_tensor(0.0)
    tau = max(float(temperature), 1e-4)
    target = target_ranks.to(scores.dtype)
    s = (scores - scores.mean()) / scores.std().clamp_min(1e-6)  # scale-invariant
    diff = (s.unsqueeze(0) - s.unsqueeze(1)) / tau               # diff[i, j] = (s_j - s_i)/tau
    soft_rank = torch.sigmoid(diff).sum(dim=1)                   # count of items beating i; larger == worse
    return 1.0 - corrcoef(soft_rank, target)


def rankcosine_loss(scores: torch.Tensor, target_ranks: torch.Tensor) -> torch.Tensor:
    """Cosine loss between centered scores and encoded target goodness."""
    if scores.numel() < 2:
        return scores.new_tensor(0.0)
    goodness = (-target_ranks).to(scores.dtype)
    centered_scores = scores - scores.mean()
    centered_goodness = goodness - goodness.mean()
    denominator = torch.sqrt(
        centered_scores.pow(2).sum().clamp_min(1e-12)
        * centered_goodness.pow(2).sum().clamp_min(1e-12)
    )
    return 1.0 - (centered_scores * centered_goodness).sum() / denominator


def query_dataset(X: pd.DataFrame, y: pd.Series, target_mode: str = "rank") -> list[tuple[np.ndarray, np.ndarray]]:
    X = X.sort_index()
    y = y.reindex(X.index).sort_index()
    arr = to_float32(X)
    targets = y.to_numpy(copy=False)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    mode = str(target_mode or "rank").strip().lower()
    aliases = {"bins_10": "bins10", "decile": "bins10", "deciles": "bins10"}
    mode = aliases.get(mode, mode)
    if mode not in {"rank", "gaussian", "centered01", "uniform01", "normal_score", "bins10"}:
        raise ValueError("target_mode must be one of {'rank', 'gaussian', 'centered01', 'uniform01', 'normal_score', 'bins10'}")
    for sl in query_slices(X.index.get_level_values("rebalance_date")):
        x_query = arr[sl]
        target_query = np.asarray(targets[sl])
        finite = np.isfinite(target_query)
        if finite.sum() < 2:
            continue
        x_query = x_query[finite]
        target_query = target_query[finite]
        target_query = encode_targets_for_loss(target_query, target_mode=mode)
        out.append((x_query, target_query))
    return out



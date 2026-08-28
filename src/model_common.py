"""Common helpers shared by query-grouped ranking models."""
from __future__ import annotations

import numpy as np
import pandas as pd


def to_float32(X: pd.DataFrame) -> np.ndarray:
    arr = X.values
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    return arr


def group_sizes(rebalance_dates: pd.Index) -> np.ndarray:
    if len(rebalance_dates) == 0:
        return np.asarray([], dtype=np.int32)
    return np.asarray([sl.stop - sl.start for sl in query_slices(rebalance_dates)], dtype=np.int32)


def query_slices(rebalance_dates: pd.Index) -> list[slice]:
    if len(rebalance_dates) == 0:
        return []
    values = np.asarray(rebalance_dates)
    breaks = np.flatnonzero(values[1:] != values[:-1]) + 1
    bounds = np.concatenate(([0], breaks, [len(values)]))
    return [slice(int(bounds[i]), int(bounds[i + 1])) for i in range(len(bounds) - 1)]


def descending_rank(values: np.ndarray) -> np.ndarray:
    return (pd.Series(values)
              .rank(method="average", ascending=False)
              .to_numpy(dtype=np.float32, copy=False))


def rank_percentiles(
    per_seed: np.ndarray,
    index: pd.MultiIndex,
) -> np.ndarray:
    if per_seed.ndim != 2:
        raise ValueError("per_seed predictions must have shape (n_seeds, n_rows)")
    taus = index.get_level_values("rebalance_date")
    out = np.empty(per_seed.shape, dtype=np.float32)
    for s in range(per_seed.shape[0]):
        for sl in query_slices(taus):
            out[s, sl] = pd.Series(per_seed[s, sl]).rank(method="average", pct=True).to_numpy(dtype=np.float32, copy=False)
    return out


def percentile_rank_dispersion(
    per_seed: np.ndarray,
    index: pd.MultiIndex,
) -> np.ndarray:
    if per_seed.ndim != 2:
        raise ValueError("per_seed predictions must have shape (n_seeds, n_rows)")
    if per_seed.shape[0] <= 1:
        return np.zeros(per_seed.shape[1], dtype=np.float32)
    pct = rank_percentiles(per_seed, index)
    return pct.std(axis=0, ddof=0).astype(np.float32, copy=False)


def aggregate_seed_predictions(
    per_seed: np.ndarray,
    index: pd.MultiIndex,
    ensemble_method: str,
) -> np.ndarray:
    method = str(ensemble_method or "rank").strip().lower()
    if per_seed.ndim != 2:
        raise ValueError("per_seed predictions must have shape (n_seeds, n_rows)")
    if per_seed.shape[0] == 1 or method in {"score", "mean"}:
        return per_seed.mean(axis=0)
    if method != "rank":
        raise ValueError("model.ensemble_method must be one of {'rank', 'score', 'mean'}")

    taus = index.get_level_values("rebalance_date")
    n_seeds, n_rows = per_seed.shape
    rank_sum = np.zeros(n_rows, dtype=float)
    for s in range(n_seeds):
        ranks_s = np.empty(n_rows, dtype=float)
        for sl in query_slices(taus):
            ranks_s[sl] = pd.Series(per_seed[s, sl]).rank(method="average").to_numpy()
        rank_sum += ranks_s
    return rank_sum / float(n_seeds)
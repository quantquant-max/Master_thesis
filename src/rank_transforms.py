"""Causal cross-sectional rank transforms for model inputs and targets."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def _rank_uniform_1d(values: pd.Series) -> pd.Series:
    n = int(values.notna().sum())
    if n == 0:
        return pd.Series(np.nan, index=values.index, dtype=np.float32)
    ranks = values.rank(method="average", ascending=True)
    out = ranks / float(n + 1)
    return out.astype(np.float32, copy=False)


def _rank_centered_1d(values: pd.Series) -> pd.Series:
    return (_rank_uniform_1d(values) - 0.5).astype(np.float32, copy=False)


# Placebo-arm scale: sqrt(12) is the analytic constant that maps a centred
# percentile rank (uniform on [-0.5, 0.5], population sd exactly 1/sqrt(12))
# to unit standard deviation -- the scale of the normal score. It is algebra,
# not an estimate: no data, past or future, enters the constant, so the
# transform carries no look-ahead. The resulting arm has the SHAPE of the
# percentile encoding at the SCALE of the inverse-normal encoding, which is
# what isolates shape from scale in the representation contrast.
CENTERED_SCALE = float(np.sqrt(12.0))


def _rank_centered_scaled_1d(values: pd.Series) -> pd.Series:
    return (_rank_centered_1d(values) * np.float32(CENTERED_SCALE)).astype(np.float32, copy=False)


def _rank_normal_score_1d(values: pd.Series) -> pd.Series:
    q = _rank_uniform_1d(values)
    return pd.Series(norm.ppf(q.clip(1e-6, 1 - 1e-6)), index=values.index, dtype=np.float32)


def _rank_gaussian_1d(values: pd.Series) -> pd.Series:
    # `gaussian` mode means centered percentile ranks in [-0.5, 0.5]. The
    # normal-score transform is reached through the explicit `normal_score`
    # mode, never through this one.
    return _rank_centered_1d(values)


_MODE_FUNCS = {
    "uniform01": _rank_uniform_1d,
    "centered01": _rank_centered_1d,
    "gaussian": _rank_gaussian_1d,
    "normal_score": _rank_normal_score_1d,
    "centered_scaled": _rank_centered_scaled_1d,
}


def _transform_series_by_date(values: pd.Series, mode: str) -> pd.Series:
    key = str(mode).strip().lower()
    func = _MODE_FUNCS.get(key)
    if func is None:
        raise ValueError(f"mode must be one of {sorted(_MODE_FUNCS)}")
    if not isinstance(values.index, pd.MultiIndex) or "rebalance_date" not in values.index.names:
        return func(values)
    return values.groupby(level="rebalance_date", group_keys=False).apply(func)


def transform_by_date(data: pd.Series | pd.DataFrame, mode: str) -> pd.Series | pd.DataFrame:
    """Apply a rank transform independently inside each rebalance date."""
    if isinstance(data, pd.Series):
        return _transform_series_by_date(data, mode)
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas Series or DataFrame")
    cols = {col: _transform_series_by_date(data[col], mode) for col in data.columns}
    return pd.DataFrame(cols, index=data.index).astype(np.float32, copy=False)


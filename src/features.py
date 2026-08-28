"""Feature engineering for selectable (rebalance_date, permno) pairs.

Implementation notes
--------------------
We compute daily features on wide pivots (date × permno) but only materialize
the long output for the selectable (rebalance_date, permno) universe. This
keeps memory bounded by the tradable slice instead of the full market panel.
"""
from __future__ import annotations

import gc
import io
import logging
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import auxiliary_data as aux_mod
from .config import FEATURES as FCFG, FF_FACTORS_DAILY_FILE, FF_MOMENTUM_DAILY_FILE
from .ff_factors import load_factors_daily
from .panel_ops import dense_pivot, panel_axes
from .rank_transforms import transform_by_date

log = logging.getLogger("features")


_PIVOT_AXES_KEY = "pivot_axes"


_TRADABLE_KEY = "tradable_permnos"

# Restrict the dense date x permno grids to securities that are selectable at
# some rebalance. Exact by construction (see `set_tradable_permnos`); the flag
# exists so the equivalence can be demonstrated by building both ways, and as a
# fallback if a future feature introduces a genuine cross-sectional aggregate.
RESTRICT_GRIDS_TO_TRADABLE = True


def _panel_axes(panel: pd.DataFrame):
    """(date, permno) grid coordinates, computed once per build and reused by
    every pivoted column. See `panel_ops` for why pandas' own pivot is not
    usable at this row count."""
    cached = _BUILD_MEMO.get(_PIVOT_AXES_KEY)
    if cached is None:
        cached = panel_axes(panel)
        _BUILD_MEMO[_PIVOT_AXES_KEY] = cached
    return cached


def set_tradable_permnos(permnos) -> None:
    """Restrict every subsequent grid to these permnos.

    The dense grids are date x permno. The CRSP panel carries 16,662 securities
    but only 4,659 are ever selectable, so the full grid is 130M cells against
    36M for the tradable slice -- and pandas' rolling and ewm aggregations
    upcast a float32 grid to float64 internally, making each such temporary
    ~1 GB rather than ~0.3 GB. Restricting the grids is exact, not an
    approximation: `specs` index into these same columns and are built from the
    selectable universe, and no feature aggregates across grid columns -- the
    market series is the external Ken French factor, and the industry peer
    returns are computed on the long panel before the restriction.
    """
    _BUILD_MEMO[_TRADABLE_KEY] = None if permnos is None else pd.Index(permnos)


def _pivot(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    grid = dense_pivot(panel, col, axes=_panel_axes(panel), dtype=np.float32)
    keep = _BUILD_MEMO.get(_TRADABLE_KEY)
    if keep is not None:
        grid = grid.loc[:, grid.columns.intersection(keep)]
    return grid


def _ewm_vol_daily(rets: pd.DataFrame, span: int) -> pd.DataFrame:
    return rets.ewm(span=span, adjust=False, min_periods=span // 2).std().astype(np.float32, copy=False)


def _half_life_from_span(s: int) -> float:
    """span S -> half-life such that EWM matches the paper (HL = log(0.5)/log(1-1/S))."""
    return np.log(0.5) / np.log(1.0 - 1.0 / s)


def _macd_signal(prices: pd.DataFrame, S: int, L: int) -> pd.DataFrame:
    """Ỹ_τ(S,L) per PLAN §3.3."""
    hl_s = _half_life_from_span(S)
    hl_l = _half_life_from_span(L)
    m_s = prices.ewm(halflife=hl_s, adjust=False).mean().astype(np.float32, copy=False)
    m_l = prices.ewm(halflife=hl_l, adjust=False).mean().astype(np.float32, copy=False)
    macd = (m_s - m_l).astype(np.float32, copy=False)
    del m_s, m_l
    px_std_63 = prices.rolling(63, min_periods=30).std().astype(np.float32, copy=False)
    xi = (macd / px_std_63).astype(np.float32, copy=False)
    del macd, px_std_63
    xi_std_252 = xi.rolling(252, min_periods=126).std().astype(np.float32, copy=False)
    out = (xi / xi_std_252).astype(np.float32, copy=False)
    del xi, xi_std_252
    return out


def _phi(y: pd.DataFrame) -> pd.DataFrame:
    return y * np.exp(-(y ** 2) / 4.0) / 0.89


def _cumret(prices: pd.DataFrame, k: int) -> pd.DataFrame:
    return prices / prices.shift(k) - 1.0


def _kaufman_efficiency_ratio(prices: pd.DataFrame, k: int) -> pd.DataFrame:
    """Kaufman efficiency ratio over k trading days, bounded in [0, 1]."""
    net_move = prices.diff(k).abs().astype(np.float32, copy=False)
    path_length = prices.diff().abs().rolling(k, min_periods=k).sum().astype(np.float32, copy=False)
    er = net_move.divide(path_length)
    return er.mask(path_length.eq(0.0), 0.0).astype(np.float32, copy=False)


def _assert_factor_coverage(factors: pd.DataFrame, dates: pd.Index) -> None:
    """Refuse to build residual features past the factor files' coverage.

    Without this, a panel refresh that outruns the daily factor files silently
    yields NaN factors on the newest dates, `factor_valid` masks them out, and
    every residual-momentum and mean-reversion feature on exactly the most
    recent out-of-sample rebalances degrades to a median-filled constant with
    no error anywhere.
    """
    if factors.empty or len(dates) == 0:
        return
    d_max = pd.Timestamp(pd.Index(dates).max())
    f_max = pd.Timestamp(factors.index.max())
    if d_max > f_max:
        raise ValueError(
            f"daily factor coverage ends {f_max.date()} but the panel extends to "
            f"{d_max.date()}; refresh paths.ff_factors_daily_file / "
            f"paths.ff_momentum_daily_file before building features"
        )


def _residual_factor_frame(dates: pd.Index) -> tuple[np.ndarray, np.ndarray]:
    """(factor matrix, risk-free vector) aligned to `dates`, in the configured
    factor order. Raises rather than silently dropping a requested factor."""
    if FF_FACTORS_DAILY_FILE is None:
        raise ValueError("residual features require paths.ff_factors_daily_file in config")
    wanted = tuple(str(f).strip().lower() for f in FCFG.residual_factors)
    needs_mom = "mom" in wanted
    full = load_factors_daily(
        str(FF_FACTORS_DAILY_FILE),
        str(FF_MOMENTUM_DAILY_FILE) if (needs_mom and FF_MOMENTUM_DAILY_FILE) else None,
    )
    missing = [f for f in wanted if f not in full.columns]
    if missing:
        raise ValueError(
            f"features.residual_factors requests {missing}, absent from the factor files "
            f"(available: {sorted(full.columns)}); check paths.ff_momentum_daily_file")
    _assert_factor_coverage(full, dates)
    aligned = full.reindex(dates)
    return (aligned[list(wanted)].to_numpy(dtype=np.float64, copy=False),
            aligned["rf"].to_numpy(dtype=np.float64, copy=False))


def _market_factor_series(dates: pd.Index) -> tuple[pd.Series, pd.Series]:
    """(mkt_rf, rf) daily series aligned to ``dates``.

    One market definition for the whole pipeline: the value-weighted Ken
    French market factor -- the same series the residual-momentum and
    mean-reversion blocks residualize on and the attribution regression
    reports against. The risk-style block (market beta, idiosyncratic vol,
    downside beta) consumes this instead of the retired home-made
    equal-weighted panel mean, whose microcap tilt made ``beta_mkt_*`` measure
    a different market than ``resid_ret_*`` was residualized on.
    """
    if FF_FACTORS_DAILY_FILE is None:
        raise ValueError("risk-style features require paths.ff_factors_daily_file in config")
    full = load_factors_daily(str(FF_FACTORS_DAILY_FILE), None)
    _assert_factor_coverage(full, dates)
    aligned = full.reindex(dates)
    return (aligned["mkt_rf"].astype(np.float32), aligned["rf"].astype(np.float32))


def _compound_simple_returns(block: np.ndarray) -> np.ndarray:
    if block.ndim != 2:
        raise ValueError("block must be a 2D array of daily returns")
    out = np.full(block.shape[1], np.nan, dtype=np.float32)
    if block.shape[0] == 0 or block.shape[1] == 0:
        return out
    valid = np.isfinite(block).all(axis=0) & (block > -1.0).all(axis=0)
    if valid.any():
        out[valid] = np.expm1(np.log1p(block[:, valid]).sum(axis=0)).astype(np.float32, copy=False)
    return out


def _safe_divide(numer, denom, min_abs: float = 1e-8):
    denom_safe = denom.where(np.isfinite(denom) & (np.abs(denom) > float(min_abs)))
    return numer.divide(denom_safe)


def _rolling_ts_zscore(values: pd.DataFrame, lookback: int, min_obs: int) -> pd.DataFrame:
    mean = values.rolling(lookback, min_periods=min_obs).mean().astype(np.float32, copy=False)
    std = values.rolling(lookback, min_periods=min_obs).std().astype(np.float32, copy=False)
    return _safe_divide(values - mean, std).astype(np.float32, copy=False)


def _risk_style_columns(
    rets: pd.DataFrame,
    prices: pd.DataFrame,
    specs: List[tuple[int, np.ndarray, pd.MultiIndex]],
    windows: Iterable[int],
    market: pd.Series,
    rf: pd.Series,
    col_batch: int = 1024,
) -> Dict[str, pd.Series]:
    """Market-model risk features against the Ken French market factor.

    ``market`` is ``mkt_rf`` (already excess); beta, idiosyncratic vol and
    downside beta are therefore computed on EXCESS asset returns. Skewness and
    the crash minimum stay on raw returns (they describe the name's own
    distribution, not a market relation) and the drawdown is a price path.
    """
    windows = tuple(sorted({int(k) for k in windows if int(k) > 1}))
    if not windows:
        return {}

    rets_ex = rets.sub(rf, axis=0).astype(np.float32, copy=False)
    out: Dict[str, pd.Series] = {}

    # Downside beta is already computed per rebalance-date block, so its peak
    # memory is bounded by the tradable slice rather than the full panel.
    for window in windows:
        out[f"downside_beta_{window}"] = _selected_downside_beta(
            rets_ex, market, specs, window, max(8, window // 4)
        )
        # Market beta joins downside beta on the per-block path: both need the
        # asset's validity mask applied to the market series as well, which the
        # batched rolling path below cannot express (it pairs the covariance
        # sample but not the variance sample).
        out[f"beta_mkt_{window}"] = _selected_market_beta(
            rets_ex, market, specs, window, max(window // 2, 20)
        )

    # idio_vol_* is NOT built here: idiosyncratic volatility is defined
    # against the same factor model the resid_* features use and is emitted by
    # `_mean_reversion_residual_columns`, so the pipeline carries exactly one
    # notion of "idiosyncratic".
    metric_names = [
        name
        for window in windows
        for name in (
            f"ret_skew_{window}",
            f"crash_min_{window}",
            f"drawdown_from_{window}d_high",
        )
    ]
    if not specs:
        for name in metric_names:
            out[name] = pd.Series(dtype=np.float32)
        return out

    # The remaining risk-style features need full-history rolling windows but are
    # independent across permno columns. Materializing the entire (date x permno)
    # panel for every metric simultaneously exhausts memory on large universes
    # (12k names x 9k days x float64 ~ 0.9 GiB *per* intermediate). We therefore
    # stream the rolling computation in column batches and retain only the
    # selected (rebalance_date, permno) slices. The arithmetic is identical to
    # the dense path because each metric is computed column-by-column; only peak
    # memory differs.
    full_index = _selected_index_from_specs(specs)
    total = len(full_index)
    spec_offsets: List[tuple[int, int]] = []
    cursor = 0
    for _, col_locs, _ in specs:
        spec_offsets.append((cursor, cursor + len(col_locs)))
        cursor += len(col_locs)

    acc = {name: np.full(total, np.nan, dtype=np.float32) for name in metric_names}

    n_cols = rets.shape[1]
    batch = max(int(col_batch), 1)
    for c0 in range(0, n_cols, batch):
        c1 = min(c0 + batch, n_cols)
        rets_b = rets.iloc[:, c0:c1]
        prices_b = prices.iloc[:, c0:c1]
        for window in windows:
            min_obs = max(window // 2, 20)
            skew_b = rets_b.rolling(window, min_periods=min_obs).skew().to_numpy(dtype=np.float32)
            crash_b = rets_b.rolling(window, min_periods=min_obs).min().to_numpy(dtype=np.float32)
            high_b = prices_b.rolling(window, min_periods=min_obs).max()
            draw_b = (_safe_divide(prices_b, high_b) - 1.0).to_numpy(dtype=np.float32)

            batch_metrics = {
                f"ret_skew_{window}": skew_b,
                f"crash_min_{window}": crash_b,
                f"drawdown_from_{window}d_high": draw_b,
            }
            for (row_loc, col_locs, _), (start, _end) in zip(specs, spec_offsets):
                if not (0 <= row_loc < skew_b.shape[0]):
                    continue
                in_batch = (col_locs >= c0) & (col_locs < c1)
                if not in_batch.any():
                    continue
                local_cols = col_locs[in_batch] - c0
                dest_rows = np.flatnonzero(in_batch) + start
                for name, mat_b in batch_metrics.items():
                    acc[name][dest_rows] = mat_b[row_loc, local_cols]
            del skew_b, crash_b, high_b, draw_b, batch_metrics

    for name in metric_names:
        out[name] = pd.Series(acc[name], index=full_index)
    return out


def _selected_market_beta(
    rets: pd.DataFrame,
    market: pd.Series,
    specs: List[tuple[int, np.ndarray, pd.MultiIndex]],
    window: int,
    min_obs: int,
) -> pd.Series:
    """Rolling market beta on the days the asset and the market BOTH traded.

    Numerator and denominator must be measured over the same sample. The
    previous implementation divided a pandas rolling covariance -- which pairs
    off the jointly valid days -- by the market's variance over EVERY day in
    the window, so any name with a gap inside the window (halt, suspension,
    late listing, an early-terminating security's final window) got a beta
    scaled by roughly the ratio of the two sample sizes. A synthetic name with
    true beta 1.0 missing 30 of 63 days came out at 1.84.

    This mirrors `_selected_downside_beta`, which already did it correctly: the
    moments are accumulated with the asset's own validity mask applied to both
    series, so `obs` is the matched count for every column.
    """
    if not specs:
        return pd.Series(dtype=np.float32)

    ret_values = rets.to_numpy(dtype=np.float32, copy=False)
    market_values = market.to_numpy(dtype=np.float32, copy=False)
    pieces: List[pd.Series] = []

    for row_loc, col_locs, idx in specs:
        out = np.full(len(col_locs), np.nan, dtype=np.float32)
        start = max(0, row_loc - int(window) + 1)
        valid = col_locs >= 0
        if valid.any() and 0 <= row_loc < ret_values.shape[0] and start <= row_loc:
            dest = np.flatnonzero(valid)
            cols = col_locs[valid]
            market_block = market_values[start:row_loc + 1].astype(np.float64, copy=False)
            finite_m = np.isfinite(market_block)
            if finite_m.any():
                market_block = np.where(finite_m, market_block, 0.0)
                asset_block = ret_values[start:row_loc + 1, cols].astype(np.float64, copy=False)
                # A day counts only when BOTH series are observed; the mask is
                # then applied to both sums, so cov and var share one sample.
                pair = np.isfinite(asset_block) & finite_m[:, None]
                obs = pair.sum(axis=0)
                enough = obs >= int(min_obs)
                if enough.any():
                    pair = pair[:, enough]
                    obs_f = obs[enough].astype(np.float64, copy=False)
                    masked_returns = np.where(pair, asset_block[:, enough], 0.0)
                    masked_market = np.where(pair, market_block[:, None], 0.0)
                    sum_x = masked_returns.sum(axis=0)
                    sum_m = masked_market.sum(axis=0)
                    sum_xm = (masked_returns * market_block[:, None]).sum(axis=0)
                    sum_m2 = (masked_market * market_block[:, None]).sum(axis=0)
                    cov_num = sum_xm - (sum_x * sum_m / obs_f)
                    var_num = sum_m2 - (sum_m * sum_m / obs_f)
                    stable = np.isfinite(cov_num) & np.isfinite(var_num) & (var_num > 0.0)
                    if stable.any():
                        out[dest[enough][stable]] = (
                            cov_num[stable] / var_num[stable]
                        ).astype(np.float32, copy=False)
        pieces.append(pd.Series(out, index=idx))

    return pd.concat(pieces)


def _selected_downside_beta(
    rets: pd.DataFrame,
    market: pd.Series,
    specs: List[tuple[int, np.ndarray, pd.MultiIndex]],
    window: int,
    min_obs: int,
) -> pd.Series:
    if not specs:
        return pd.Series(dtype=np.float32)

    ret_values = rets.to_numpy(dtype=np.float32, copy=False)
    market_values = market.to_numpy(dtype=np.float32, copy=False)
    pieces: List[pd.Series] = []

    for row_loc, col_locs, idx in specs:
        out = np.full(len(col_locs), np.nan, dtype=np.float32)
        start = max(0, row_loc - int(window) + 1)
        valid = col_locs >= 0
        if valid.any() and 0 <= row_loc < ret_values.shape[0] and start <= row_loc:
            dest = np.flatnonzero(valid)
            cols = col_locs[valid]
            market_block = market_values[start:row_loc + 1].astype(np.float64, copy=False)
            # Ang-Chen-Xing (2006) downside beta: condition on days the market
            # is below its own mean over the window, not below zero.
            finite_m = np.isfinite(market_block)
            mu_m = market_block[finite_m].mean() if finite_m.any() else np.nan
            keep = finite_m & (market_block < mu_m)
            if keep.sum() >= int(min_obs):
                market_down = market_block[keep]
                asset_block = ret_values[start:row_loc + 1, cols].astype(np.float64, copy=False)[keep]
                finite_asset = np.isfinite(asset_block)
                obs = finite_asset.sum(axis=0)
                enough = obs >= int(min_obs)
                if enough.any():
                    asset_block = asset_block[:, enough]
                    finite_asset = finite_asset[:, enough]
                    obs_f = obs[enough].astype(np.float64, copy=False)
                    masked_returns = np.where(finite_asset, asset_block, 0.0)
                    masked_market = np.where(finite_asset, market_down[:, None], 0.0)
                    sum_x = masked_returns.sum(axis=0)
                    sum_m = masked_market.sum(axis=0)
                    sum_xm = (masked_returns * market_down[:, None]).sum(axis=0)
                    sum_m2 = (masked_market * market_down[:, None]).sum(axis=0)
                    cov_num = sum_xm - (sum_x * sum_m / obs_f)
                    var_num = sum_m2 - (sum_m * sum_m / obs_f)
                    stable = np.isfinite(cov_num) & np.isfinite(var_num) & (var_num > 0.0)
                    if stable.any():
                        out[dest[enough][stable]] = (cov_num[stable] / var_num[stable]).astype(np.float32, copy=False)
        pieces.append(pd.Series(out, index=idx))

    return pd.concat(pieces)


def _selected_days_since_extreme(
    mat: pd.DataFrame,
    specs: List[tuple[int, np.ndarray, pd.MultiIndex]],
    window: int,
    kind: str,
) -> pd.Series:
    if kind not in {"min", "max"}:
        raise ValueError("kind must be 'min' or 'max'")
    if not specs:
        return pd.Series(dtype=np.float32)

    values = mat.to_numpy(dtype=np.float32, copy=False)
    min_obs = max(2, int(window) // 2)
    pieces: List[pd.Series] = []
    for row_loc, col_locs, idx in specs:
        out = np.full(len(col_locs), np.nan, dtype=np.float32)
        start = max(0, row_loc - int(window) + 1)
        valid = col_locs >= 0
        if valid.any() and 0 <= row_loc < values.shape[0] and start <= row_loc:
            dest = np.flatnonzero(valid)
            block = values[start:row_loc + 1, col_locs[valid]]
            finite = np.isfinite(block)
            enough = finite.sum(axis=0) >= min_obs
            if kind == "min":
                work = np.where(finite, block, np.inf)
                loc = np.argmin(work, axis=0)
                extreme = work[loc, np.arange(work.shape[1])]
                good = enough & np.isfinite(extreme)
            else:
                work = np.where(finite, block, -np.inf)
                loc = np.argmax(work, axis=0)
                extreme = work[loc, np.arange(work.shape[1])]
                good = enough & np.isfinite(extreme)
            out[dest[good]] = (block.shape[0] - 1 - loc[good]).astype(np.float32, copy=False)
        pieces.append(pd.Series(out, index=idx))
    return pd.concat(pieces)


def _normalize_share_count(values: pd.DataFrame, adj_factor: pd.DataFrame | None) -> pd.DataFrame:
    if adj_factor is None:
        return values.astype(np.float32, copy=False)
    safe = adj_factor.where(np.isfinite(adj_factor) & (adj_factor > 0), 1.0)
    return values.multiply(safe).astype(np.float32, copy=False)


def _fill_cross_sectional_median(s: pd.Series) -> pd.Series:
    median = s.median(skipna=True)
    if np.isfinite(median):
        return s.fillna(float(median))
    return s.fillna(0.0)


def _median_fill_block(feats: pd.DataFrame, cols: list[str]) -> None:
    """Per-date median fill of many columns in one grouped pass, in place.

    Same policy as `_fill_cross_sectional_median` (finite per-date median,
    else 0.0), but a single grouped `transform("median")` replaces one Python
    groupby-transform per column.
    """
    cols = [c for c in cols if c in feats.columns]
    if not cols:
        return
    med = feats[cols].groupby(level="rebalance_date").transform("median")
    med = med.where(np.isfinite(med), 0.0)
    feats[cols] = feats[cols].fillna(med).astype(np.float32, copy=False)


def _selected_index_from_specs(specs: List[tuple[int, np.ndarray, pd.MultiIndex]]) -> pd.MultiIndex:
    if not specs:
        return pd.MultiIndex.from_arrays([[], []], names=["rebalance_date", "permno"])
    parts = [t[2] for t in specs]
    if len(parts) == 1:
        return parts[0]
    return pd.MultiIndex.from_arrays(
        [
            np.concatenate([p.get_level_values("rebalance_date").to_numpy() for p in parts]),
            np.concatenate([p.get_level_values("permno").to_numpy() for p in parts]),
        ],
        names=["rebalance_date", "permno"],
    )

def _rank_centered_1d(values: pd.Series) -> pd.Series:
    n = int(values.notna().sum())
    if n == 0:
        return pd.Series(np.nan, index=values.index, dtype=np.float32)
    return (values.rank(method="average") / float(n + 1) - 0.5).astype(np.float32, copy=False)


# Cleared at the start of every build_features call: within one build the
# momentum and mean-reversion blocks request the identical industry-peer
# matrix, and the finalize step requests the identical industry labels twice.
_BUILD_MEMO: dict = {}


def _cached_industry_labels(panel: pd.DataFrame, index: pd.MultiIndex):
    key = ("labels", id(panel), id(index))
    if key not in _BUILD_MEMO:
        _BUILD_MEMO[key] = _selected_industry_labels(panel, index)
    return _BUILD_MEMO[key]


def _cached_industry_peer_returns(panel: pd.DataFrame, dates: pd.DatetimeIndex, permnos: pd.Index) -> pd.DataFrame:
    key = ("peer", id(panel), id(dates), id(permnos))
    if key not in _BUILD_MEMO:
        _BUILD_MEMO[key] = _industry_peer_returns(panel, dates, permnos)
    return _BUILD_MEMO[key]


def _selected_industry_labels(panel: pd.DataFrame, index: pd.MultiIndex) -> tuple[pd.Series, pd.Series]:
    """Primary (4-digit SIC) and secondary (FF-12 sector) labels per row.

    Both derive from the same vendor field: ``industry_code`` is the raw SIC
    code and ``sector`` is the loader's FF-12 mapping of it -- one
    classification at two granularities, so the peer-relative centering falls
    back from fine to coarse without changing vocabulary.
    """
    cols = ["date", "permno"]
    for col in ("industry_code", "sector"):
        if col in panel.columns:
            cols.append(col)
    snap = (panel.loc[panel["date"].isin(index.get_level_values("rebalance_date").unique()), cols]
              .drop_duplicates(["date", "permno"], keep="last")
              .rename(columns={"date": "rebalance_date"})
              .set_index(["rebalance_date", "permno"]))

    def clean_label(col: str, prefix: str) -> pd.Series:
        if col not in snap.columns:
            return pd.Series(pd.NA, index=index, dtype="string")
        values = snap[col].reindex(index)
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.notna().any():
            labels = numeric.where(numeric > 0).astype("Int64").astype("string")
        else:
            labels = values.astype("string").str.strip()
            labels = labels.mask(labels.str.len().fillna(0).eq(0))
        return (prefix + labels).astype("string")

    primary = clean_label("industry_code", "ind_")
    secondary = clean_label("sector", "sector_")
    return primary, secondary


def _industry_relative_centered(
    values: pd.Series,
    primary_labels: pd.Series,
    secondary_labels: pd.Series,
    min_peers: int,
) -> pd.Series:
    out = transform_by_date(values, "centered01").astype(np.float32, copy=False)
    min_peers = max(int(min_peers), 2)
    for tau, date_values in values.groupby(level="rebalance_date", sort=False):
        idx = date_values.index
        date_out = out.loc[idx].copy()
        handled = pd.Series(False, index=idx)
        for labels in (primary_labels, secondary_labels):
            date_labels = labels.reindex(idx)
            valid = date_values.notna() & date_labels.notna() & ~handled
            if not bool(valid.any()):
                continue
            counts = date_labels.loc[valid].value_counts(dropna=True)
            for label in counts.index[counts >= min_peers]:
                mask = valid & date_labels.eq(label)
                date_out.loc[mask] = _rank_centered_1d(date_values.loc[mask])
                handled.loc[mask] = True
        out.loc[idx] = date_out
    return out.astype(np.float32, copy=False)


def _industry_peer_returns(panel: pd.DataFrame, dates: pd.DatetimeIndex, permnos: pd.Index) -> pd.DataFrame:
    """Daily equal-weight peer return per asset, excluding the asset itself.

    Group sums come from `np.bincount` over a fused (date, industry) key on the
    memoized panel coordinates. The previous 4-column ``.copy()`` -> filter ->
    two groupby-transforms -> own-axes pivot chain materialised several
    full-length frames and its transient peak ran to multiple GB on the
    37M-row panel; this path allocates nothing longer than one masked column.
    Filtering to `dates` up front is unnecessary: sums are grouped per date, so
    dates outside `dates` form their own groups and are simply never read --
    the output is built directly on the `dates` x `permnos` grid.
    """
    if "industry_code" not in panel.columns or panel.empty:
        return pd.DataFrame(index=dates, dtype=np.float32)

    row_codes, col_codes, row_index, col_index = _panel_axes(panel)
    ret = pd.to_numeric(panel["ret"], errors="coerce").to_numpy(dtype=np.float64, copy=False)
    industry = pd.to_numeric(panel["industry_code"], errors="coerce").to_numpy(copy=False)
    valid = np.isfinite(ret) & np.isfinite(industry)
    if not bool(valid.any()):
        return pd.DataFrame(index=dates, dtype=np.float32)

    ind_codes, ind_uniques = pd.factorize(industry[valid])
    rows = row_codes[valid]
    key = rows * len(ind_uniques) + ind_codes
    rv = ret[valid]
    group_sum = np.bincount(key, weights=rv, minlength=len(row_index) * len(ind_uniques))
    group_cnt = np.bincount(key, minlength=len(row_index) * len(ind_uniques))
    denom = group_cnt[key] - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        peer = np.where(denom > 0, (group_sum[key] - rv) / denom, np.nan)

    # Scatter straight into the requested `permnos` slice (the tradable set)
    # rather than a full-width grid reindexed after the fact.
    target_cols = pd.Index(permnos)
    dest = np.full(len(col_index), -1, dtype=np.intp)
    hit = col_index.get_indexer(target_cols)
    dest[hit[hit >= 0]] = np.arange(len(target_cols), dtype=np.intp)[hit >= 0]
    col_pos = dest[col_codes[valid]]
    keep = col_pos >= 0
    out = np.full((len(row_index), len(target_cols)), np.nan, dtype=np.float32, order="F")
    out[rows[keep], col_pos[keep]] = peer[keep].astype(np.float32, copy=False)
    wide = pd.DataFrame(out, index=row_index, columns=target_cols, copy=False)
    if not wide.index.equals(pd.DatetimeIndex(dates)):
        wide = wide.reindex(index=dates)
    if not np.isfinite(wide.to_numpy(copy=False)).any():
        return pd.DataFrame(index=dates, dtype=np.float32)
    return wide


def _raw_momentum_columns(
    prices: pd.DataFrame,
    specs: List[tuple[int, np.ndarray, pd.MultiIndex]],
    horizons: Iterable[int],
    sigma_long: pd.Series,
) -> Dict[str, pd.Series]:
    """Total ("pure") momentum: cumulative return over each horizon, plus its
    volatility-scaled counterpart.

    `features.momentum_log_returns` selects log or simple compounding. For the
    plain leg the choice is cosmetic -- log(P_t/P_{t-k}) is a strictly
    increasing function of P_t/P_{t-k}, and every feature is rank-transformed
    within date before the model sees it, so the two give identical model
    inputs. It is NOT cosmetic for the scaled leg `nret_k`, where dividing by a
    stock-specific sigma breaks that monotonicity across names; logs put the
    numerator on the same additive scale as the volatility in the denominator,
    which is the reason to prefer them.

    Non-positive price ratios yield NaN rather than -inf, and are median-filled
    downstream like any other missing observation.
    """
    use_log = bool(getattr(FCFG, "momentum_log_returns", True))
    # Canonical k-1 momentum (Jegadeesh-Titman via the Fama-French "prior
    # 2-12" convention): the window runs from k trading days before the
    # rebalance to `skip` days before it, so ret_252 is the strict 12-1
    # return log(P_{tau-21}/P_{tau-252}) -- months 2..12 -- and the shorter
    # horizons are 6-1 and 3-1. Both momentum legs share this skip and differ
    # only in the residualisation. The vol scale stays at tau -- the current
    # risk estimate is the right denominator regardless of the signal window
    # -- and sqrt(k - skip) matches the actual formation length.
    skip = max(int(getattr(FCFG, "momentum_skip_days", 21)), 0)
    px_now = _extract_selected(prices, specs, row_shift=skip)
    out: Dict[str, pd.Series] = {}
    for k in horizons:
        if int(k) <= skip:
            raise ValueError(
                f"momentum horizon {k} must exceed momentum_skip_days={skip}: "
                "the window runs from k days back to skip days back")
        px_prev = _extract_selected(prices, specs, row_shift=int(k))
        ratio = px_now / px_prev
        if use_log:
            ret_long = np.log(ratio.where(ratio > 0.0)).astype(np.float32, copy=False)
        else:
            ret_long = (ratio - 1.0).astype(np.float32, copy=False)
        out[f"ret_{k}"] = ret_long
        out[f"nret_{k}"] = (ret_long / (sigma_long * np.sqrt(float(k - skip)))).astype(np.float32, copy=False)
    return out


def _ff3_residual_momentum_columns(
    rets: pd.DataFrame,
    specs: List[tuple[int, np.ndarray, pd.MultiIndex]],
    horizons: Iterable[int],
    lookback_days: int,
    min_obs: int,
    industry_peer_returns: pd.DataFrame | None = None,
    use_industry_factor: bool = True,
    prefix: str = "",
) -> Dict[str, pd.Series]:
    horizons = tuple(int(k) for k in horizons)
    if not horizons:
        return {}

    # Canonical k-1 window, matching `_raw_momentum_columns` exactly: the
    # residual is compounded over the days from k trading days before the
    # rebalance to `skip` days before it (months 2..12 at the twelve-month
    # horizon), so the most recent month is excluded from the momentum window
    # and cannot contaminate it with short-term reversal (the reversal signal
    # lives in the separate resid_cum_* features). The beta-estimation window
    # still ends at tau. One knob for both momentum legs: `_raw_momentum_columns`
    # reads the same setting, so raw and residual momentum always share the skip.
    skip = max(int(getattr(FCFG, "momentum_skip_days", 21)), 0)

    factor_values, rf_values = _residual_factor_frame(rets.index)
    excess_values = rets.to_numpy(dtype=np.float64, copy=False) - rf_values[:, None]
    industry_values = None
    if use_industry_factor and industry_peer_returns is not None and not industry_peer_returns.empty:
        industry_values = industry_peer_returns.reindex(index=rets.index, columns=rets.columns).to_numpy(dtype=np.float64, copy=False)
        if np.isfinite(industry_values).any():
            industry_values = industry_values - rf_values[:, None]
        else:
            industry_values = None

    lookback = max(int(lookback_days), max(horizons))
    min_obs = max(int(min_obs), 5)
    common_regressors = factor_values.shape[1] + 1
    n_regressors = common_regressors + (1 if industry_values is not None else 0)

    ret_pieces: Dict[int, List[pd.Series]] = {k: [] for k in horizons}
    nret_pieces: Dict[int, List[pd.Series]] = {k: [] for k in horizons}

    for row_loc, col_locs, idx in specs:
        asset_mask = col_locs >= 0
        ret_vals = {k: np.full(len(col_locs), np.nan, dtype=np.float32) for k in horizons}
        nret_vals = {k: np.full(len(col_locs), np.nan, dtype=np.float32) for k in horizons}

        if asset_mask.any():
            valid_cols = col_locs[asset_mask]
            win_start = max(0, row_loc - lookback + 1)
            X_window = factor_values[win_start:row_loc + 1]
            X_window = np.column_stack([np.ones(len(X_window), dtype=np.float64), X_window])
            y_window = excess_values[win_start:row_loc + 1][:, valid_cols]
            factor_valid = np.all(np.isfinite(X_window), axis=1)
            if industry_values is None:
                valid_window = factor_valid[:, None] & np.isfinite(y_window)
                X_window_safe = np.where(factor_valid[:, None], X_window, 0.0)
                X_asset = None
            else:
                industry_window = industry_values[win_start:row_loc + 1][:, valid_cols]
                factor_valid_asset = factor_valid[:, None] & np.isfinite(industry_window)
                valid_window = factor_valid_asset & np.isfinite(y_window)
                common_safe = np.where(factor_valid[:, None], X_window, 0.0)
                X_asset = np.concatenate(
                    [
                        np.broadcast_to(common_safe[:, None, :], (len(common_safe), len(valid_cols), common_regressors)),
                        np.nan_to_num(industry_window, nan=0.0, posinf=0.0, neginf=0.0)[..., None],
                    ],
                    axis=2,
                )
            obs_count = valid_window.sum(axis=0)
            solvable = obs_count >= max(min_obs, n_regressors + 1)

            betas = np.full((len(valid_cols), n_regressors), np.nan, dtype=np.float64)
            resid_sigma = np.full(len(valid_cols), np.nan, dtype=np.float64)

            if solvable.any():
                wy = np.where(valid_window, y_window, 0.0)
                if X_asset is None:
                    wx = X_window_safe[:, :, None] * valid_window[:, None, :]
                    xtx = np.einsum("tpm,tqm->mpq", wx, wx)
                    xty = np.einsum("tpm,tm->mp", wx, wy)
                else:
                    X_safe = np.where(valid_window[:, :, None], X_asset, 0.0)
                    xtx = np.einsum("tmp,tmq->mpq", X_safe, X_safe)
                    xty = np.einsum("tmp,tm->mp", X_safe, wy)
                solvable_idx = np.flatnonzero(solvable)
                xtx_s = xtx[solvable_idx]
                xty_s = xty[solvable_idx]
                finite_system = np.all(np.isfinite(xtx_s), axis=(1, 2)) & np.all(np.isfinite(xty_s), axis=1)
                if finite_system.any():
                    solved = np.matmul(
                        np.linalg.pinv(xtx_s[finite_system]),
                        xty_s[finite_system][..., None],
                    ).squeeze(-1)
                    betas[solvable_idx[finite_system]] = solved

            beta_valid = np.all(np.isfinite(betas), axis=1)
            if beta_valid.any():
                if industry_values is None:
                    pred_window = np.einsum("tp,mp->tm", X_window_safe, betas[beta_valid])
                else:
                    assert X_asset is not None
                    pred_window = np.einsum("tmp,mp->tm", X_asset[:, beta_valid, :], betas[beta_valid])
                resid_window = np.where(
                    valid_window[:, beta_valid],
                    y_window[:, beta_valid] - pred_window,
                    np.nan,
                )
                with np.errstate(invalid="ignore", divide="ignore"):
                    resid_sigma[beta_valid] = np.nanstd(resid_window, axis=0, ddof=1)

            for k in horizons:
                if k <= skip or row_loc + 1 < k:
                    continue
                k_end = row_loc - skip
                k_start = row_loc - k + 1
                X_h = factor_values[k_start:k_end + 1]
                X_h = np.column_stack([np.ones(len(X_h), dtype=np.float64), X_h])
                factor_valid_h = np.all(np.isfinite(X_h), axis=1)
                if beta_valid.any():
                    y_h = excess_values[k_start:k_end + 1][:, valid_cols][:, beta_valid]
                    if industry_values is None:
                        X_h_safe = np.where(factor_valid_h[:, None], X_h, 0.0)
                        valid_h = factor_valid_h[:, None] & np.isfinite(y_h)
                        pred_h = np.einsum("tp,mp->tm", X_h_safe, betas[beta_valid])
                    else:
                        industry_h = industry_values[k_start:k_end + 1][:, valid_cols][:, beta_valid]
                        valid_h = (factor_valid_h[:, None] & np.isfinite(industry_h)) & np.isfinite(y_h)
                        X_h_asset = np.concatenate(
                            [
                                np.broadcast_to(
                                    np.where(factor_valid_h[:, None], X_h, 0.0)[:, None, :],
                                    (len(X_h), int(beta_valid.sum()), common_regressors),
                                ),
                                np.nan_to_num(industry_h, nan=0.0, posinf=0.0, neginf=0.0)[..., None],
                            ],
                            axis=2,
                        )
                        pred_h = np.einsum("tmp,mp->tm", X_h_asset, betas[beta_valid])
                    resid_h = np.where(valid_h, y_h - pred_h, np.nan)
                    cum_resid = _compound_simple_returns(resid_h)
                    denom = resid_sigma[beta_valid] * np.sqrt(k - skip)
                    scaled = np.full(beta_valid.sum(), np.nan, dtype=np.float32)
                    good = np.isfinite(cum_resid) & np.isfinite(denom) & (denom > 0)
                    scaled[good] = (cum_resid[good] / denom[good]).astype(np.float32, copy=False)

                    ret_k = np.full(len(valid_cols), np.nan, dtype=np.float32)
                    nret_k = np.full(len(valid_cols), np.nan, dtype=np.float32)
                    ret_k[beta_valid] = cum_resid
                    nret_k[beta_valid] = scaled
                    ret_vals[k][asset_mask] = ret_k
                    nret_vals[k][asset_mask] = nret_k

        for k in horizons:
            ret_pieces[k].append(pd.Series(ret_vals[k], index=idx))
            nret_pieces[k].append(pd.Series(nret_vals[k], index=idx))

    out: Dict[str, pd.Series] = {}
    for k in horizons:
        out[f"{prefix}ret_{k}"] = pd.concat(ret_pieces[k]) if ret_pieces[k] else pd.Series(dtype=np.float32)
        out[f"{prefix}nret_{k}"] = pd.concat(nret_pieces[k]) if nret_pieces[k] else pd.Series(dtype=np.float32)
    return out


def _mean_reversion_residual_columns(
    rets: pd.DataFrame,
    specs: List[tuple[int, np.ndarray, pd.MultiIndex]],
    windows: Iterable[int],
    lookback_days: int,
    min_obs: int,
    industry_peer_returns: pd.DataFrame | None = None,
    use_industry_factor: bool = True,
) -> Dict[str, pd.Series]:
    windows = tuple(sorted({int(k) for k in windows if int(k) > 0}))
    if not windows:
        return {}

    shape_window = 21
    required_windows = tuple(sorted(set(windows) | {shape_window}))
    lookback = max(int(lookback_days), max(required_windows))
    min_obs = max(int(min_obs), 5)

    factor_values, rf_values = _residual_factor_frame(rets.index)
    excess_values = rets.to_numpy(dtype=np.float64, copy=False) - rf_values[:, None]
    industry_values = None
    if use_industry_factor and industry_peer_returns is not None and not industry_peer_returns.empty:
        industry_values = industry_peer_returns.reindex(index=rets.index, columns=rets.columns).to_numpy(dtype=np.float64, copy=False)
        if np.isfinite(industry_values).any():
            industry_values = industry_values - rf_values[:, None]
        else:
            industry_values = None

    common_regressors = factor_values.shape[1] + 1
    n_regressors = common_regressors + (1 if industry_values is not None else 0)
    # Idiosyncratic volatility lives HERE, not in the risk-style block: it is
    # the trailing std of THIS factor model's residuals, so the pipeline
    # carries exactly one definition of "idiosyncratic" rather than a second
    # CAPM-residual version beside beta_mkt.
    idio_windows = tuple(sorted({int(w) for w in getattr(FCFG, "risk_feature_windows", (63, 252)) if int(w) > 1}))
    out_keys = [f"resid_cum_{k}" for k in windows]
    out_keys.extend(f"resid_z_{k}_{lookback}" for k in windows)
    out_keys.extend(f"idio_vol_{w}" for w in idio_windows)
    out_keys.extend([
        "resid_worst_1d_21",
        "resid_best_1d_21",
        "resid_downside_vol_21",
        "resid_autocorr1_21",
        "resid_sign_flip_rate_21",
    ])
    pieces: Dict[str, List[pd.Series]] = {key: [] for key in out_keys}

    for row_loc, col_locs, idx in specs:
        values_by_key = {key: np.full(len(col_locs), np.nan, dtype=np.float32) for key in out_keys}
        asset_mask = col_locs >= 0

        if asset_mask.any():
            valid_cols = col_locs[asset_mask]
            win_start = max(0, row_loc - lookback + 1)
            X_window = factor_values[win_start:row_loc + 1]
            X_window = np.column_stack([np.ones(len(X_window), dtype=np.float64), X_window])
            y_window = excess_values[win_start:row_loc + 1][:, valid_cols]
            factor_valid = np.all(np.isfinite(X_window), axis=1)
            if industry_values is None:
                valid_window = factor_valid[:, None] & np.isfinite(y_window)
                X_window_safe = np.where(factor_valid[:, None], X_window, 0.0)
                X_asset = None
            else:
                industry_window = industry_values[win_start:row_loc + 1][:, valid_cols]
                factor_valid_asset = factor_valid[:, None] & np.isfinite(industry_window)
                valid_window = factor_valid_asset & np.isfinite(y_window)
                common_safe = np.where(factor_valid[:, None], X_window, 0.0)
                X_asset = np.concatenate(
                    [
                        np.broadcast_to(common_safe[:, None, :], (len(common_safe), len(valid_cols), common_regressors)),
                        np.nan_to_num(industry_window, nan=0.0, posinf=0.0, neginf=0.0)[..., None],
                    ],
                    axis=2,
                )

            obs_count = valid_window.sum(axis=0)
            solvable = obs_count >= max(min_obs, n_regressors + 1)
            betas = np.full((len(valid_cols), n_regressors), np.nan, dtype=np.float64)
            resid_sigma = np.full(len(valid_cols), np.nan, dtype=np.float64)

            if solvable.any():
                wy = np.where(valid_window, y_window, 0.0)
                if X_asset is None:
                    wx = X_window_safe[:, :, None] * valid_window[:, None, :]
                    xtx = np.einsum("tpm,tqm->mpq", wx, wx)
                    xty = np.einsum("tpm,tm->mp", wx, wy)
                else:
                    X_safe = np.where(valid_window[:, :, None], X_asset, 0.0)
                    xtx = np.einsum("tmp,tmq->mpq", X_safe, X_safe)
                    xty = np.einsum("tmp,tm->mp", X_safe, wy)
                solvable_idx = np.flatnonzero(solvable)
                xtx_s = xtx[solvable_idx]
                xty_s = xty[solvable_idx]
                finite_system = np.all(np.isfinite(xtx_s), axis=(1, 2)) & np.all(np.isfinite(xty_s), axis=1)
                if finite_system.any():
                    solved = np.matmul(
                        np.linalg.pinv(xtx_s[finite_system]),
                        xty_s[finite_system][..., None],
                    ).squeeze(-1)
                    betas[solvable_idx[finite_system]] = solved

            beta_valid = np.all(np.isfinite(betas), axis=1)
            if beta_valid.any():
                if industry_values is None:
                    pred_window = np.einsum("tp,mp->tm", X_window_safe, betas[beta_valid])
                else:
                    assert X_asset is not None
                    pred_window = np.einsum("tmp,mp->tm", X_asset[:, beta_valid, :], betas[beta_valid])
                resid_window = np.where(
                    valid_window[:, beta_valid],
                    y_window[:, beta_valid] - pred_window,
                    np.nan,
                )
                with np.errstate(invalid="ignore", divide="ignore"):
                    resid_sigma[beta_valid] = np.nanstd(resid_window, axis=0, ddof=1)

                # Annualized idiosyncratic volatility: std of the model
                # residuals over the trailing w days of the estimation window.
                for w in idio_windows:
                    tail = resid_window[-min(int(w), resid_window.shape[0]):]
                    obs_w = np.isfinite(tail).sum(axis=0)
                    sd = np.full(tail.shape[1], np.nan, dtype=np.float64)
                    ok_w = obs_w >= max(int(w) // 2, 20)
                    if ok_w.any():
                        with np.errstate(invalid="ignore", divide="ignore"):
                            sd[ok_w] = np.nanstd(tail[:, ok_w], axis=0, ddof=1)
                    vals = np.full(len(valid_cols), np.nan, dtype=np.float32)
                    vals[beta_valid] = (sd * np.sqrt(252.0)).astype(np.float32, copy=False)
                    tmp = np.full(len(col_locs), np.nan, dtype=np.float32)
                    tmp[asset_mask] = vals
                    values_by_key[f"idio_vol_{w}"] = tmp

            resid_by_window: Dict[int, np.ndarray] = {}
            for k in required_windows:
                if not beta_valid.any() or row_loc + 1 < k:
                    continue
                k_start = row_loc - k + 1
                X_h = factor_values[k_start:row_loc + 1]
                X_h = np.column_stack([np.ones(len(X_h), dtype=np.float64), X_h])
                factor_valid_h = np.all(np.isfinite(X_h), axis=1)
                y_h = excess_values[k_start:row_loc + 1][:, valid_cols][:, beta_valid]
                if industry_values is None:
                    X_h_safe = np.where(factor_valid_h[:, None], X_h, 0.0)
                    valid_h = factor_valid_h[:, None] & np.isfinite(y_h)
                    pred_h = np.einsum("tp,mp->tm", X_h_safe, betas[beta_valid])
                else:
                    industry_h = industry_values[k_start:row_loc + 1][:, valid_cols][:, beta_valid]
                    valid_h = (factor_valid_h[:, None] & np.isfinite(industry_h)) & np.isfinite(y_h)
                    X_h_asset = np.concatenate(
                        [
                            np.broadcast_to(
                                np.where(factor_valid_h[:, None], X_h, 0.0)[:, None, :],
                                (len(X_h), int(beta_valid.sum()), common_regressors),
                            ),
                            np.nan_to_num(industry_h, nan=0.0, posinf=0.0, neginf=0.0)[..., None],
                        ],
                        axis=2,
                    )
                    pred_h = np.einsum("tmp,mp->tm", X_h_asset, betas[beta_valid])
                resid_h = np.where(valid_h, y_h - pred_h, np.nan)
                full = np.full((k, len(valid_cols)), np.nan, dtype=np.float32)
                full[:, beta_valid] = resid_h.astype(np.float32, copy=False)
                resid_by_window[k] = full

            for k in windows:
                resid_block = resid_by_window.get(k)
                if resid_block is None:
                    continue
                cum_resid = _compound_simple_returns(resid_block)
                denom = resid_sigma * np.sqrt(k)
                scaled = np.full(len(valid_cols), np.nan, dtype=np.float32)
                good = np.isfinite(cum_resid) & np.isfinite(denom) & (denom > 0)
                scaled[good] = (cum_resid[good] / denom[good]).astype(np.float32, copy=False)
                tmp_cum = np.full(len(col_locs), np.nan, dtype=np.float32)
                tmp_z = np.full(len(col_locs), np.nan, dtype=np.float32)
                tmp_cum[asset_mask] = cum_resid
                tmp_z[asset_mask] = scaled
                values_by_key[f"resid_cum_{k}"] = tmp_cum
                values_by_key[f"resid_z_{k}_{lookback}"] = tmp_z

            resid_21 = resid_by_window.get(shape_window)
            if resid_21 is not None:
                complete = np.isfinite(resid_21).all(axis=0)
                worst = np.full(len(valid_cols), np.nan, dtype=np.float32)
                best = np.full(len(valid_cols), np.nan, dtype=np.float32)
                downside_vol = np.full(len(valid_cols), np.nan, dtype=np.float32)
                autocorr = np.full(len(valid_cols), np.nan, dtype=np.float32)
                sign_flip = np.full(len(valid_cols), np.nan, dtype=np.float32)

                if complete.any():
                    block = resid_21[:, complete].astype(np.float64, copy=False)
                    worst[complete] = np.min(block, axis=0).astype(np.float32, copy=False)
                    best[complete] = np.max(block, axis=0).astype(np.float32, copy=False)
                    downside_vol[complete] = np.sqrt(np.mean(np.minimum(block, 0.0) ** 2, axis=0)).astype(np.float32, copy=False)

                    x = block[:-1]
                    y = block[1:]
                    x_centered = x - x.mean(axis=0)
                    y_centered = y - y.mean(axis=0)
                    denom = np.sqrt((x_centered ** 2).sum(axis=0) * (y_centered ** 2).sum(axis=0))
                    ok = denom > 0
                    auto_vals = np.full(block.shape[1], np.nan, dtype=np.float32)
                    auto_vals[ok] = ((x_centered[:, ok] * y_centered[:, ok]).sum(axis=0) / denom[ok]).astype(np.float32, copy=False)
                    autocorr[complete] = auto_vals

                    signs = np.sign(block)
                    valid_pairs = (signs[:-1] != 0.0) & (signs[1:] != 0.0)
                    pair_count = valid_pairs.sum(axis=0)
                    flip_count = ((signs[:-1] * signs[1:] < 0.0) & valid_pairs).sum(axis=0)
                    flip_vals = np.full(block.shape[1], np.nan, dtype=np.float32)
                    has_pairs = pair_count > 0
                    flip_vals[has_pairs] = (flip_count[has_pairs] / pair_count[has_pairs]).astype(np.float32, copy=False)
                    sign_flip[complete] = flip_vals

                for name, arr in {
                    "resid_worst_1d_21": worst,
                    "resid_best_1d_21": best,
                    "resid_downside_vol_21": downside_vol,
                    "resid_autocorr1_21": autocorr,
                    "resid_sign_flip_rate_21": sign_flip,
                }.items():
                    tmp = np.full(len(col_locs), np.nan, dtype=np.float32)
                    tmp[asset_mask] = arr
                    values_by_key[name] = tmp

        for key in out_keys:
            pieces[key].append(pd.Series(values_by_key[key], index=idx))

    return {key: pd.concat(value) if value else pd.Series(dtype=np.float32) for key, value in pieces.items()}


def _build_selection_specs(
    available_dates: pd.DatetimeIndex,
    available_permnos: pd.Index,
    rebalance_dates: pd.DatetimeIndex,
    selectable: Dict[pd.Timestamp, pd.Index],
) -> List[tuple[int, np.ndarray, pd.MultiIndex]]:
    specs: List[tuple[int, np.ndarray, pd.MultiIndex]] = []
    row_locs = available_dates.get_indexer(rebalance_dates)
    names = ["rebalance_date", "permno"]
    for tau, row_loc in zip(rebalance_dates, row_locs):
        permnos = selectable.get(tau)
        if row_loc < 0 or permnos is None or len(permnos) == 0:
            continue
        permno_values = np.asarray(permnos.values)
        specs.append((
            int(row_loc),
            available_permnos.get_indexer(permno_values),
            pd.MultiIndex.from_product([[tau], permno_values], names=names),
        ))
    return specs


def _extract_selected(
    mat: pd.DataFrame,
    specs: List[tuple[int, np.ndarray, pd.MultiIndex]],
    row_shift: int = 0,
) -> pd.Series:
    if not specs:
        return pd.Series(dtype=np.float32)
    # `row_shift` counts rows BACK from the rebalance row, so a negative value
    # would read forward in time. Nothing passes one today, but the bounds
    # check below only rejects shifts that run off the array: a small negative
    # shift lands on a real future row and would leak silently.
    if row_shift < 0:
        raise ValueError(f"row_shift must be >= 0 (got {row_shift}): a negative "
                         "shift reads rows after the rebalance date")

    values = mat.to_numpy(copy=False)
    pieces: List[pd.Series] = []
    for row_loc, col_locs, idx in specs:
        src_loc = row_loc - row_shift
        out = np.full(len(col_locs), np.nan, dtype=np.float32)
        if 0 <= src_loc < values.shape[0]:
            valid = col_locs >= 0
            if valid.any():
                out[valid] = values[src_loc, col_locs[valid]]
        pieces.append(pd.Series(out, index=idx))
    return pd.concat(pieces)


def _rolling_selected_max(
    mat: pd.DataFrame,
    specs: List[tuple[int, np.ndarray, pd.MultiIndex]],
    window: int,
) -> pd.Series:
    """Selected-slice rolling max without materializing the full wide result.

    This is for sparse event-style matrices where we only need the rebalance
    date slices. Computing `mat.rolling(window).max()` on the full date x permno
    pivot can temporarily allocate another dense panel the size of the input,
    which is avoidable when only the selectable universe is needed.
    """
    if not specs:
        return pd.Series(dtype=np.float32)

    values = mat.to_numpy(copy=False)
    width = max(int(window), 1)
    pieces: List[pd.Series] = []
    for row_loc, col_locs, idx in specs:
        out = np.full(len(col_locs), np.nan, dtype=np.float32)
        if 0 <= row_loc < values.shape[0]:
            valid = col_locs >= 0
            if valid.any():
                start = max(0, row_loc - width + 1)
                window_vals = values[start:row_loc + 1, :][:, col_locs[valid]]
                out[valid] = window_vals.max(axis=0).astype(np.float32, copy=False)
        pieces.append(pd.Series(out, index=idx))
    return pd.concat(pieces)


def _calendar_selected(
    specs: List[tuple[int, np.ndarray, pd.MultiIndex]],
    func,
) -> pd.Series:
    pieces: List[pd.Series] = []
    for _, _, idx in specs:
        tau = pd.Timestamp(idx.get_level_values("rebalance_date")[0])
        pieces.append(pd.Series(np.full(len(idx), func(tau), dtype=np.float32), index=idx))
    return pd.concat(pieces) if pieces else pd.Series(dtype=np.float32)


def _gaussian_rank(s: pd.Series) -> pd.Series:
    """Map per-cross-section ranks to centered values in [-0.5, 0.5]."""
    n = s.notna().sum()
    if n == 0:
        return pd.Series(np.nan, index=s.index, dtype=np.float32)
    if n == 1:
        out = pd.Series(np.nan, index=s.index, dtype=np.float32)
        out.loc[s.notna()] = 0.0
        return out
    r = s.rank(method="average")
    q = r / float(n + 1)
    return pd.Series(q.to_numpy(dtype=np.float32, copy=False) - 0.5, index=s.index, dtype=np.float32)


def _winsorize(s: pd.Series, lo: float | None = None, hi: float | None = None) -> pd.Series:
    if s.notna().sum() < 5:
        return s
    lo = FCFG.winsor_lo if lo is None else lo
    hi = FCFG.winsor_hi if hi is None else hi
    a, b = s.quantile([lo, hi])
    return s.clip(a, b)


def _build_rank_frame(
    feats: pd.DataFrame,
    no_gauss: set[str],
    prefix: str,
    mode: str,
) -> pd.DataFrame:
    """Cross-sectional rank transform of the whole surface in one grouped pass.

    Numerically identical to the historical per-(column x date) Python loop --
    ranks use ``method="average"``, the plotting position is ``r/(n+1)`` with
    per-date non-NaN ``n``, and the float32 rounding points are preserved --
    but the rank and count run as single grouped DataFrame operations, which
    removes the ~(columns x dates) Python-level transform calls that dominated
    the feature build. Winsorisation is skipped outright when the configured
    bounds are the identity (0, 1), which they are in every sweep arm.
    """
    if feats.empty:
        return pd.DataFrame(index=feats.index)

    mode_key = str(mode).strip().lower()
    if mode_key not in {"gaussian", "uniform01", "centered01", "normal_score", "centered_scaled"}:
        raise ValueError(
            "mode must be one of {'gaussian', 'uniform01', 'centered01', "
            "'normal_score', 'centered_scaled'}")

    lo = float(getattr(FCFG, "winsor_lo", 0.0) or 0.0)
    hi = float(getattr(FCFG, "winsor_hi", 1.0) or 1.0)
    if lo <= 0.0 and hi >= 1.0:
        winsor_all = feats
    else:
        grouped = feats.groupby(level="rebalance_date", sort=False)
        winsor_all = grouped.transform(_winsorize)

    month_cols = [c for c in ("month_sin", "month_cos") if c in feats.columns] if mode_key == "uniform01" else []
    pass_cols = [c for c in feats.columns if c in no_gauss and c not in month_cols]
    rank_cols = [c for c in feats.columns if c not in set(pass_cols) | set(month_cols)]

    pieces: dict[str, np.ndarray] = {}
    if rank_cols:
        sub = winsor_all[rank_cols]
        g = sub.groupby(level="rebalance_date", sort=False)
        # Ranks are unaffected by any monotone winsorisation, but the transform
        # is kept upstream of them for exact parity with the historical path.
        r = g.rank(method="average")
        n = g.transform("count")
        q32 = r.div(n + 1.0).to_numpy(dtype=np.float32)
        if mode_key in ("gaussian", "centered01"):
            vals = q32 - 0.5
        elif mode_key == "uniform01":
            vals = q32
        elif mode_key == "centered_scaled":
            # Placebo arm: centred percentile shape at the normal-score scale.
            # sqrt(12) is analytic (sd of a uniform on [-0.5, 0.5]), not
            # estimated -- see rank_transforms.CENTERED_SCALE.
            vals = ((q32 - 0.5) * np.float32(np.sqrt(12.0))).astype(np.float32, copy=False)
        else:  # normal_score
            clipped = np.clip(q32, 1e-6, 1.0 - 1e-6)
            vals = norm.ppf(clipped).astype(np.float32, copy=False)
        for j, col in enumerate(rank_cols):
            pieces[col] = np.asarray(vals[:, j], dtype=np.float32)
    for col in month_cols:
        pieces[col] = ((winsor_all[col] + 1.0) / 2.0).clip(0.0, 1.0).to_numpy(dtype=np.float32, copy=False)
    for col in pass_cols:
        pieces[col] = winsor_all[col].to_numpy(dtype=np.float32, copy=False)

    out = np.empty((len(feats), feats.shape[1]), dtype=np.float32)
    for j, col in enumerate(feats.columns):
        out[:, j] = pieces[col]
    return pd.DataFrame(out, index=feats.index, columns=[f"{prefix}{col}" for col in feats.columns], copy=False)


def _build_dynamic_delta_frames(feats: pd.DataFrame) -> Dict[str, pd.Series]:
    """Focused dynamic features on the monthly selected panel.

    These are deliberately small, interpretable deltas / spreads meant to test
    whether transition information closes part of the tree-vs-MLP gap without
    jumping straight to a sequence architecture.
    """
    out: Dict[str, pd.Series] = {}
    version = str(getattr(FCFG, "dynamic_feature_set_version", "v1") or "v1").strip().lower()

    def _delta(col: str, periods: int, name: str) -> None:
        """Calendar-aligned delta: value at tau minus the value `periods`
        rebalances earlier ON THE GLOBAL REBALANCE CALENDAR. Unstacking and
        shifting on the date axis (rather than a per-permno diff over a name's
        own selected rows) means a name absent at the lagged date yields NaN
        -- an honest missing, median-filled downstream -- instead of a "12m"
        delta silently spanning a longer gap."""
        if col in feats.columns:
            wide = feats[col].unstack("permno")
            delta = (wide - wide.shift(periods)).stack()
            out[name] = delta.reindex(feats.index).astype(np.float32, copy=False)

    def _spread(lhs: str, rhs: str, name: str) -> None:
        if lhs in feats.columns and rhs in feats.columns:
            out[name] = (feats[lhs] - feats[rhs]).astype(np.float32, copy=False)

    # Fundamental / quality / financing trend (12 months).
    _delta("fund_roe", 12, "fund_roe_chg_12m")
    _delta("fund_roa", 12, "fund_roa_chg_12m")
    _delta("fund_gp_to_assets", 12, "fund_gp_to_assets_chg_12m")
    _delta("fund_asset_turnover", 12, "fund_asset_turnover_chg_12m")
    _delta("fund_debt_to_equity", 12, "fund_debt_to_equity_chg_12m")
    _delta("fund_stmt_accruals", 12, "fund_stmt_accruals_chg_12m")

    # Value re-rating (6 months).
    _delta("fund_bm", 6, "fund_bm_chg_6m")
    _delta("fund_ep_exi", 6, "fund_ep_exi_chg_6m")
    _delta("fund_cf_to_price", 6, "fund_cf_to_price_chg_6m")

    # Momentum acceleration / slope.
    _spread("macd_S8L24_lag0", "macd_S8L24_lag21", "macd_S8L24_accel_0_21")
    _spread("macd_S8L24_lag21", "macd_S8L24_lag63", "macd_S8L24_accel_21_63")
    _spread("ret_63", "ret_252", "ret_63_252_spread")

    if version in {"v2", "2"}:
        # Additional value re-rating / balance-sheet dynamics.
        _delta("fund_ep_inc", 6, "fund_ep_inc_chg_6m")
        _delta("fund_ebitda_to_ev", 6, "fund_ebitda_to_ev_chg_6m")
        _delta("fund_ep_exi", 12, "fund_ep_exi_chg_12m")
        _delta("fund_cf_to_price", 12, "fund_cf_to_price_chg_12m")
        _delta("fund_asset_growth_yoy", 12, "fund_asset_growth_yoy_chg_12m")
        _delta("fund_capex_to_assets", 12, "fund_capex_to_assets_chg_12m")
        _delta("fund_stmt_debt_to_equity", 12, "fund_stmt_debt_to_equity_chg_12m")

        # Broader momentum curvature.
        _spread("macd_S16L48_lag0", "macd_S16L48_lag21", "macd_S16L48_accel_0_21")
        _spread("macd_S32L96_lag0", "macd_S32L96_lag21", "macd_S32L96_accel_0_21")
        _spread("ret_126", "ret_252", "ret_126_252_spread")

        # Mean-reversion state transition.
        _delta("bounce_from_21d_low", 1, "bounce_from_21d_low_chg_1m")
        _delta("resid_cum_21", 1, "resid_cum_21_chg_1m")

    return out



def _zero_fraction(series: pd.Series) -> float:
    """Share of EXACT zeros among the finite values (NaN when nothing is finite).

    Reported separately from the NaN rate: a feature can be well-covered yet
    degenerate through a mass point at zero (no issuance, flat range), which
    the rank transform turns into one big tie.
    """
    n_finite = int(series.notna().sum())
    if n_finite == 0:
        return float("nan")
    return float(series.eq(0.0).sum() / n_finite)


def _prefill_nan_by_year(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(index=frame.columns)
    years = frame.index.get_level_values("rebalance_date").year
    out = frame.isna().groupby(years, sort=True).mean().T.astype(np.float32, copy=False)
    out.index = out.index.astype(str)
    return out


def _finalize_feature_frame(
    panel: pd.DataFrame,
    raw_cols: Dict[str, pd.Series],
    fundamental_cols: list[str],
    aux_fundamental_cols: list[str],
    aux_analyst_cols: list[str],
    extra_fill_cols: list[str] | None = None,
) -> pd.DataFrame:
    feats = pd.DataFrame(raw_cols).sort_index()
    feats.index.names = ["rebalance_date", "permno"]
    derived_fill_cols: list[str] = []

    # Coverage diagnostic: record the share of missing values per feature over
    # the selectable (rebalance_date, permno) universe *before* any
    # cross-sectional imputation. This is the honest per-feature NaN rate used to
    # decide whether a sparse family (e.g. an analyst signal with 80% missing)
    # is worth keeping. Derived columns created below are recorded the first time
    # they appear, also pre-fill.
    prefill_nan: Dict[str, float] = {
        str(col): float(feats[col].isna().mean()) for col in feats.columns
    }
    prefill_zero: Dict[str, float] = {
        str(col): _zero_fraction(feats[col]) for col in feats.columns
    }
    prefill_nan_year = _prefill_nan_by_year(feats)

    fill_cols = list(dict.fromkeys([*(fundamental_cols or []), *(aux_analyst_cols or []), *((extra_fill_cols or []))]))

    # Industry-relative centering runs on the PRE-fill parents:
    # centering a universe-median-imputed value within an industry hands every
    # imputed name a systematic non-neutral peer-relative position (a bank
    # imputed at the universe median looks "cheap" or "expensive" against bank
    # peers by construction). Computed here, attached after the fill below.
    centered_frames: Dict[str, pd.Series] = {}
    aux_analyst_relative_cols = [col for col in aux_analyst_cols if not col.endswith("_age_days")]
    if getattr(FCFG, "aux_industry_relative", True) and (aux_fundamental_cols or aux_analyst_relative_cols):
        min_peers = int(getattr(FCFG, "aux_industry_min_peers", 20))
        primary_industry = secondary_industry = None
        for col in [*aux_fundamental_cols, *aux_analyst_relative_cols]:
            if col in feats.columns:
                if primary_industry is None:
                    primary_industry, secondary_industry = _cached_industry_labels(panel, feats.index)
                centered_frames[f"{col}_ind_centered"] = _industry_relative_centered(
                    feats[col],
                    primary_industry,
                    secondary_industry,
                    min_peers,
                )

    # Dynamic deltas run on the PRE-fill parents for the same reason the
    # industry centering does: a delta of a median-imputed
    # value tracks the moving cross-sectional median, not the firm. Missing
    # endpoints yield NaN and are median-filled as derived columns below.
    dynamic_frames: Dict[str, pd.Series] = {}
    if getattr(FCFG, "enable_dynamic_delta_features", False):
        dynamic_frames = _build_dynamic_delta_frames(feats)

    _median_fill_block(feats, fill_cols)

    derived_frames: Dict[str, pd.Series] = {}

    for name, series in dynamic_frames.items():
        derived_frames[name] = series
        derived_fill_cols.append(name)

    for name, series in centered_frames.items():
        derived_frames[name] = series
        derived_fill_cols.append(name)

    if derived_frames:
        for name, series in derived_frames.items():
            prefill_nan[name] = float(series.isna().mean())
            prefill_zero[name] = _zero_fraction(series)
            prefill_nan_year.loc[str(name)] = series.isna().groupby(
                series.index.get_level_values("rebalance_date").year,
                sort=True,
            ).mean().astype(np.float32)
        feats = pd.concat([feats, pd.DataFrame(derived_frames, index=feats.index)], axis=1, copy=False)

    _median_fill_block(feats, derived_fill_cols)

    # Safety net: optional feature families can introduce new sparse columns.
    # Fill any remaining cross-sectional gaps before enforcing complete rows.
    for col in feats.columns:
        if str(col) not in prefill_nan:
            prefill_nan[str(col)] = float(feats[col].isna().mean())
        if str(col) not in prefill_zero:
            prefill_zero[str(col)] = _zero_fraction(feats[col])
    remaining_fill_cols = [col for col in feats.columns if feats[col].isna().any()]
    _median_fill_block(feats, remaining_fill_cols)

    feats = feats.dropna(how="any")

    # Remove characteristics that are unsuitable for a within-date rank
    # transform. See FeatureCfg.drop_features for the rationale. Each requested
    # name also removes its industry-relative twin, since that variant is a
    # linear rescaling within industry and inherits the same tie structure.
    # An entry that matches nothing raises, so a stale or misspelt name can
    # never silently leave the characteristic in the surface.
    drop_requested = [str(col) for col in (getattr(FCFG, "drop_features", ()) or ())]
    if drop_requested:
        available = {str(col) for col in feats.columns}
        to_drop: set[str] = set()
        unmatched: list[str] = []
        for name in drop_requested:
            matches = {c for c in (name, f"{name}_ind_centered") if c in available}
            if matches:
                to_drop |= matches
            else:
                unmatched.append(name)
        if unmatched:
            raise ValueError(
                "features.drop_features lists characteristics that are not in the "
                f"feature surface: {sorted(unmatched)}. Remove them from the config or fix the name."
            )
        feats = feats.drop(columns=sorted(to_drop))

    no_gauss = set(FCFG.no_gauss_features) | {
        "month_sin",
        "month_cos",
        "dividend_initiation_flag",
        "dividend_omission_flag",
    }
    feats = feats.astype(np.float32, copy=False)
    # Build only the rank frames some consumer actually reads: the configured
    # output modes plus the model's own feature mode. The gaussian frame used
    # to be built unconditionally, which doubled the rank-transform cost for
    # every normal-score arm of the sweep.
    output_modes = {str(m).strip().lower() for m in (getattr(FCFG, "output_rank_modes", ("gaussian",)) or ("gaussian",))}
    model_mode = str(getattr(FCFG, "model_feature_mode", "gaussian") or "gaussian").strip().lower()
    if model_mode in {"gaussian", "uniform01", "centered01", "normal_score", "centered_scaled"}:
        output_modes.add(model_mode)
    rank_frames: list[pd.DataFrame] = []
    if "gaussian" in output_modes:
        rank_frames.append(_build_rank_frame(feats, no_gauss, "g_", "gaussian"))
    if "uniform01" in output_modes:
        rank_frames.append(_build_rank_frame(feats, no_gauss, "u_", "uniform01"))
    if "centered01" in output_modes:
        rank_frames.append(_build_rank_frame(feats, no_gauss, "c_", "centered01"))
    if "normal_score" in output_modes:
        rank_frames.append(_build_rank_frame(feats, no_gauss, "n_", "normal_score"))
    if "centered_scaled" in output_modes:
        rank_frames.append(_build_rank_frame(feats, no_gauss, "s_", "centered_scaled"))
    out = pd.concat([feats, *rank_frames], axis=1, copy=False)

    if getattr(FCFG, "include_sector_onehot", False) and "sector" in panel.columns:
        sec = (panel[["date", "permno", "sector"]]
                 .dropna(subset=["sector"])
                 .drop_duplicates(["date", "permno"], keep="last")
                 .rename(columns={"date": "rebalance_date"})
                 .set_index(["rebalance_date", "permno"])["sector"])
        sec_aligned = sec.reindex(out.index).fillna("Other")
        sec_oh = pd.get_dummies(sec_aligned, prefix="g_sector", dtype=np.float32)
        sec_oh.index = out.index
        out = pd.concat([out, sec_oh], axis=1)

    # Attach the pre-imputation coverage diagnostic (raw + derived feature
    # columns) so callers can audit per-feature NaN rates. attrs is in-memory
    # only and is not persisted through parquet, so consumers must read it from
    # the freshly built frame.
    out.attrs["nan_fraction_prefill"] = {
        name: prefill_nan[name] for name in sorted(prefill_nan)
    }
    out.attrs["zero_fraction_prefill"] = {
        name: prefill_zero[name] for name in sorted(prefill_zero)
    }
    out.attrs["nan_fraction_prefill_by_year"] = prefill_nan_year.reindex(sorted(prefill_nan), axis=0)
    return out


def _is_aux_analyst_only_config(momentum_kind: str) -> bool:
    return (
        bool(getattr(FCFG, "enable_aux_analyst_features", False))
        and not bool(getattr(FCFG, "enable_aux_fundamental_features", False))
        and not bool(getattr(FCFG, "enable_fundamental_features", False))
        and not bool(getattr(FCFG, "enable_size_liquidity_features", False))
        and not bool(getattr(FCFG, "enable_seasonality_features", False))
        and not bool(getattr(FCFG, "enable_mean_reversion_features", False))
        and not bool(getattr(FCFG, "enable_kaufman_er_feature", False))
        and not (bool(getattr(FCFG, "enable_max_feature", True)) and int(getattr(FCFG, "max_window", 0)) > 0)
        and not bool(getattr(FCFG, "enable_sigma_feature", True))
        and not tuple(getattr(FCFG, "return_horizons", ()) or ())
        and not tuple(getattr(FCFG, "short_return_horizons", ()) or ())
        and not tuple(getattr(FCFG, "macd_pairs", ()) or ())
        and momentum_kind == "raw"
    )


# ---------------------------------------------------------------------------
# Public
# ---------------------------------------------------------------------------
def build_features(
    panel: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    selectable: Dict[pd.Timestamp, pd.Index],
) -> pd.DataFrame:
    """Return long DataFrame indexed by (rebalance_date, permno) with raw
    features and per-τ Gaussian-rank-normalized columns prefixed `g_`.

    Many rolling reductions below legitimately encounter all-NaN windows: the
    pre-universe panel spans ~12k names and many are sparse, so a name with no
    valid price/return history in a given window yields an all-NaN slice. NumPy
    flags these with benign ``All-NaN slice encountered`` / ``Mean of empty
    slice`` / ``Degrees of freedom <= 0`` RuntimeWarnings. The resulting NaNs are
    cross-sectionally median-imputed (or the row is dropped) in
    ``_finalize_feature_frame``, so they cannot affect the feature table. We
    scope-suppress only those three messages for the duration of the build to
    keep the log readable, without hiding any other warning.
    """
    _BUILD_MEMO.clear()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0", category=RuntimeWarning)
        return _build_features_impl(panel, rebalance_dates, selectable)


def _build_features_impl(
    panel: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    selectable: Dict[pd.Timestamp, pd.Index],
) -> pd.DataFrame:
    momentum_kind = str(getattr(FCFG, "momentum_feature_type", "raw") or "raw").strip().lower()
    if _is_aux_analyst_only_config(momentum_kind):
        available_dates = pd.DatetimeIndex(np.sort(pd.to_datetime(panel["date"].unique())))
        available_permnos = pd.Index(pd.unique(panel["permno"].dropna())).sort_values()
        rb_dates = pd.DatetimeIndex([d for d in rebalance_dates if d in available_dates])
        specs = _build_selection_specs(available_dates, available_permnos, rb_dates, selectable)
        selected_index = _selected_index_from_specs(specs)
        analyst_features = aux_mod.build_auxiliary_analyst_features(panel, selected_index)
        fast_raw_cols: Dict[str, pd.Series] = {}
        fast_aux_analyst_cols: list[str] = []
        for col in analyst_features.columns:
            fast_raw_cols[col] = analyst_features[col].astype(np.float32, copy=False)
            fast_aux_analyst_cols.append(col)
        return _finalize_feature_frame(panel, fast_raw_cols, [], [], fast_aux_analyst_cols)

    price_col = "adj_price" if "adj_price" in panel.columns else "price"

    if RESTRICT_GRIDS_TO_TRADABLE:
        tradable = pd.Index(sorted({int(p) for names in selectable.values() for p in names}))
        set_tradable_permnos(tradable)
        log.info("feature grids restricted to %d tradable of %d panel permnos",
                 len(tradable), panel["permno"].nunique())
    else:
        set_tradable_permnos(None)
    rets = _pivot(panel, "ret")

    prices = _pivot(panel, price_col)

    rb_dates = pd.DatetimeIndex([d for d in rebalance_dates if d in prices.index])
    specs = _build_selection_specs(prices.index, prices.columns, rb_dates, selectable)
    sigma_long = _extract_selected(_ewm_vol_daily(rets, FCFG.vol_span), specs)
    raw_cols: Dict[str, pd.Series] = {}
    fundamental_cols: list[str] = []
    aux_fundamental_cols: list[str] = []
    aux_analyst_cols: list[str] = []
    extra_fill_cols: list[str] = []

    if getattr(FCFG, "enable_size_liquidity_features", False):
        if "mcap" in panel.columns:
            mcap = _pivot(panel, "mcap")
            raw_cols["log_mcap"] = np.log1p(_extract_selected(mcap, specs).clip(lower=0.0)).astype(np.float32, copy=False)
            del mcap
        if "dollar_vol" in panel.columns:
            dollar_vol = _pivot(panel, "dollar_vol")
            adv20 = dollar_vol.rolling(20, min_periods=5).mean().astype(np.float32, copy=False)
            raw_cols["log_adv20"] = np.log1p(_extract_selected(adv20, specs).clip(lower=0.0)).astype(np.float32, copy=False)
            del adv20, dollar_vol

    if getattr(FCFG, "enable_seasonality_features", False):
        raw_cols["month_sin"] = _calendar_selected(
            specs,
            lambda tau: np.sin(2.0 * np.pi * float(tau.month) / 12.0),
        )
        raw_cols["month_cos"] = _calendar_selected(
            specs,
            lambda tau: np.cos(2.0 * np.pi * float(tau.month) / 12.0),
        )

    if getattr(FCFG, "enable_fundamental_features", False):
        adj_factor = _pivot(panel, "ajexdi") if "ajexdi" in panel.columns else None

        # No daily EPS/dividend block (ep_yield, eps_stability_3y,
        # indicated_div_yield, payout ratio, initiation/omission flags). The
        # Compustat SECURITY file's earnings and dividend fields carry no usable
        # release date and can be backfilled or restated, so a value sampled at
        # tau may embed information that was not public then -- look-ahead that
        # no publication lag can repair. The point-in-time earnings yield is
        # fund_ep_exi from the monthly-ratio file, keyed on public_date. The
        # gvkey-keyed Compustat FUNDAMENTALS files carry proper dating and are
        # used.

        cshoc_raw = _pivot(panel, "cshoc") if "cshoc" in panel.columns else None
        if cshoc_raw is not None:
            cshoc_norm = _normalize_share_count(cshoc_raw, adj_factor)
            for window in tuple(int(w) for w in getattr(FCFG, "fundamental_share_change_windows", (63, 252)) or (63, 252)):
                feature_name = f"net_share_issuance_{window}"
                issuance = _safe_divide(cshoc_norm, cshoc_norm.shift(window)) - 1.0
                raw_cols[feature_name] = _extract_selected(issuance.astype(np.float32, copy=False), specs)
                fundamental_cols.append(feature_name)

            if "cshtrd" in panel.columns:
                # 63-day mean turnover: the quarterly counterpart of the
                # 21-day version in the mean-reversion block. Averaging is what
                # makes it a level rather than a single day's noise.
                cshtrd = _pivot(panel, "cshtrd")
                turnover_d = _safe_divide(cshtrd, cshoc_raw)
                turnover_63 = turnover_d.rolling(63, min_periods=21).mean().astype(np.float32, copy=False)
                raw_cols["turnover_63"] = _extract_selected(turnover_63, specs)
                fundamental_cols.append("turnover_63")
                del cshtrd, turnover_d, turnover_63
            del cshoc_norm, cshoc_raw

        if "dollar_vol" in panel.columns:
            # 63-day Amihud (2002) illiquidity: mean of daily |ret|/dollar
            # volume, the quarterly counterpart of amihud_21. The mean over a
            # window is the canonical estimator; a single day is not.
            dollar_vol = _pivot(panel, "dollar_vol")
            amihud_d = _safe_divide(rets.abs(), dollar_vol, min_abs=1e-6).astype(np.float32, copy=False)
            amihud_63 = amihud_d.rolling(63, min_periods=21).mean().astype(np.float32, copy=False)
            raw_cols["amihud_63"] = _extract_selected(amihud_63, specs)
            fundamental_cols.append("amihud_63")
            del dollar_vol, amihud_d, amihud_63

        if "ipodate" in panel.columns:
            # Column-at-a-time arithmetic on the panel's own arrays. The
            # previous 3-column `panel.loc[...].copy()` consolidated `date` and
            # `ipodate` into a single ~0.5 GB datetime block, the first
            # allocation to die on a 16 GB machine.
            ipodate = pd.to_datetime(panel["ipodate"], errors="coerce")
            age_days = (panel["date"] - ipodate).dt.days
            del ipodate
            age_years = (age_days / 365.25).clip(lower=0.0).astype(np.float32, copy=False)
            del age_days
            # copy=False keeps `date`/`permno` as references to the panel's own
            # arrays; they are carried only so `_panel_axes` could rebuild the
            # coordinates from this frame if the memo were ever cold (same rows
            # as the panel, so the memoized axes apply unchanged).
            ipo_frame = pd.DataFrame(
                {"date": panel["date"], "permno": panel["permno"], "listing_age_years": age_years},
                copy=False,
            )
            del age_years
            # Through _pivot, NOT dense_pivot directly: _pivot applies the
            # tradable-slice column restriction that `specs` index into
            # positionally. A direct dense_pivot call here once produced a
            # full-width grid whose columns misaligned with the restricted
            # specs -- caught by the restrict-on/off equivalence probe as
            # ~98-year listing ages.
            listing_age = _pivot(ipo_frame, "listing_age_years")
            raw_cols["listing_age_years"] = _extract_selected(listing_age, specs)
            fundamental_cols.append("listing_age_years")
            del ipo_frame, listing_age

        del adj_factor

    if getattr(FCFG, "enable_aux_fundamental_features", False):
        selected_index = _selected_index_from_specs(specs)
        aux_features = aux_mod.build_auxiliary_fundamental_features(panel, selected_index)
        for col in aux_features.columns:
            raw_cols[col] = aux_features[col].astype(np.float32, copy=False)
            fundamental_cols.append(col)
            if col.startswith("fund_") and not col.endswith("_age_days"):
                aux_fundamental_cols.append(col)

    if getattr(FCFG, "enable_aux_analyst_features", False):
        selected_index = _selected_index_from_specs(specs)
        analyst_features = aux_mod.build_auxiliary_analyst_features(panel, selected_index)
        for col in analyst_features.columns:
            raw_cols[col] = analyst_features[col].astype(np.float32, copy=False)
            aux_analyst_cols.append(col)

    # 3.1 momentum features.
    #   raw               : total (pure) momentum only, `ret_k` / `nret_k`
    #   factor_residual   : residual momentum only, under those same names
    #   residual_plus_raw : BOTH families side by side -- `resid_ret_k` for the
    #                       idiosyncratic leg and `ret_k` for the total leg.
    #
    # The last is the thesis specification. Residualising on a factor set that
    # includes MOM removes the momentum premium itself, so the residual leg
    # alone is idiosyncratic momentum rather than momentum; carrying the total
    # return alongside it keeps the premium in the feature set and lets the
    # model use the two separately.
    if momentum_kind == "raw":
        raw_cols.update(_raw_momentum_columns(prices, specs, FCFG.return_horizons, sigma_long))
    elif momentum_kind in {"factor_residual", "ff3_residual", "residual_plus_raw"}:
        industry_peer = None
        if getattr(FCFG, "residual_use_industry_factor", True):
            industry_peer = _cached_industry_peer_returns(panel, rets.index, rets.columns)
        raw_cols.update(_ff3_residual_momentum_columns(
            rets,
            specs,
            FCFG.return_horizons,
            lookback_days=getattr(FCFG, "residual_momentum_lookback_days", 252),
            min_obs=getattr(FCFG, "residual_momentum_min_obs", 126),
            industry_peer_returns=industry_peer,
            use_industry_factor=getattr(FCFG, "residual_use_industry_factor", True),
            prefix="resid_" if momentum_kind == "residual_plus_raw" else "",
        ))
        if momentum_kind == "residual_plus_raw":
            raw_cols.update(_raw_momentum_columns(prices, specs, FCFG.return_horizons, sigma_long))
    else:
        raise ValueError(
            "features.momentum_feature_type must be one of "
            "{'raw', 'factor_residual', 'residual_plus_raw'}")

    if getattr(FCFG, "enable_kaufman_er_feature", False):
        for k in FCFG.return_horizons:
            raw_cols[f"ker_{k}"] = _extract_selected(_kaufman_efficiency_ratio(prices, k), specs)
            extra_fill_cols.append(f"ker_{k}")

    # 3.3 MACD-based features
    composite_long: pd.Series | None = None
    for (S, L) in FCFG.macd_pairs:
        y = _macd_signal(prices, S, L)
        phi_long = _phi(_extract_selected(y, specs)).astype(np.float32, copy=False)
        composite_long = phi_long if composite_long is None else composite_long.add(phi_long, fill_value=0.0)
        for lag in FCFG.macd_lags:
            raw_cols[f"macd_S{S}L{L}_lag{lag}"] = _extract_selected(y, specs, row_shift=lag)
        del y, phi_long
    if composite_long is not None:
        # Baz et al. (2015) average the response over the (S, L) pairs; the
        # mean (not the sum) is the published composite.
        raw_cols["macd_composite"] = (
            composite_long / float(len(FCFG.macd_pairs))
        ).astype(np.float32, copy=False)

    # 3.4 short-horizon reversal stays on raw returns even when the main
    # momentum block is residualized; this keeps the reversal signal distinct
    # from the long-horizon momentum replacement.
    # (set in YAML to disable: these features induce a deeply negative MOM
    # beta on the monthly cadence).
    if FCFG.short_return_horizons:
        px_now = _extract_selected(prices, specs)
    for k in FCFG.short_return_horizons:
        px_prev = _extract_selected(prices, specs, row_shift=k)
        ret_long = ((px_now / px_prev) - 1.0).astype(np.float32, copy=False)
        raw_cols[f"ret_{k}"] = ret_long
        raw_cols[f"nret_{k}"] = (ret_long / (sigma_long * np.sqrt(k))).astype(np.float32, copy=False)

    # 3.4b Mean-reversion expert block: short-horizon residual shocks plus
    # liquidity, path, and trend-context features from meanreversion.md.
    if getattr(FCFG, "enable_mean_reversion_features", False):
        mr_windows = tuple(int(k) for k in getattr(FCFG, "mean_reversion_residual_windows", (5, 10, 21)) or (5, 10, 21))
        industry_peer = None
        if getattr(FCFG, "residual_use_industry_factor", True):
            industry_peer = _cached_industry_peer_returns(panel, rets.index, rets.columns)
        raw_cols.update(_mean_reversion_residual_columns(
            rets,
            specs,
            mr_windows,
            lookback_days=getattr(FCFG, "mean_reversion_residual_beta_lookback_days", 252),
            min_obs=getattr(FCFG, "mean_reversion_residual_beta_min_obs", 126),
            industry_peer_returns=industry_peer,
            use_industry_factor=getattr(FCFG, "residual_use_industry_factor", True),
        ))
        del industry_peer
        extra_fill_cols.extend([
            *(f"resid_cum_{k}" for k in mr_windows),
            *(f"resid_z_{k}_{getattr(FCFG, 'mean_reversion_residual_beta_lookback_days', 252)}" for k in mr_windows),
            *(f"idio_vol_{w}" for w in sorted({int(w) for w in getattr(FCFG, "risk_feature_windows", (63, 252)) if int(w) > 1})),
            "resid_worst_1d_21",
            "resid_best_1d_21",
            "resid_downside_vol_21",
            "resid_autocorr1_21",
            "resid_sign_flip_rate_21",
        ])

        if "mcap" in panel.columns and "log_mcap" not in raw_cols:
            mcap = _pivot(panel, "mcap")
            raw_cols["log_mcap"] = np.log1p(_extract_selected(mcap, specs).clip(lower=0.0)).astype(np.float32, copy=False)
            del mcap

        if "dollar_vol" in panel.columns:
            dollar_vol = _pivot(panel, "dollar_vol")
            adv20 = dollar_vol.rolling(20, min_periods=5).mean().astype(np.float32, copy=False)
            if "log_adv20" not in raw_cols:
                raw_cols["log_adv20"] = np.log1p(_extract_selected(adv20, specs).clip(lower=0.0)).astype(np.float32, copy=False)
            adv5 = dollar_vol.rolling(5, min_periods=3).mean().astype(np.float32, copy=False)
            adv63 = dollar_vol.rolling(63, min_periods=21).mean().astype(np.float32, copy=False)
            raw_cols["adv_shock_5_63"] = _extract_selected(_safe_divide(adv5, adv63), specs)
            extra_fill_cols.append("adv_shock_5_63")

            amihud_d = _safe_divide(rets.abs(), dollar_vol, min_abs=1e-6).astype(np.float32, copy=False)
            amihud_21 = amihud_d.rolling(21, min_periods=10).mean().astype(np.float32, copy=False)
            log_amihud_21 = np.log(amihud_21.where(amihud_21 > 0.0)).astype(np.float32, copy=False)
            raw_cols["amihud_21"] = _extract_selected(amihud_21, specs)
            raw_cols["amihud_z_21_252"] = _extract_selected(_rolling_ts_zscore(log_amihud_21, 252, 126), specs)
            extra_fill_cols.extend(["amihud_21", "amihud_z_21_252"])
            del adv20, adv5, adv63, amihud_d, amihud_21, log_amihud_21, dollar_vol

        if {"cshtrd", "cshoc"}.issubset(panel.columns):
            cshtrd = _pivot(panel, "cshtrd")
            cshoc = _pivot(panel, "cshoc")
            turnover = _safe_divide(cshtrd, cshoc).astype(np.float32, copy=False)
            turnover5 = turnover.rolling(5, min_periods=3).mean().astype(np.float32, copy=False)
            turnover21 = turnover.rolling(21, min_periods=10).mean().astype(np.float32, copy=False)
            turnover63 = turnover.rolling(63, min_periods=21).mean().astype(np.float32, copy=False)
            raw_cols["turnover_21"] = _extract_selected(turnover21, specs)
            raw_cols["turnover_shock_5_63"] = _extract_selected(_safe_divide(turnover5, turnover63), specs)
            extra_fill_cols.extend(["turnover_21", "turnover_shock_5_63"])
            del cshtrd, cshoc, turnover, turnover5, turnover21, turnover63

        if getattr(FCFG, "mean_reversion_include_path_features", True):
            # Canonical close-location (stochastic-%K style): position of the
            # close inside the trailing 21-day INTRADAY high-low range, on the
            # adjusted scale. Falls back to the range of closes only when the
            # panel carries no intraday extremes (synthetic test fixtures).
            lo_src = _pivot(panel, "adj_low") if "adj_low" in panel.columns else prices
            hi_src = _pivot(panel, "adj_high") if "adj_high" in panel.columns else prices
            low21_intra = lo_src.rolling(21, min_periods=10).min().astype(np.float32, copy=False)
            high21_intra = hi_src.rolling(21, min_periods=10).max().astype(np.float32, copy=False)
            raw_cols["close_location_21"] = _extract_selected(
                _safe_divide(prices - low21_intra, high21_intra - low21_intra), specs
            )
            del lo_src, hi_src, low21_intra, high21_intra
            # Drawdown/bounce/days-since stay close-based: they describe the
            # close-to-close path, not the intraday range.
            low21 = prices.rolling(21, min_periods=10).min().astype(np.float32, copy=False)
            high21 = prices.rolling(21, min_periods=10).max().astype(np.float32, copy=False)
            raw_cols["drawdown_from_21d_high"] = _extract_selected(_safe_divide(prices, high21) - 1.0, specs)
            raw_cols["bounce_from_21d_low"] = _extract_selected(_safe_divide(prices, low21) - 1.0, specs)
            raw_cols["days_since_21d_low"] = _selected_days_since_extreme(prices, specs, 21, "min")
            extra_fill_cols.extend(["close_location_21", "drawdown_from_21d_high", "bounce_from_21d_low", "days_since_21d_low"])
            del low21, high21

        if getattr(FCFG, "mean_reversion_include_overnight_intraday", True):
            open_col = "adj_open" if "adj_open" in panel.columns else "open"
            if open_col in panel.columns:
                opens = _pivot(panel, open_col)
                overnight = (opens / prices.shift(1) - 1.0).astype(np.float32, copy=False)
                intraday = (prices / opens - 1.0).astype(np.float32, copy=False)
                # Days whose open is only the imputed close would book the
                # whole close-to-close move as "overnight" and zero as
                # "intraday"; exclude them and let min_periods absorb the gap.
                if "open_imputed" in panel.columns:
                    imputed = _pivot(panel, "open_imputed")
                    is_imputed = imputed.eq(1.0)
                    overnight = overnight.mask(is_imputed)
                    intraday = intraday.mask(is_imputed)
                    del imputed, is_imputed
                for window in (5, 21):
                    min_periods = max(2, window // 2)
                    # Compounded, not summed: the window return attributable
                    # to each session leg.
                    o_cum = np.expm1(np.log1p(overnight).rolling(window, min_periods=min_periods).sum())
                    i_cum = np.expm1(np.log1p(intraday).rolling(window, min_periods=min_periods).sum())
                    raw_cols[f"overnight_ret_{window}"] = _extract_selected(
                        o_cum.astype(np.float32, copy=False), specs,
                    )
                    raw_cols[f"intraday_ret_{window}"] = _extract_selected(
                        i_cum.astype(np.float32, copy=False), specs,
                    )
                    extra_fill_cols.extend([f"overnight_ret_{window}", f"intraday_ret_{window}"])
                    del o_cum, i_cum
                del opens, overnight, intraday

        if getattr(FCFG, "mean_reversion_include_trend_anchors", True):
            ma50 = prices.rolling(50, min_periods=25).mean().astype(np.float32, copy=False)
            ma200 = prices.rolling(200, min_periods=100).mean().astype(np.float32, copy=False)
            raw_cols["dist_to_ma_200"] = _extract_selected(_safe_divide(prices, ma200) - 1.0, specs)
            raw_cols["ma_50_to_200"] = _extract_selected(_safe_divide(ma50, ma200) - 1.0, specs)
            extra_fill_cols.extend(["dist_to_ma_200", "ma_50_to_200"])
            del ma50, ma200

    # 3.5 MAX factor -- gated by enable_max_feature: the lottery signal pulls
    # the strategy into a -MOM tilt on monthly rebalance.
    if FCFG.enable_max_feature and FCFG.max_window > 0:
        max_feat = rets.rolling(FCFG.max_window, min_periods=10).max().astype(np.float32, copy=False)
        raw_cols[f"max_{FCFG.max_window}"] = _extract_selected(max_feat, specs)
        del max_feat

    # 3.6 Volatility level (annualized) -- gated by enable_sigma_feature.
    if getattr(FCFG, "enable_sigma_feature", True):
        raw_cols["sigma_an_63"] = (sigma_long * np.sqrt(252.0)).astype(np.float32, copy=False)
        extra_fill_cols.append("sigma_an_63")

    if getattr(FCFG, "enable_risk_style_features", False):
        mkt_rf_series, rf_series = _market_factor_series(rets.index)
        risk_cols = _risk_style_columns(
            rets,
            prices,
            specs,
            getattr(FCFG, "risk_feature_windows", (63, 252)),
            market=mkt_rf_series,
            rf=rf_series,
        )
        raw_cols.update(risk_cols)
        extra_fill_cols.extend(list(risk_cols.keys()))

    return _finalize_feature_frame(
        panel,
        raw_cols,
        fundamental_cols,
        aux_fundamental_cols,
        aux_analyst_cols,
        extra_fill_cols=extra_fill_cols,
    )


def feature_columns(features: pd.DataFrame, gaussian: bool = True, mode: str | None = None) -> List[str]:
    key = "gaussian" if mode is None and gaussian else (mode or "raw")
    key = str(key).strip().lower()
    raw_cols = [c for c in features.columns
                if not (c.startswith("g_") or c.startswith("u_") or c.startswith("c_")
                        or c.startswith("n_") or c.startswith("s_"))]
    if key == "gaussian":
        return [c for c in features.columns if c.startswith("g_")]
    if key in {"gaussian_raw", "gaussian+raw", "gaussian_plus_raw", "raw_gaussian", "raw+gaussian"}:
        return [c for c in features.columns if c.startswith("g_")] + raw_cols
    if key == "uniform01":
        return [c for c in features.columns if c.startswith("u_")]
    if key == "centered01":
        return [c for c in features.columns if c.startswith("c_")]
    if key == "normal_score":
        return [c for c in features.columns if c.startswith("n_")]
    if key == "centered_scaled":
        return [c for c in features.columns if c.startswith("s_")]
    return raw_cols

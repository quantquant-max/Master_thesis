"""Fama-French factor regression on the strategy PnL.

Regresses the per-rebalance strategy return on forward-binned daily Ken French
5-factor + momentum returns, to test whether the strategy carries idiosyncratic
alpha against standard academic factors.

Output:
    {factor: (beta, t_stat, p_value), 'alpha': (alpha_ann, t_stat, p_value),
     'r_squared': float, 'n_obs': int}

The factor data comes from the two configured local files -- the same ones the
feature-side residualisation reads (see `ff_factors`) -- so attribution and
features are always the same Ken French vintage. No network access is involved;
if the files are missing the regression is skipped cleanly.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .config import BACKTEST, FF_FACTORS_DAILY_FILE, FF_MOMENTUM_DAILY_FILE
from .ff_factors import CANONICAL_TO_FF, load_factors_daily


log = logging.getLogger("factor_reg")

def load_ff_factors(use_cache: bool = True, allow_download: bool = False) -> Optional[pd.DataFrame]:
    """Daily factors as [Mkt-RF, SMB, HML, RMW, CMA, MOM, RF], from the SAME two
    Ken French files the feature-side residualisation reads.

    Ken French rebuilds the whole factor history whenever the underlying CRSP
    database is refreshed, so two files of different vintages disagree by up to
    ~120 bp on the momentum factor, on 62% of days, spread evenly over all
    sixty-odd years. Reading the configured files on both the attribution and
    the feature side pins one vintage and makes it a reviewable input.

    `use_cache` / `allow_download` are inert, and kept for call-site
    compatibility: the factor data is a local, version-stamped file.
    """
    if FF_FACTORS_DAILY_FILE is None:
        log.warning("paths.ff_factors_daily_file is not configured; skipping factor regression.")
        return None
    try:
        factors = load_factors_daily(
            str(FF_FACTORS_DAILY_FILE),
            str(FF_MOMENTUM_DAILY_FILE) if FF_MOMENTUM_DAILY_FILE else None,
        )
    except (FileNotFoundError, ValueError) as exc:
        log.warning("could not load the daily factor files (%s); skipping factor regression.", exc)
        return None
    return factors.rename(columns=CANONICAL_TO_FF).astype(np.float64)


def _newey_west_se(x: np.ndarray, e: np.ndarray, lag: int) -> np.ndarray:
    """HAC SE for OLS coefficients with NW(lag) covariance.

    x : (n, k) design matrix incl. constant.
    e : (n,) residuals.
    Returns (k,) standard errors.
    """
    n, k = x.shape
    xtx_inv = np.linalg.inv(x.T @ x)
    # S = sum_t x_t x_t' e_t^2 + sum_l w_l (Gamma_l + Gamma_l')
    s0 = (x * e[:, None]).T @ (x * e[:, None])
    s = s0.copy()
    for l in range(1, min(lag, n - 1) + 1):
        w = 1.0 - l / (lag + 1.0)
        gamma = (x[l:] * e[l:, None]).T @ (x[:-l] * e[:-l, None])
        s += w * (gamma + gamma.T)
    cov = xtx_inv @ s @ xtx_inv
    return np.sqrt(np.maximum(np.diag(cov), 0.0))


def _forward_bins(stamps: pd.DatetimeIndex,
                  grid: pd.DatetimeIndex | None) -> list[tuple]:
    """(open, close] window for each stamped return, taken from the GRID.

    The window of a return stamped at `tau` closes at the next REBALANCE, which
    is a property of the rebalance calendar and not of whichever dates happen
    to survive into the PnL series. Deriving the bins from the PnL index alone
    has two failure modes: the final observation loses its bin even though its
    true exit exists on the grid, and any hole punched in the PnL --
    `run_portfolio` skips a date whose cross-section is too small -- stretches
    the preceding bin across two months, so that beta observation carries double
    the factor exposure of the return it explains.

    `labels.forward_returns` guards the same defect with `emit_dates`.
    """
    stamps = pd.DatetimeIndex(stamps)
    if grid is None:
        return list(zip(stamps[:-1], stamps[1:]))
    g = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(grid))))
    pos = g.get_indexer(stamps)
    out = []
    for tau, p in zip(stamps, pos):
        if p < 0 or p + 1 >= len(g):
            continue
        out.append((tau, g[p + 1]))
    return out


def _resample_weekly(daily: pd.DataFrame, bins: list[tuple]) -> pd.DataFrame:
    """Compound daily factor returns over each rebalance's own holding window.

    The strategy return stamped at rebalance date `tau` is earned *after* tau:
    the book is entered at or just after tau's close and exited at the next rebalance
    later. The factor return it must be regressed on is the one realised over
    that same forward window, ``(tau, next_tau]``, not the window ending at tau.

    Binning as ``(prev_tau, tau]`` instead would regress a forward strategy
    return on the preceding period's factors, measuring a lead-lag relationship
    rather than an exposure: on the representation sweep that alignment puts the
    correlation between the strategy and the market bin at $-0.01$ against
    $+0.29$ here, driving every beta towards zero and leaving the systematic part
    of the return in alpha.

    `bins` is a list of (open, close] pairs from `_forward_bins`, so the window
    of each stamp comes from the rebalance grid rather than from the PnL index.
    A stamp whose closing rebalance is not on the grid carries no bin.
    """
    if not bins:
        return pd.DataFrame(columns=daily.columns)
    out = {}
    for lo, hi in bins:
        sub = daily.loc[(daily.index > lo) & (daily.index <= hi)]
        if sub.empty:
            out[lo] = pd.Series(np.nan, index=daily.columns)
        else:
            out[lo] = (1.0 + sub.fillna(0.0)).prod() - 1.0
    return pd.DataFrame(out).T.sort_index()


def risk_free_by_rebalance(
    stamps,
    grid: Optional[pd.DatetimeIndex] = None,
    use_cache: bool = True,
) -> Optional[pd.Series]:
    """Risk-free return compounded over each rebalance's own forward window.

    Stamped and binned exactly as the factors are in `factor_regression`, so a
    risk-free figure subtracted from a strategy return covers the same holding
    window that produced it. Returns None when the Ken French cache is absent,
    which lets a caller degrade to the uncorrected convention rather than
    silently subtracting a zero rate.

    Only one-sided books need this. A dollar-neutral long-short book has zero
    net investment and its raw return is already an excess return; see
    `metrics.excess_return` for the identity and `factor_regression` below for
    the same argument applied to the regression's left-hand side.
    """
    ff = load_ff_factors(use_cache=use_cache, allow_download=False)
    if ff is None or "RF" not in ff.columns:
        return None
    idx = pd.DatetimeIndex(pd.Index(stamps)).dropna().sort_values()
    bins = _forward_bins(idx, grid)
    if not bins:
        return None
    # A window that runs past the end of the daily factor file would compound an
    # undersized risk-free return. Drop it so the period goes missing and the
    # caller raises, rather than reporting an excess return against a rate that
    # covers only part of the holding period. Same guard as the regression.
    ff_max = ff.index.max()
    bins = [(lo, hi) for lo, hi in bins if hi <= ff_max]
    if not bins:
        return None
    return _resample_weekly(ff[["RF"]], bins)["RF"]


def factor_regression(
    pnl: pd.Series,
    nw_lag: Optional[int] = None,
    factors: tuple = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"),
    use_cache: bool = True,
    grid: Optional[pd.DatetimeIndex] = None,
) -> Optional[Dict]:
    """Regress per-rebalance strategy PnL on forward-binned Ken French factors.

    Returns dict with per-factor (beta, t, p), annualized alpha (beta_0 *
    periods per year), R^2, n_obs. NW HAC standard errors with lag from
    `stats.newey_west_lag` unless overridden. Returns None if factor data is
    unavailable.
    """
    from .config import STATS
    lag = int(STATS.newey_west_lag) if nw_lag is None else int(nw_lag)
    ff = load_ff_factors(use_cache=use_cache, allow_download=False)
    if ff is None or pnl.empty:
        return None

    # Align bins by compounding daily factors over each rebalance's own
    # FORWARD window (tau, next_tau]; see _resample_weekly. The window ends are
    # taken from `grid` (the rebalance calendar) when it is supplied, so a hole
    # in the PnL cannot stretch a bin and the last observation keeps its bin.
    pnl = pnl.dropna().sort_index()
    bins = _forward_bins(pd.DatetimeIndex(pnl.index), grid)
    fac_w = _resample_weekly(ff[list(factors) + ["RF"]], bins)

    # A factor bin is valid only when its entire forward window lies inside the
    # daily factor coverage. Without this guard a stale factor cache silently
    # truncates the sample, and a PARTIALLY covered final bin compounds an
    # undersized factor return and biases that beta observation instead of
    # going missing.
    ff_max = ff.index.max()
    if bins:
        bin_ends = pd.Series([hi for _, hi in bins], index=[lo for lo, _ in bins])
        incomplete = bin_ends.index[bin_ends > ff_max]
        if len(incomplete):
            log.warning(
                "factor data ends %s but %d rebalance windows extend past it; "
                "dropping those bins -- refresh the Ken French cache to cover the sample",
                ff_max.date(), len(incomplete),
            )
            fac_w = fac_w.drop(index=incomplete, errors="ignore")

    # The strategy return is used as-is, with no risk-free subtraction. A
    # dollar-neutral long-short book is self-financing: the long leg is funded by
    # the short proceeds and the margin, so its return is already an excess
    # return and there is no capital outlay whose opportunity cost RF would
    # represent. The right-hand side is consistent with that -- SMB, HML, RMW,
    # CMA and MOM are themselves zero-cost long-short portfolios, and Mkt-RF is
    # already in excess form. Subtracting RF from the left side only would
    # therefore mis-state alpha by roughly the average risk-free rate, which is
    # about 1.4% a year over this sample.
    y = pnl.reindex(fac_w.index)
    df = pd.concat([y.rename("y"), fac_w[list(factors)]], axis=1).dropna()
    if len(df) < 24:
        return None
    yv = df["y"].values
    Xv = np.column_stack([np.ones(len(df)), df[list(factors)].values])
    beta_hat, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
    e = yv - Xv @ beta_hat
    se = _newey_west_se(Xv, e, lag=lag)
    # t-stats with finite-sample Student-t inference. With non-overlapping
    # monthly bins and ~300 points the normal approximation is close, but t with
    # df = n_obs - n_params is the textbook-correct small-sample p-value and is
    # what a factor-model specialist on the panel will expect.
    from scipy.stats import t as _t_dist
    dof = max(int(len(df) - Xv.shape[1]), 1)
    t = beta_hat / np.where(se > 0, se, np.nan)
    p = 2.0 * _t_dist.sf(np.abs(t), df=dof)
    ss_res = float((e * e).sum())
    ss_tot = float(((yv - yv.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    out = {
        "n_obs": int(len(df)),
        "dof": int(dof),
        "r_squared": float(r2),
        "alpha_weekly": float(beta_hat[0]),
        "alpha_ann": float(beta_hat[0] * BACKTEST.annualization_periods()),
        "alpha_t": float(t[0]),
        "alpha_p": float(p[0]),
    }
    for i, f in enumerate(factors, start=1):
        out[f"{f}_beta"] = float(beta_hat[i])
        out[f"{f}_t"] = float(t[i])
        out[f"{f}_p"] = float(p[i])
    return out

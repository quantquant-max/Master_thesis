"""Inference for paired comparisons of trading strategies.

The estimand this thesis pre-specifies is the difference in ANNUALISED SHARPE
RATIO between two specifications evaluated on the same dates. Three properties
of that estimand drive everything here.

1. It is a nonlinear function of four moments, so its standard error needs the
   delta method rather than the standard error of a mean difference. The
   previous implementation reported a HAC test on the mean RETURN difference,
   which is a different estimand and is not what the protocol declares.
   `sharpe_difference_se` implements the Ledoit-Wolf (2008) HAC delta-method
   variance; `paired_sharpe_test` pairs it with a studentised bootstrap.

2. The monthly returns are serially dependent and the two series are strongly
   cross-correlated (books share ~60% of their names), so both the HAC kernel
   and the bootstrap must be paired and must preserve time structure. Blocks are
   resampled CIRCULARLY: with fixed non-circular blocks the first and last
   `block-1` observations are systematically under-sampled, which biases the
   interval.

3. Competing specifications are tested as a family. `romano_wolf` implements the
   stepdown procedure, which controls familywise error under arbitrary
   dependence and is strictly more powerful than Holm when the statistics are
   dependent -- which here they emphatically are, since every cell is estimated
   on the same 264 months and the same folds.

Annualisation is by sqrt(periods_per_year) throughout. The Sharpe difference and
its standard error scale by the same constant, so every t-ratio and p-value is
invariant to that choice; only the reported levels move.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "newey_west_lag_rule", "hac_covariance", "sharpe_difference_se",
    "pooled_sharpe_difference_se", "sharpe_linear_combination",
    "contrast_shift_test",
    "paired_sharpe_test", "joint_family_test", "romano_wolf",
    "benjamini_hochberg", "jobson_korkie_memmel", "mean_difference_test",
    "log_volatility_ratio_test", "pitman_morgan_test", "decompose_sharpe_difference",
]


# ---------------------------------------------------------------------------
# Kernel and lag selection
# ---------------------------------------------------------------------------
def newey_west_lag_rule(n: int) -> int:
    """Automatic Bartlett bandwidth, floor(4 (n/100)^(2/9)).

    The protocol states this rule, and it is evaluated per sample rather than
    fixed: it returns 4 at n=264, but the subperiod slices run a quarter of that
    length and take a smaller bandwidth.
    """
    if n <= 1:
        return 0
    return int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def hac_covariance(V: np.ndarray, lag: int) -> np.ndarray:
    """Newey-West HAC long-run covariance of the columns of `V` (T x k).

    Bartlett weights, demeaned internally. Returns the long-run covariance of
    the mean-scaled sum, i.e. the matrix `S` such that Var(sqrt(T) * mean(V))
    is estimated by `S`.
    """
    V = np.asarray(V, dtype=np.float64)
    T = V.shape[0]
    Vc = V - V.mean(axis=0, keepdims=True)
    S = Vc.T @ Vc / T
    for l in range(1, int(lag) + 1):
        w = 1.0 - l / (lag + 1.0)
        G = Vc[l:].T @ Vc[:-l] / T
        S += w * (G + G.T)
    return S


# ---------------------------------------------------------------------------
# Ledoit-Wolf delta-method variance of a Sharpe difference
# ---------------------------------------------------------------------------
def sharpe_difference_se(a: np.ndarray, b: np.ndarray, lag: int | None = None,
                         periods_per_year: float = 12.0) -> Tuple[float, float, int]:
    """(annualised Sharpe difference b-a, its HAC standard error, lag used).

    Delta method on the four moments (mu_a, mu_b, gamma_a, gamma_b) where
    gamma = E[r^2], with SR_i = mu_i / sqrt(gamma_i - mu_i^2). Gradient:

        d/d mu_a    = -gamma_a (gamma_a - mu_a^2)^{-3/2}
        d/d mu_b    = +gamma_b (gamma_b - mu_b^2)^{-3/2}
        d/d gamma_a = +0.5 mu_a (gamma_a - mu_a^2)^{-3/2}
        d/d gamma_b = -0.5 mu_b (gamma_b - mu_b^2)^{-3/2}

    Both the estimate and the standard error are then scaled by
    sqrt(periods_per_year), leaving the t-ratio unchanged.

    VARIANCE CONVENTION. The expansion above is written on the moment estimator
    sigma^2 = gamma - mu^2, which is the ddof=0 variance; every other Sharpe
    ratio in this project (src.metrics, src.evaluation, the table builders, and
    each run's summary.json) uses the unbiased ddof=1 variance. The two Sharpe
    ratios differ by the constant factor sqrt((T-1)/T), so the delta and its
    standard error are both rescaled by it here. Because the constant is common
    to the estimate and the studentiser, the t-ratio, every studentised
    bootstrap p-value, and the shape of the percentile-t interval are all
    unchanged; only the reported point estimate and interval endpoints move, by
    0.18% at T=272. This is what puts the whole study on one variance
    convention. Cross-check: the rescaled delta equals `jk_delta_sharpe` and the
    `decompose_sharpe_difference` total, both of which are already ddof=1.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    T = len(a)
    if lag is None:
        lag = newey_west_lag_rule(T)

    mu_a, mu_b = a.mean(), b.mean()
    ga, gb = (a ** 2).mean(), (b ** 2).mean()
    va, vb = ga - mu_a ** 2, gb - mu_b ** 2
    if not (va > 0 and vb > 0):
        return np.nan, np.nan, int(lag)

    sr_a, sr_b = mu_a / np.sqrt(va), mu_b / np.sqrt(vb)
    delta = (sr_b - sr_a) * np.sqrt(periods_per_year)

    grad = np.array([
        -ga * va ** -1.5,
        +gb * vb ** -1.5,
        +0.5 * mu_a * va ** -1.5,
        -0.5 * mu_b * vb ** -1.5,
    ])
    V = np.column_stack([a, b, a ** 2, b ** 2])
    S = hac_covariance(V, lag)
    var = float(grad @ S @ grad) / T
    se = np.sqrt(max(var, 0.0)) * np.sqrt(periods_per_year)

    # Onto the ddof=1 convention used everywhere else (see docstring). A common
    # constant on both leaves the t-ratio and the studentised bootstrap intact.
    ddof1 = np.sqrt((T - 1) / T) if T > 1 else 1.0
    return float(delta * ddof1), float(se * ddof1), int(lag)


def pooled_sharpe_difference_se(
    a_list: Sequence[np.ndarray], b_list: Sequence[np.ndarray],
    lag: int | None = None, periods_per_year: float = 12.0,
) -> Tuple[float, float, int]:
    """(annualised POOLED Sharpe difference, its HAC delta-method SE, lag).

    The pooled contrast is the equally weighted mean of the per-pair Sharpe
    differences -- the primary endpoint. It is a smooth function of the stacked
    moment vector (mu_a^k, mu_b^k, gamma_a^k, gamma_b^k) over the K pairs, so
    the delta method applies with the per-pair gradients of
    `sharpe_difference_se` scaled by 1/K, evaluated against the joint HAC
    covariance of all 4K moment series. The cross-pair dependence that the
    per-pair SEs cannot see (the five books share most of their names and all
    of their months) is carried by the off-diagonal blocks rather than
    assumed away; with K=1 this reduces exactly to `sharpe_difference_se`.

    Carries the same ddof=1 rescaling as `sharpe_difference_se`; see that
    docstring. It has to, or the K=1 reduction above would no longer hold.
    """
    if not a_list or len(a_list) != len(b_list):
        return np.nan, np.nan, 0
    K = len(a_list)
    a_list = [np.asarray(a, dtype=np.float64) for a in a_list]
    b_list = [np.asarray(b, dtype=np.float64) for b in b_list]
    T = len(a_list[0])
    if lag is None:
        lag = newey_west_lag_rule(T)

    deltas: list[float] = []
    grads: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    for a, b in zip(a_list, b_list):
        mu_a, mu_b = a.mean(), b.mean()
        ga, gb = (a ** 2).mean(), (b ** 2).mean()
        va, vb = ga - mu_a ** 2, gb - mu_b ** 2
        if not (va > 0 and vb > 0):
            return np.nan, np.nan, int(lag)
        deltas.append(mu_b / np.sqrt(vb) - mu_a / np.sqrt(va))
        grads.append(np.array([
            -ga * va ** -1.5,
            +gb * vb ** -1.5,
            +0.5 * mu_a * va ** -1.5,
            -0.5 * mu_b * vb ** -1.5,
        ]))
        cols.extend([a, b, a ** 2, b ** 2])

    delta = float(np.mean(deltas)) * np.sqrt(periods_per_year)
    grad = np.concatenate(grads) / float(K)
    V = np.column_stack(cols)
    S = hac_covariance(V, lag)
    var = float(grad @ S @ grad) / T
    se = np.sqrt(max(var, 0.0)) * np.sqrt(periods_per_year)

    ddof1 = np.sqrt((T - 1) / T) if T > 1 else 1.0
    return float(delta * ddof1), float(se * ddof1), int(lag)


def sharpe_linear_combination(
    series: Sequence[np.ndarray], weights: Sequence[float],
    lag: int | None = None, periods_per_year: float = 12.0,
) -> Tuple[float, float, int]:
    """(annualised sum_k w_k SR_k, its HAC delta-method SE, lag used).

    The strict generalisation of the two estimators above. `sharpe_difference_se`
    is the case K=2 with weights (-1, +1); `pooled_sharpe_difference_se` is the
    case of 2K series with weights (-1/K, ..., +1/K, ...). Both reductions are
    exact, not approximate, and are asserted as tests.

    It exists because the decomposition raises an estimand neither covers.
    Whether the GAP between the two steps is the same under two training
    schedules is a contrast of contrasts:

        (shape_cm - scale_cm) - (shape_fx - scale_fx)
          = SR(int_cm) - 2 SR(sm_cm) + SR(pct_cm)
          - SR(int_fx) + 2 SR(sm_fx) - SR(pct_fx)

    which is this function at weights (1, -2, 1, -1, 2, -1). Answering it by
    comparing two retention ratios instead -- the quotient of two estimates,
    which carries no standard error of its own -- is what this replaces. Note
    that the two steps share the scale-matched arm, so their errors are
    correlated and the gap is NOISIER than either part: it cannot be assembled
    from the two printed standard errors, only estimated jointly.

    Each SR_k = mu_k / sqrt(gamma_k - mu_k^2) is a smooth function of that
    series' own two moments, so the combination is a smooth function of the
    stacked 2K-vector and the delta method applies with per-series gradient

        d SR / d mu    = +gamma (gamma - mu^2)^{-3/2}
        d SR / d gamma = -0.5 mu (gamma - mu^2)^{-3/2}

    scaled by w_k and evaluated against the JOINT HAC covariance of all 2K
    moment series, so cross-series dependence is carried rather than assumed.
    Series carrying zero weight are dropped before anything is estimated: they
    contribute nothing to the gradient, and keeping them would let an unrelated
    series' scale perturb the conditioning of the covariance.

    Same ddof=1 rescaling as the two estimators it generalises; it has to carry
    it, or the reductions above would not hold.

    Raises on series of unequal length rather than truncating: these are paired
    monthly books, and a silently shortened one would be a different estimand.
    """
    if len(series) != len(weights):
        raise ValueError(
            f"{len(series)} series against {len(weights)} weights")
    arrs = [np.asarray(x, dtype=np.float64).ravel() for x in series]
    if not arrs:
        return np.nan, np.nan, 0
    lengths = {len(x) for x in arrs}
    if len(lengths) != 1:
        raise ValueError(
            "series do not share a common date index: lengths "
            f"{sorted(lengths)}; align them before combining")
    T = lengths.pop()
    if lag is None:
        lag = newey_west_lag_rule(T)
    kept = [(float(w), x) for w, x in zip(weights, arrs) if float(w) != 0.0]
    if not kept:
        return np.nan, np.nan, int(lag)

    total = 0.0
    grads: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    for w, x in kept:
        mu = x.mean()
        g = (x ** 2).mean()
        v = g - mu ** 2
        if not v > 0:
            return np.nan, np.nan, int(lag)
        total += w * mu / np.sqrt(v)
        grads.append(w * np.array([+g * v ** -1.5, -0.5 * mu * v ** -1.5]))
        cols.extend([x, x ** 2])

    delta = total * np.sqrt(periods_per_year)
    grad = np.concatenate(grads)
    S = hac_covariance(np.column_stack(cols), lag)
    var = float(grad @ S @ grad) / T
    se = np.sqrt(max(var, 0.0)) * np.sqrt(periods_per_year)

    ddof1 = np.sqrt((T - 1) / T) if T > 1 else 1.0
    return float(delta * ddof1), float(se * ddof1), int(lag)


# ---------------------------------------------------------------------------
# Classical comparator and the two channel tests
# ---------------------------------------------------------------------------
def jobson_korkie_memmel(a: np.ndarray, b: np.ndarray,
                         periods_per_year: float = 12.0) -> Tuple[float, float]:
    """Jobson-Korkie (1981) with Memmel's (2003) correction: (delta, se).

    The classical closed form for a paired Sharpe difference under iid normal
    returns. Reported alongside the HAC delta-method result as a transparency
    column: it is the test a reader is most likely to know, and showing that the
    robust and classical variants agree is what makes the choice of estimator a
    non-issue rather than something to defend.

        Var(dSR) = (1/T)[ 2(1-rho) + 0.5(SR_a^2 + SR_b^2 - 2 SR_a SR_b rho^2) ]

    in per-period units; both delta and se are then annualised by sqrt(ppy).
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    T = len(a)
    sa = a.mean() / a.std(ddof=1)
    sb = b.mean() / b.std(ddof=1)
    rho = float(np.corrcoef(a, b)[0, 1])
    var = (1.0 / T) * (2.0 * (1.0 - rho)
                       + 0.5 * (sa ** 2 + sb ** 2 - 2.0 * sa * sb * rho ** 2))
    k = np.sqrt(periods_per_year)
    return float((sb - sa) * k), float(np.sqrt(max(var, 0.0)) * k)


def mean_difference_test(a: np.ndarray, b: np.ndarray, lag: int | None = None,
                         periods_per_year: float = 12.0) -> dict:
    """HAC test on the mean return difference -- the NUMERATOR channel."""
    from scipy.stats import t as _t
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = b - a
    T = len(d)
    if lag is None:
        lag = newey_west_lag_rule(T)
    se = float(np.sqrt(hac_covariance(d.reshape(-1, 1), lag)[0, 0] / T))
    t = d.mean() / se if se > 0 else np.nan
    return {
        "delta_mean_ann": float(d.mean() * periods_per_year),
        "se_ann": float(se * periods_per_year),
        "t": float(t), "p": float(2.0 * _t.sf(abs(t), df=T - 1)) if np.isfinite(t) else np.nan,
        "nw_lag": int(lag),
    }


def log_volatility_ratio_test(a: np.ndarray, b: np.ndarray, lag: int | None = None,
                              periods_per_year: float = 12.0) -> dict:
    """HAC delta-method test on log(sigma_b / sigma_a) -- the DENOMINATOR channel.

    The log ratio rather than the raw difference: it is symmetric in the two
    arms, its sampling distribution is far closer to normal, and it is invariant
    to the annualisation constant. With v = gamma - mu^2 and L = (log v_b - log v_a)/2,

        dL/d mu_a    = +mu_a / v_a        dL/d gamma_a = -1 / (2 v_a)
        dL/d mu_b    = -mu_b / v_b        dL/d gamma_b = +1 / (2 v_b)

    evaluated against the same HAC covariance of (a, b, a^2, b^2) used for the
    Sharpe difference, so the two channel tests are mutually consistent.
    """
    from scipy.stats import norm
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    T = len(a)
    if lag is None:
        lag = newey_west_lag_rule(T)
    mu_a, mu_b = a.mean(), b.mean()
    ga, gb = (a ** 2).mean(), (b ** 2).mean()
    va, vb = ga - mu_a ** 2, gb - mu_b ** 2
    if not (va > 0 and vb > 0):
        return {}
    L = 0.5 * (np.log(vb) - np.log(va))
    grad = np.array([mu_a / va, -mu_b / vb, -0.5 / va, 0.5 / vb])
    V = np.column_stack([a, b, a ** 2, b ** 2])
    se = float(np.sqrt(max(grad @ hac_covariance(V, lag) @ grad, 0.0) / T))
    t = L / se if se > 0 else np.nan
    k = np.sqrt(periods_per_year)
    # The ratio, its log, the standard error, t and p are all invariant to the
    # variance convention, since the T-1 factor cancels. Only the two reported
    # LEVELS are not, so they are stated on the ddof=1 convention the rest of
    # the project uses -- otherwise the same book carries two volatilities.
    ddof1 = np.sqrt(T / (T - 1)) if T > 1 else 1.0
    return {
        "log_vol_ratio": float(L),
        "vol_ratio": float(np.exp(L)),
        "vol_a_ann": float(np.sqrt(va) * k * ddof1),
        "vol_b_ann": float(np.sqrt(vb) * k * ddof1),
        "delta_vol_ann": float((np.sqrt(vb) - np.sqrt(va)) * k * ddof1),
        "se_log_ratio": se, "t": float(t),
        "p": float(2.0 * norm.sf(abs(t))) if np.isfinite(t) else np.nan,
        "nw_lag": int(lag),
    }


def pitman_morgan_test(a: np.ndarray, b: np.ndarray) -> dict:
    """Pitman (1939) / Morgan (1939) test of equal variances in PAIRED samples.

    Var(a) = Var(b) if and only if Corr(a+b, a-b) = 0, so the classical test is
    just a correlation test on the sum and the difference. Assumes bivariate
    normality and independence over time, so it is reported as the classical
    comparator to `log_volatility_ratio_test` rather than as the headline: if
    the two agree, the volatility channel does not rest on the HAC machinery.
    """
    from scipy.stats import t as _t
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = len(a)
    r = float(np.corrcoef(a + b, a - b)[0, 1])
    if abs(r) >= 1.0 or n < 4:
        return {}
    t = r * np.sqrt((n - 2) / (1.0 - r ** 2))
    return {"corr_sum_diff": r, "t": float(t),
            "p": float(2.0 * _t.sf(abs(t), df=n - 2)), "n_obs": int(n)}


def decompose_sharpe_difference(a: np.ndarray, b: np.ndarray,
                                periods_per_year: float = 12.0) -> dict:
    r"""Exact algebraic split of SR_b - SR_a into a return and a volatility channel.

        SR_b - SR_a = (mu_b - mu_a)/sigma_b  +  mu_a (1/sigma_b - 1/sigma_a)
                      \_______________/         \______________________/
                        return channel             volatility channel

    The identity is exact, so this is an ATTRIBUTION of one rejected hypothesis
    rather than a second and third hypothesis test. That distinction matters for
    multiplicity: no correction is owed for reporting where an effect came from.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    k = np.sqrt(periods_per_year)
    mu_a, mu_b = a.mean(), b.mean()
    sa, sb = a.std(ddof=1), b.std(ddof=1)
    ret_ch = (mu_b - mu_a) / sb * k
    vol_ch = mu_a * (1.0 / sb - 1.0 / sa) * k
    total = (mu_b / sb - mu_a / sa) * k
    return {
        "delta_sharpe": float(total),
        "return_channel": float(ret_ch),
        "volatility_channel": float(vol_ch),
        "return_share": float(ret_ch / total) if total != 0 else np.nan,
        "volatility_share": float(vol_ch / total) if total != 0 else np.nan,
        "residual_check": float(total - ret_ch - vol_ch),
    }


# ---------------------------------------------------------------------------
# Circular block bootstrap
# ---------------------------------------------------------------------------
def _circular_block_index(rng: np.random.Generator, n: int, block: int) -> np.ndarray:
    """Indices for one circular moving-block resample of length n."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
    return idx % n


def _block_length(n: int) -> int:
    return max(1, int(round(n ** (1.0 / 3.0))))


def paired_sharpe_test(a: pd.Series, b: pd.Series, n_boot: int = 4000,
                       seed: int = 0, periods_per_year: float = 12.0,
                       block: int | None = None) -> dict:
    """Paired test of SR(b) - SR(a) on series sharing a date index.

    Reports the delta-method HAC t-test and a studentised (bootstrap-t) p-value
    with a symmetric percentile-t interval. Studentising is what buys the
    accuracy: the interval has coverage error O(T^-1) against O(T^-1/2) for a
    raw percentile interval.
    """
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    n = len(joined)
    if n < 24:
        return {}
    A = joined["a"].to_numpy(dtype=np.float64)
    B = joined["b"].to_numpy(dtype=np.float64)

    delta, se, lag = sharpe_difference_se(A, B, periods_per_year=periods_per_year)
    t_stat = delta / se if (np.isfinite(se) and se > 0) else np.nan

    blk = _block_length(n) if block is None else int(block)
    rng = np.random.default_rng(seed)
    t_boot = np.full(n_boot, np.nan)
    d_boot = np.full(n_boot, np.nan)
    for i in range(n_boot):
        idx = _circular_block_index(rng, n, blk)
        d_i, se_i, _ = sharpe_difference_se(A[idx], B[idx], lag=lag,
                                            periods_per_year=periods_per_year)
        d_boot[i] = d_i
        if np.isfinite(se_i) and se_i > 0:
            t_boot[i] = (d_i - delta) / se_i

    ok = np.isfinite(t_boot)
    if ok.sum() > 50 and np.isfinite(t_stat):
        # Add-one correction keeps the p-value off the resolution floor.
        p_boot = (1.0 + (np.abs(t_boot[ok]) >= abs(t_stat)).sum()) / (ok.sum() + 1.0)
        q95 = float(np.percentile(np.abs(t_boot[ok]), 95))
        ci = (delta - q95 * se, delta + q95 * se)
    else:
        p_boot, ci = np.nan, (np.nan, np.nan)

    from scipy.stats import t as _t
    p_hac = float(2.0 * _t.sf(abs(t_stat), df=n - 1)) if np.isfinite(t_stat) else np.nan

    sr = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(periods_per_year)
    return {
        "n_obs": int(n),
        "sharpe_a": float(sr(A)), "sharpe_b": float(sr(B)),
        "delta_sharpe": float(delta),
        "se_delta_sharpe": float(se),
        "t_delta_sharpe": float(t_stat) if np.isfinite(t_stat) else np.nan,
        "p_delta_hac": p_hac,
        "p_delta_studentised": float(p_boot) if np.isfinite(p_boot) else np.nan,
        "ci_low": float(ci[0]) if np.isfinite(ci[0]) else np.nan,
        "ci_high": float(ci[1]) if np.isfinite(ci[1]) else np.nan,
        "nw_lag": int(lag), "block_length": int(blk),
        "return_correlation": float(np.corrcoef(A, B)[0, 1]),
        "mean_diff_ann": float((B - A).mean() * periods_per_year),
    }


def contrast_shift_test(
    arms_a: Sequence[np.ndarray], arms_b: Sequence[np.ndarray],
    weights: Sequence[float], n_boot: int = 4000, seed: int = 0,
    periods_per_year: float = 12.0, block: int | None = None,
) -> dict:
    """Does a weighted contrast of Sharpe ratios MOVE between two regimes?

    `arms_a` and `arms_b` are the same arms estimated under two regimes -- two
    training schedules, two cost conventions -- and `weights` is the contrast
    read off both. The statistic is

        shift = sum_k w_k SR(b_k) - sum_k w_k SR(a_k)

    which is `sharpe_linear_combination` on the concatenation at weights
    (-w, +w), so the covariance BETWEEN the regimes is carried rather than
    assumed: the two regimes are the same months on the same universe, and
    treating them as independent would overstate the standard error badly.

    Reported with the delta-method HAC t-ratio and a studentised bootstrap on
    circular blocks, the same pivot `paired_sharpe_test` uses, because the raw
    percentile interval has error O(T^-1/2) against O(T^-1).

    Returns {} rather than a NaN-filled dict when the sample is too short to
    estimate: a caller writing an artefact should omit the field, not ship an
    empty one.

    The statistic is antisymmetric by construction -- swapping the regimes
    negates `shift` and leaves `se` unchanged, since the standard error is a
    quadratic form in a gradient whose sign flips.
    """
    A = [np.asarray(x, dtype=np.float64).ravel() for x in arms_a]
    B = [np.asarray(x, dtype=np.float64).ravel() for x in arms_b]
    if len(A) != len(B) or len(A) != len(weights):
        raise ValueError(
            f"{len(A)} arms against {len(B)} and {len(weights)} weights")
    if not A:
        return {}
    n = len(A[0])
    if n < 24 or any(len(x) != n for x in A + B):
        return {}

    w = [float(x) for x in weights]
    stacked = list(A) + list(B)
    signed = [-x for x in w] + w
    shift, se, lag = sharpe_linear_combination(
        stacked, signed, periods_per_year=periods_per_year)
    if not np.isfinite(shift):
        return {}
    t_stat = shift / se if (np.isfinite(se) and se > 0) else np.nan

    blk = _block_length(n) if block is None else int(block)
    rng = np.random.default_rng(seed)
    t_boot = np.full(n_boot, np.nan)
    for i in range(n_boot):
        idx = _circular_block_index(rng, n, blk)
        d_i, se_i, _ = sharpe_linear_combination(
            [x[idx] for x in stacked], signed, lag=lag,
            periods_per_year=periods_per_year)
        if np.isfinite(se_i) and se_i > 0 and np.isfinite(d_i):
            t_boot[i] = (d_i - shift) / se_i

    ok = np.isfinite(t_boot)
    if ok.sum() > 50 and np.isfinite(t_stat):
        p_boot = (1.0 + (np.abs(t_boot[ok]) >= abs(t_stat)).sum()) / (ok.sum() + 1.0)
        q95 = float(np.percentile(np.abs(t_boot[ok]), 95))
        ci = (shift - q95 * se, shift + q95 * se)
    else:
        p_boot, ci = np.nan, (np.nan, np.nan)

    from scipy.stats import t as _t
    p_hac = float(2.0 * _t.sf(abs(t_stat), df=n - 1)) if np.isfinite(t_stat) else np.nan

    return {
        "n_obs": int(n),
        "shift": float(shift),
        "se": float(se),
        "t": float(t_stat) if np.isfinite(t_stat) else np.nan,
        "p_hac": p_hac,
        "p_studentised": float(p_boot) if np.isfinite(p_boot) else np.nan,
        "ci_low": float(ci[0]) if np.isfinite(ci[0]) else np.nan,
        "ci_high": float(ci[1]) if np.isfinite(ci[1]) else np.nan,
        "nw_lag": int(lag), "block_length": int(blk), "n_boot": int(n_boot),
        "weights": list(w),
    }


# ---------------------------------------------------------------------------
# Joint family bootstrap -> Romano-Wolf
# ---------------------------------------------------------------------------
def joint_family_test(pairs: Mapping[str, Tuple[pd.Series, pd.Series]],
                      n_boot: int = 4000, seed: int = 0,
                      periods_per_year: float = 12.0,
                      pooled_name: str | None = "pooled") -> dict:
    """Test a family of paired Sharpe contrasts off ONE bootstrap.

    Every contrast is recomputed on the SAME resampled months, so the
    cross-contrast dependence is carried by the bootstrap rather than assumed.
    That is what makes the Romano-Wolf stepdown valid here and what makes the
    pooled average contrast testable without a correlation assumption.

    Returns per-contrast statistics, Romano-Wolf adjusted p-values, and -- if
    `pooled_name` is set -- the equally weighted average contrast across the
    family, which is the natural primary endpoint when a single hypothesis is
    being tested through several objectives.
    """
    names = list(pairs)
    # Align every series on the common date index so one resample indexes all.
    frames = []
    for k in names:
        a, b = pairs[k]
        frames.append(a.rename((k, "a")))
        frames.append(b.rename((k, "b")))
    joined = pd.concat(frames, axis=1).dropna()
    n = len(joined)
    if n < 24 or not names:
        return {}

    A = {k: joined[(k, "a")].to_numpy(dtype=np.float64) for k in names}
    B = {k: joined[(k, "b")].to_numpy(dtype=np.float64) for k in names}

    point, se, tstat, lags = {}, {}, {}, {}
    for k in names:
        d, s, lag = sharpe_difference_se(A[k], B[k], periods_per_year=periods_per_year)
        point[k], se[k], lags[k] = d, s, lag
        tstat[k] = d / s if (np.isfinite(s) and s > 0) else np.nan

    # Pooled contrast with its own HAC delta-method SE: the same
    # estimator family as the per-objective rows, extended to the stacked
    # 4K-moment vector so cross-objective dependence enters analytically
    # through the off-diagonal HAC blocks.
    a_stack = [A[k] for k in names]
    b_stack = [B[k] for k in names]
    pooled_point, pooled_se, pooled_lag = pooled_sharpe_difference_se(
        a_stack, b_stack, periods_per_year=periods_per_year)
    pooled_t = (pooled_point / pooled_se
                if (np.isfinite(pooled_se) and pooled_se > 0) else np.nan)

    blk = _block_length(n)
    rng = np.random.default_rng(seed)
    t_boot = np.full((n_boot, len(names)), np.nan)
    pooled_boot = np.full(n_boot, np.nan)
    pooled_t_boot = np.full(n_boot, np.nan)
    for i in range(n_boot):
        idx = _circular_block_index(rng, n, blk)
        for j, k in enumerate(names):
            d_i, se_i, _ = sharpe_difference_se(A[k][idx], B[k][idx], lag=lags[k],
                                                periods_per_year=periods_per_year)
            if np.isfinite(se_i) and se_i > 0:
                t_boot[i, j] = (d_i - point[k]) / se_i
        # Genuinely studentised pooled pivot: each replication's
        # pooled contrast is centred at the point estimate and scaled by ITS
        # OWN delta-method SE, exactly as the per-objective pivots above. The
        # previous implementation compared unstudentised centred draws, so
        # only the per-objective statistics were studentised while the primary
        # endpoint's key claimed it was.
        d_pool, se_pool, _ = pooled_sharpe_difference_se(
            [a[idx] for a in a_stack], [b[idx] for b in b_stack],
            lag=pooled_lag, periods_per_year=periods_per_year)
        pooled_boot[i] = d_pool
        if np.isfinite(se_pool) and se_pool > 0:
            pooled_t_boot[i] = (d_pool - pooled_point) / se_pool

    ok_pool = np.isfinite(pooled_t_boot)
    if ok_pool.sum() > 50 and np.isfinite(pooled_t):
        # Add-one correction keeps the p-value off the resolution floor.
        p_pooled = (1.0 + (np.abs(pooled_t_boot[ok_pool]) >= abs(pooled_t)).sum()) \
            / (ok_pool.sum() + 1.0)
        q95_t = float(np.percentile(np.abs(pooled_t_boot[ok_pool]), 95))
        pooled_ci = (pooled_point - q95_t * pooled_se,
                     pooled_point + q95_t * pooled_se)
    else:
        p_pooled, pooled_ci = np.nan, (np.nan, np.nan)

    rw = romano_wolf({k: tstat[k] for k in names}, t_boot, names)

    out = {
        "contrasts": {
            k: {
                "delta_sharpe": point[k], "se": se[k], "t": tstat[k],
                "p_romano_wolf": rw[k],
                "nw_lag": lags[k],
            } for k in names
        },
        "n_obs": int(n), "block_length": int(blk), "n_boot": int(n_boot),
    }
    if pooled_name:
        out[pooled_name] = {
            "delta_sharpe": pooled_point,
            # HAC delta-method SE of the pooled contrast, consistent with the
            # per-objective rows; the bootstrap SD of the pooled draws is kept
            # as a transparency column.
            "se": pooled_se,
            "se_bootstrap": float(np.nanstd(pooled_boot, ddof=1)),
            "t": float(pooled_t) if np.isfinite(pooled_t) else np.nan,
            "p_studentised": float(p_pooled) if np.isfinite(p_pooled) else np.nan,
            "ci_low": float(pooled_ci[0]), "ci_high": float(pooled_ci[1]),
            "nw_lag": int(pooled_lag),
            "n_members": len(names),
        }
    return out


def romano_wolf(tstats: Mapping[str, float], t_boot: np.ndarray,
                names: Sequence[str]) -> Dict[str, float]:
    """Romano-Wolf stepdown adjusted p-values from a joint bootstrap.

    `t_boot` is (n_boot x len(names)) of centred bootstrap t-statistics. At each
    step the null distribution is the max |t| over the hypotheses still under
    test, so dependence across hypotheses is exploited rather than bounded.
    Adjusted p-values are enforced monotone in the stepdown order.
    """
    order = sorted(names, key=lambda k: -abs(tstats[k]) if np.isfinite(tstats[k]) else np.inf)
    remaining = list(range(len(names)))
    index_of = {k: i for i, k in enumerate(names)}
    adj: Dict[str, float] = {}
    prev = 0.0
    for k in order:
        if not np.isfinite(tstats[k]):
            adj[k] = np.nan
            continue
        cols = [i for i in remaining]
        sub = t_boot[:, cols]
        maxt = np.nanmax(np.abs(sub), axis=1)
        maxt = maxt[np.isfinite(maxt)]
        if maxt.size == 0:
            adj[k] = np.nan
            continue
        p = (1.0 + (maxt >= abs(tstats[k])).sum()) / (maxt.size + 1.0)
        prev = min(1.0, max(prev, float(p)))  # monotone in stepdown order
        adj[k] = prev
        remaining.remove(index_of[k])
    return adj


def benjamini_hochberg(pvalues: Mapping[str, float], q: float = 0.10) -> Dict[str, float]:
    """Benjamini-Hochberg adjusted p-values (FDR control) for exploratory tiers."""
    keys = [k for k in pvalues if np.isfinite(pvalues[k])]
    m = len(keys)
    if m == 0:
        return {k: np.nan for k in pvalues}
    order = sorted(keys, key=lambda k: pvalues[k])
    out: Dict[str, float] = {}
    prev = 1.0
    for i in range(m - 1, -1, -1):
        k = order[i]
        val = min(prev, float(pvalues[k]) * m / (i + 1))
        out[k] = min(1.0, val)
        prev = out[k]
    for k in pvalues:
        out.setdefault(k, np.nan)
    return out

"""Performance + ranking metrics.

NDCG takes relevance from an explicit `labels` series of integer grades -- the
same {0..n_bins-1} bins fed to the booster -- rather than from raw returns,
which a handful of huge-return outliers per query would dominate.

Sharpe inference carries a Newey-West HAC standard error (Lo 2002, with the
Mertens 2002 small-sample skew and kurtosis correction) and a Probabilistic
Sharpe Ratio (Bailey & Lopez de Prado 2014).
"""
from __future__ import annotations

from typing import Literal, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau, norm, skew, kurtosis

from .config import PERIODS_PER_YEAR


# ---------------------------------------------------------------------------
# Stamping convention
# ---------------------------------------------------------------------------
def earned_month(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Month in which a return stamped at each rebalance was actually earned.

    Every per-date series in this project is stamped at the rebalance `tau`
    that FORMED the book, but the return is earned over `(tau, next_tau]`,
    i.e. during the month after `tau`'s. Any calendar slicing -- regime
    windows, per-year buckets, drawdown episode dates -- must therefore be
    done on this re-stamped index, or every boundary lands one month late.

    Monthly period arithmetic, not a `MonthEnd` offset: a rebalance is the
    last TRADING day of its month, so `MonthEnd(1)` applied to 2003-05-30
    would return 2003-05-31 -- the same month -- and silently do nothing.
    """
    idx = pd.DatetimeIndex(index)
    return (idx.to_period("M") + 1).to_timestamp(how="end").normalize()


def on_earned_month(obj):
    """`obj` (Series or DataFrame) re-stamped on the month its return was earned.

    The single way to apply the convention, so calendar slicing cannot drift
    between the tables and the figures.
    """
    return obj.set_axis(earned_month(obj.index))


# ---------------------------------------------------------------------------
# Portfolio performance
# ---------------------------------------------------------------------------
def perf_summary(pnl: pd.Series, periods_per_year: int = PERIODS_PER_YEAR) -> dict:
    pnl = pnl.dropna()
    if pnl.empty:
        return {}
    mu = pnl.mean() * periods_per_year
    vol = pnl.std() * np.sqrt(periods_per_year)
    sharpe = mu / vol if vol > 0 else np.nan
    # Downside deviation is the root-mean-square shortfall below the target,
    # taken over the WHOLE sample: sqrt(E[min(r, 0)^2]). Using
    # `pnl[pnl < 0].std()` instead -- the dispersion of the losses about their
    # own mean, on the loss subsample only -- is a different and materially
    # smaller quantity, and it inflates Sortino.
    shortfall = np.minimum(pnl.to_numpy(dtype=float), 0.0)
    downside = float(np.sqrt((shortfall ** 2).mean())) * np.sqrt(periods_per_year)
    sortino = mu / downside if downside and downside > 0 else np.nan
    cum = (1.0 + pnl).cumprod()
    # A path that reaches or crosses zero is ruin: the drawdown is 100% and the
    # series has no meaningful continuation. Without this guard `cum` changes
    # sign and `cum / peak - 1` returns values far below -1 -- the standalone
    # long leg, which carries the book's full gross exposure without the
    # offsetting short, reported an "MDD" of 2209% on exactly this path.
    if bool((cum <= 0.0).any()):
        mdd = 1.0
    else:
        peak = cum.cummax()
        mdd = -float((cum / peak - 1.0).min())
    calmar = mu / mdd if mdd > 0 else np.nan
    pos = (pnl > 0).mean()
    avg_p = pnl[pnl > 0].mean() if (pnl > 0).any() else np.nan
    avg_l = -pnl[pnl < 0].mean() if (pnl < 0).any() else np.nan
    out = {
        "E[Returns]": mu,
        "Volatility": vol,
        "Sharpe": sharpe,
        "DownsideDev": downside,
        "MDD": mdd,
        "Sortino": sortino,
        "Calmar": calmar,
        "PctPositive": pos,
        "AvgP/AvgL": (avg_p / avg_l) if avg_l and avg_l > 0 else np.nan,
        "Sharpe_SE": sharpe_se_mertens(pnl, periods_per_year),
        # No explicit lag: the automatic bandwidth is evaluated at this series'
        # own length, so subperiod slices do not inherit the full-sample rule.
        "Sharpe_NW_SE": sharpe_se_nw(pnl, periods_per_year=periods_per_year),
        "PSR_above_0": psr(pnl, sr_threshold=0.0, periods_per_year=periods_per_year),
    }
    return out


# ---------------------------------------------------------------------------
# Excess-return convention
# ---------------------------------------------------------------------------
def excess_return(pnl: pd.Series,
                  rf: Optional[pd.Series],
                  net_investment: float) -> pd.Series:
    """Convert a book's realised return to an excess return.

    A Sharpe ratio is defined on an excess return, while the backtest
    accumulates a weighted sum of asset returns with no cash term. The identity
    relating the two,

        sum_i w_i (r_i - rf) = sum_i w_i r_i - rf * sum_i w_i,

    makes the correction proportional to NET investment -- the signed sum of the
    weights -- and independent of gross exposure. Three consequences, and all
    three are load-bearing in this project:

      * A dollar-neutral long-short book has zero net investment, so its raw
        series already IS its excess series. Nothing in the headline results is
        touched by this function, which is why `factor_regression` also uses the
        book return as-is.
      * A long-only book at gross G gives up G * rf: one unit of equity whose
        opportunity cost is forgone, plus G - 1 units of borrowed cash.
      * A short-only book is a net LENDER. Its proceeds sit in cash, so the term
        flips sign and the correction is a credit.

    The resulting Sharpe ratio is invariant to a common rescaling of the book,
    which is what lets a one-sided diagnostic struck at a leg's own scale be
    compared with the same book delevered, at matched volatility.

    Parameters
    ----------
    pnl : per-period realised return of the book.
    rf : per-period risk-free return on the SAME stamping convention as `pnl`.
        `None` degrades to the uncorrected convention rather than guessing.
    net_investment : signed sum of the weights, in units of equity. Positive for
        a net-long book, negative for a net-short one, zero for a dollar-neutral
        one.

    Notes
    -----
    `rf` is aligned on `pnl`'s index. A period of `pnl` with no `rf` observation
    raises rather than being silently treated as a zero rate: a missing rate is
    an unusable rate, and quietly zeroing it would flatter a net-long book.
    """
    if rf is None or float(net_investment) == 0.0:
        return pnl
    r = rf.reindex(pnl.index)
    missing = r.isna() & pnl.notna()
    if bool(missing.any()):
        first = pnl.index[missing][0]
        raise ValueError(
            f"no risk-free observation for {int(missing.sum())} of {len(pnl)} periods "
            f"(first at {first}); refresh the Ken French cache rather than "
            "reporting an excess return against a rate that is not there"
        )
    return pnl - float(net_investment) * r


# ---------------------------------------------------------------------------
# Sharpe inference: Mertens (2002) small-sample SE; Newey-West HAC SE
# ---------------------------------------------------------------------------
def sharpe_se_mertens(pnl: pd.Series, periods_per_year: int = PERIODS_PER_YEAR) -> float:
    """Mertens (2002) IID small-sample SE of annualized Sharpe with skew/kurt."""
    x = pnl.dropna().values
    n = len(x)
    if n < 10:
        return float("nan")
    mu, sd = x.mean(), x.std(ddof=1)
    if sd <= 0 or not np.isfinite(sd):
        return float("nan")
    sr = mu / sd                       # per-period SR
    g3 = float(skew(x, bias=False))
    g4 = float(kurtosis(x, fisher=False, bias=False))
    var_per = (1.0 - g3 * sr + 0.25 * (g4 - 1.0) * sr * sr) / n
    if var_per <= 0:
        return float("nan")
    return float(np.sqrt(var_per) * np.sqrt(periods_per_year))


def _newey_west_var(x: np.ndarray, lag: int) -> float:
    n = len(x)
    if n <= 1:
        return float("nan")
    z = x - x.mean()
    g0 = float((z * z).sum() / n)
    s = g0
    for k in range(1, min(lag, n - 1) + 1):
        gk = float((z[k:] * z[:-k]).sum() / n)
        w = 1.0 - k / (lag + 1.0)
        s += 2.0 * w * gk
    return s


def sharpe_se_nw(pnl: pd.Series, lag: int | None = None,
                 periods_per_year: int = PERIODS_PER_YEAR) -> float:
    """Newey-West HAC SE of annualized Sharpe via the delta method on Lo (2002).

    Variance of per-period Sharpe under autocorrelated returns is approximately
    (1 + 0.5*SR^2) * V_NW(returns) / (sigma^2 * n). We then annualize.

    `lag` defaults to the protocol's automatic bandwidth evaluated at the
    REALISED sample length, matching `inference.newey_west_lag_rule`. A constant
    bandwidth would not do: `STATS.newey_west_lag` (4) is the rule's own answer
    at n=264 but wrong on every subperiod slice -- and the subperiod
    error bars are the main consumer of this function.
    """
    x = pnl.dropna().values
    n = len(x)
    if n < 10:
        return float("nan")
    if lag is None:
        lag = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
        lag = max(0, min(lag, n - 1))
    sd = x.std(ddof=1)
    if sd <= 0 or not np.isfinite(sd):
        return float("nan")
    sr = x.mean() / sd
    v_nw = _newey_west_var(x, lag=lag)
    if v_nw <= 0 or not np.isfinite(v_nw):
        return float("nan")
    # SE of per-period SR ~ sqrt(v_nw / (sd^2 * n) + 0.5 * sr^2 / n)
    var_sr_per = v_nw / (sd * sd * n) + 0.5 * sr * sr / n
    if var_sr_per <= 0:
        return float("nan")
    return float(np.sqrt(var_sr_per) * np.sqrt(periods_per_year))


def psr(pnl: pd.Series, sr_threshold: float = 0.0,
        periods_per_year: int = PERIODS_PER_YEAR) -> float:
    """Probabilistic Sharpe Ratio: P(true SR > threshold) under Mertens (2002)."""
    x = pnl.dropna().values
    n = len(x)
    if n < 10:
        return float("nan")
    sd = x.std(ddof=1)
    if sd <= 0 or not np.isfinite(sd):
        return float("nan")
    sr_per = x.mean() / sd
    thr_per = sr_threshold / np.sqrt(periods_per_year)
    g3 = float(skew(x, bias=False))
    g4 = float(kurtosis(x, fisher=False, bias=False))
    denom = 1.0 - g3 * sr_per + 0.25 * (g4 - 1.0) * sr_per * sr_per
    if denom <= 0:
        return float("nan")
    z = (sr_per - thr_per) * np.sqrt(n - 1) / np.sqrt(denom)
    return float(norm.cdf(z))
# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------
def _ndcg_at_k(scores: np.ndarray, rel: np.ndarray, k: int) -> float:
    if len(scores) == 0:
        return np.nan
    k = min(k, len(scores))
    order = np.argsort(-scores)
    gains = rel[order][:k]
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((gains * discounts).sum())
    ideal = np.sort(rel)[::-1][:k]
    idcg = float((ideal * discounts).sum())
    return dcg / idcg if idcg > 0 else np.nan


def mean_ndcg(scores: pd.Series, fwd: pd.DataFrame, k: int = 100,
              side: Literal["long", "short"] = "long",
              labels: Optional[pd.Series] = None) -> float:
    """If `labels` is provided (integer bin grades), use those as relevance --
    matches what the LambdaMART loss optimizes. Otherwise fall
    back to clipped raw returns."""
    vals = []
    for tau, s in scores.groupby(level="rebalance_date"):
        s = s.droplevel(0)
        if tau not in fwd.index.get_level_values(0):
            continue
        f = fwd.loc[tau]["fwd_ret"]
        common = s.index.intersection(f.index)
        if len(common) < k:
            continue
        s_v = s.loc[common].values
        f_v = f.loc[common].values
        if labels is not None:
            try:
                lab_tau = labels.loc[tau].reindex(common).values.astype(float)
            except KeyError:
                lab_tau = None
        else:
            lab_tau = None
        if side == "long":
            if lab_tau is not None:
                rel = lab_tau
            else:
                rel = np.maximum(f_v, 0.0)
            v = _ndcg_at_k(s_v, rel, k)
        else:
            if lab_tau is not None:
                # invert grades for the short side
                rel = (np.nanmax(lab_tau) - lab_tau) if np.isfinite(np.nanmax(lab_tau)) else np.maximum(-f_v, 0.0)
            else:
                rel = np.maximum(-f_v, 0.0)
            v = _ndcg_at_k(-s_v, rel, k)
        if np.isfinite(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else np.nan


def mean_kendall_tau(scores: pd.Series, fwd: pd.DataFrame) -> float:
    vals = []
    for tau, s in scores.groupby(level="rebalance_date"):
        s = s.droplevel(0)
        if tau not in fwd.index.get_level_values(0):
            continue
        f = fwd.loc[tau]["fwd_ret"]
        common = s.index.intersection(f.index)
        if len(common) < 20:
            continue
        t, _ = kendalltau(s.loc[common].values, f.loc[common].values)
        if np.isfinite(t):
            vals.append(t)
    return float(np.mean(vals)) if vals else np.nan


def ranking_summary(scores: pd.Series, fwd: pd.DataFrame, k: int = 100,
                    labels: Optional[pd.Series] = None) -> dict:
    return {
        "NDCG@k_long": mean_ndcg(scores, fwd, k=k, side="long", labels=labels),
        "NDCG@k_short": mean_ndcg(scores, fwd, k=k, side="short", labels=labels),
        "KendallTau": mean_kendall_tau(scores, fwd),
    }



# ---------------------------------------------------------------------------
# Rank information coefficient and traded-tail classification metrics
# ---------------------------------------------------------------------------
def rank_ic_by_date(scores: pd.Series, fwd: pd.DataFrame) -> pd.Series:
    """Per-date Spearman correlation between predicted and realized orderings.

    This is eq. (4.1) of the thesis and the statistic against which the applied
    literature judges signals. It is reported per date so that the mean and the
    information ratio (mean / std) can both be formed, and so that its own time
    series is available for subperiod work.
    """
    out = {}
    for tau, s in scores.groupby(level="rebalance_date"):
        s = s.droplevel(0)
        if tau not in fwd.index.get_level_values(0):
            continue
        f = fwd.loc[tau]["fwd_ret"]
        common = s.index.intersection(f.index)
        if len(common) < 20:
            continue
        r = spearmanr(s.loc[common].values, f.loc[common].values).statistic
        if np.isfinite(r):
            out[tau] = float(r)
    return pd.Series(out, dtype=float).sort_index()


def tail_classification(scores: pd.Series, fwd: pd.DataFrame, k: int = 100) -> dict:
    """Precision and recall of the traded tails against the realized tails.

    For an equally weighted fractile book only membership matters, so the
    economically relevant question is how much of the realized top (bottom) k
    the predicted top (bottom) k captures. With equal-sized predicted and
    realized sets precision and recall coincide; both are reported because they
    diverge as soon as the sets differ in size, and because a reader expects to
    see them named.
    """
    prec_l, prec_s, rec_l, rec_s = [], [], [], []
    for tau, s in scores.groupby(level="rebalance_date"):
        s = s.droplevel(0)
        if tau not in fwd.index.get_level_values(0):
            continue
        f = fwd.loc[tau]["fwd_ret"]
        common = s.index.intersection(f.index)
        n = len(common)
        if n < 2 * k:
            continue
        s_v, f_v = s.loc[common], f.loc[common]
        sr, fr = s_v.rank(ascending=False), f_v.rank(ascending=False)
        pred_l, real_l = set(s_v.index[sr <= k]), set(f_v.index[fr <= k])
        pred_s, real_s = set(s_v.index[sr > n - k]), set(f_v.index[fr > n - k])
        prec_l.append(len(pred_l & real_l) / max(len(pred_l), 1))
        rec_l.append(len(pred_l & real_l) / max(len(real_l), 1))
        prec_s.append(len(pred_s & real_s) / max(len(pred_s), 1))
        rec_s.append(len(pred_s & real_s) / max(len(real_s), 1))
    f_ = lambda v: float(np.mean(v)) if v else np.nan
    return {
        "precision_long": f_(prec_l), "recall_long": f_(rec_l),
        "precision_short": f_(prec_s), "recall_short": f_(rec_s),
    }


def tail_conditional_ic(scores: pd.Series, fwd: pd.DataFrame, k: int = 100) -> dict:
    """Rank IC computed WITHIN each predicted tail, not over the cross-section.

    The full-cross-section rank IC is dominated by the eight deciles that are
    never traded, so it can move for reasons the book never experiences. This
    statistic asks the complementary question: among the k names the model
    actually selects for a side, does its ordering of those names carry any
    information about their realised ordering?

    The distinction matters for interpreting an equally weighted fractile book.
    Within-tail ordering is IRRELEVANT to that book's return -- only membership
    matters -- so a tail-conditional IC near zero alongside a positive
    full-sample IC is not a defect. It is evidence about where the model's
    resolution actually lies, and it is reported here for that reason rather
    than as a performance criterion.

    Returned per side: the mean over dates, the standard error of that mean,
    and the implied t-statistic under independence across dates.
    """
    out: dict = {}
    for side in ("long", "short"):
        vals = []
        for tau, s in scores.groupby(level="rebalance_date"):
            s = s.droplevel(0)
            if tau not in fwd.index.get_level_values(0):
                continue
            f = fwd.loc[tau]["fwd_ret"]
            common = s.index.intersection(f.index)
            n = len(common)
            if n < 2 * k:
                continue
            s_v, f_v = s.loc[common], f.loc[common]
            sr = s_v.rank(ascending=False)
            sel = s_v.index[sr <= k] if side == "long" else s_v.index[sr > n - k]
            if len(sel) < 20:
                continue
            r = spearmanr(s_v.loc[sel].values, f_v.loc[sel].values).statistic
            if np.isfinite(r):
                vals.append(float(r))
        if vals:
            arr = np.asarray(vals, dtype=float)
            se = arr.std(ddof=1) / np.sqrt(len(arr))
            out[f"IC_within_{side}"] = float(arr.mean())
            out[f"IC_within_{side}_se"] = float(se)
            out[f"IC_within_{side}_t"] = float(arr.mean() / se) if se > 0 else np.nan
            out[f"IC_within_{side}_n"] = int(len(arr))
        else:
            out[f"IC_within_{side}"] = np.nan
            out[f"IC_within_{side}_se"] = np.nan
            out[f"IC_within_{side}_t"] = np.nan
            out[f"IC_within_{side}_n"] = 0
    return out

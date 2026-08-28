"""One-pass evaluation of a frozen score vector.

Every number the thesis reports about a single specification is produced here,
from the stored scores and the panel, in a single call. The motivation is
reviewer-facing: until now the width grid, the cost bridge, the leg
decomposition and the ranking diagnostics each lived in a separate ad hoc
script run after the fact, so reproducing a table meant knowing which script to
run and in which order. A reviewer should be able to run the sweep and find
every reported quantity already computed.

The surface produced per specification is:

  * the full grid of traded fraction x weighting scheme x execution regime
  * for each cell: return, volatility, Sharpe with two standard errors,
    Sortino, drawdown, turnover, realised names per side, and the same figures
    rescaled to a common volatility so returns are comparable across cells
  * the long and short legs, both additively (they sum to the book) and
    standalone (each normalised on its own)
  * the cost decomposition into spread, impact, borrow and financing
  * ranking quality: rank IC and its information ratio, Kendall's tau,
    NDCG on each tail, and precision/recall of the traded tails
  * the FF5+MOM spanning regression
  * the per-date series needed for paired inference against another
    specification, retained rather than summarised away

Nothing here fits or selects anything: it consumes frozen scores and is pure
accounting, so it can be re-run at any time without touching the models.
"""
from __future__ import annotations

import copy
import logging
from dataclasses import replace
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .config import BACKTEST, PERIODS_PER_YEAR
from . import backtest as bt
from . import metrics as mt
from . import factor_regression as fr

log = logging.getLogger("evaluation")

# The traded fractions of eq. (4.16). The narrowest is a concentration stress
# test rather than a candidate operating point. The quintile is the widest and
# is present so the grid brackets the headline decile on both sides: with the
# decile at one end, "wider is better" could only ever be read off a boundary.
DEFAULT_WIDTHS: tuple[float, ...] = (0.20, 0.10, 0.05, 0.025, 0.01)
DEFAULT_SCHEMES: tuple[str, ...] = ("inverse_vol", "equal")

# Isolated single-component stacks, so the gross-to-net bridge decomposes rather
# than reporting one haircut. Each entry zeroes every other component.
#
# Calibration notes:
#   * Commission floor 2 bp per side, added on top of the name's own quoted
#     half-spread. Institutional all-in commissions plus exchange/SEC fees run
#     0.5-2 bp, and anything higher would double-count execution frictions the
#     quoted spread already prices.
#   * Impact is the volatility-scaled square-root law, cost per traded dollar
#     = Y * sigma_daily * sqrt($traded / ADV) with Y = 0.5 -- the Toth et al.
#     (2011) cross-market estimate, whose 1/2 exponent Sato-Kanazawa (2025)
#     confirm stock by stock, mid-way between realized institutional desk
#     costs (Frazzini-Israel-Moskowitz 2018, Y ~ 0.2-0.5 for patient execution)
#     and the theoretical Grinold-Kahn end (Y ~ 0.7-1).
#     The previous flat 10 bp coefficient was 5-25x below this law for typical
#     name vols and, because capacity scales as 1/Y^2, badly overstated the AUM
#     at which impact overtakes spread.
COST_COMPONENTS: dict[str, dict] = {
    "spread": dict(tx_cost_bps=2.0),
    "impact": dict(impact_coef_sigma=0.5, adv_lookback_days=20),
    "borrow": dict(borrow_cost_bps_yr=50.0, hard_to_borrow_bps_yr=200.0,
                   hard_to_borrow_adv_threshold=20_000_000.0),
    "financing": dict(financing_spread_bps_yr=100.0),
}

REALISTIC: dict = dict(
    apply_tx_costs=True, tx_cost_bps=2.0,
    impact_coef_sigma=0.5, adv_lookback_days=20, borrow_cost_bps_yr=50.0,
    hard_to_borrow_bps_yr=200.0, hard_to_borrow_adv_threshold=20_000_000.0,
    financing_spread_bps_yr=100.0, initial_capital=1_000_000.0,
)

_ZERO_COSTS = dict(tx_cost_bps=0.0, impact_coef_sigma=0.0,
                   borrow_cost_bps_yr=0.0, hard_to_borrow_bps_yr=0.0,
                   financing_spread_bps_yr=0.0)


def _cfg(width: float, scheme: str, net: bool, only: Optional[dict] = None, base=BACKTEST):
    over = dict(long_pct=width, short_pct=width, weight_scheme=scheme, apply_tx_costs=False)
    if net:
        over.update(REALISTIC)
    if only is not None:
        over.update(apply_tx_costs=True, **_ZERO_COSTS)
        over.update(only)
    return replace(base, **over)


def _summarise(res: bt.BacktestResult, cfg) -> dict:
    """Raw and volatility-rescaled performance for one book."""
    raw = mt.perf_summary(res.pnl)
    scaled_res = copy.deepcopy(res)
    scaled_res.rescale(cfg.vol_target)
    scaled = mt.perf_summary(scaled_res.pnl)
    out = {f"raw_{k}": v for k, v in raw.items()}
    # Sharpe is scale invariant, so only the level statistics are re-reported.
    for k in ("E[Returns]", "Volatility", "MDD", "Sortino", "Calmar"):
        if k in scaled:
            out[f"scaled_{k}"] = scaled[k]
    out["turnover"] = float(res.turnover.mean()) if len(res.turnover) else np.nan
    out["n_long"] = float(res.n_long.mean()) if len(res.n_long) else np.nan
    out["n_short"] = float(res.n_short.mean()) if len(res.n_short) else np.nan
    out["avg_cost"] = float(res.costs.mean()) if len(res.costs) else 0.0
    return out


def evaluate_specification(
    panel: pd.DataFrame,
    scores: pd.Series,
    fwd_gross: pd.DataFrame,
    fwd_net: pd.DataFrame,
    risk_cache: bt.BacktestCache,
    labels: Optional[pd.Series] = None,
    widths: Iterable[float] = DEFAULT_WIDTHS,
    schemes: Iterable[str] = DEFAULT_SCHEMES,
    headline_width: float = 0.10,
    headline_scheme: str = "inverse_vol",
    k_tail: int = 100,
    grid: Optional[pd.DatetimeIndex] = None,
) -> dict:
    """Compute the complete reported surface for one frozen score vector.

    `grid` is the full rebalance calendar. It is forwarded to the factor
    regression so each bin closes at the true next rebalance rather than at
    the next date that survived into the PnL series.
    """
    widths = list(widths)
    schemes = list(schemes)
    out: dict = {"grid": {}, "series": {}, "ranking": {}, "legs": {}, "factor": {}}

    # ---- grid: width x scheme x regime ------------------------------------
    headline_res: dict[str, bt.BacktestResult] = {}
    for scheme in schemes:
        for w in widths:
            key = f"{scheme}|{w:.4f}"
            cell = {}
            # Three regimes, not two. "entry" is the intermediate book: the
            # executable next-open entry with every cost switched off. Without
            # it the distance from gross to net can only be split by
            # subtraction, and the entry-convention term is whatever fails to
            # reconcile rather than a measured quantity.
            for regime, net in (("gross", False), ("entry", None), ("net", True)):
                if regime == "entry":
                    cfg = _cfg(w, scheme, net=False, only={})
                    fwd = fwd_net
                    cache_r = replace(risk_cache, half_spread=None)
                else:
                    cfg = _cfg(w, scheme, bool(net))
                    fwd = fwd_net if net else fwd_gross
                    cache_r = risk_cache
                res = bt.run_portfolio(panel, scores, fwd, cfg=cfg, risk_cache=cache_r)
                cell[regime] = _summarise(res, cfg)
                # Per-date series for EVERY cell, not only the headline. Paired
                # inference on a width or weighting contrast needs the two
                # return series aligned on the same dates; storing point
                # estimates alone leaves those contrasts untestable. The
                # headline keys are retained unprefixed for backward
                # compatibility with existing readers.
                out["series"][f"{key}|{regime}"] = res.pnl.copy()
                if (scheme == headline_scheme and abs(w - headline_width) < 1e-12):
                    out["series"][regime] = res.pnl.copy()
                    headline_res[regime] = res
            # cost decomposition at every cell, not only the headline: the
            # components scale differently with width, which is the point.
            comps = {}
            for name, only in COST_COMPONENTS.items():
                # Isolation requires disarming the quoted-spread engine for the
                # non-spread components: it fires on apply_tx_costs plus a
                # half_spread snapshot in the cache, with tx_cost_bps acting
                # only as a commission floor -- so without this mask the
                # impact/borrow/financing components would each also pay the
                # full quoted spread and the decomposition would overcount it
                # three times over.
                cache_c = risk_cache if name == "spread" else replace(risk_cache, half_spread=None)
                r = bt.run_portfolio(panel, scores, fwd_net,
                                     cfg=_cfg(w, scheme, net=False, only=only),
                                     risk_cache=cache_c)
                comps[name] = float(r.costs.mean()) if len(r.costs) else 0.0
            cell["cost_components"] = comps
            out["grid"][key] = cell

    # ---- legs at the headline configuration -------------------------------
    # A standalone leg is a one-sided book, so unlike the dollar-neutral book it
    # has a capital outlay and its Sharpe ratio is only defined once the
    # risk-free term is taken out. `run_leg` renormalises the surviving side to
    # the full gross cap, so net investment is +G for the long leg and -G for
    # the short one. See eq:financing and mt.excess_return for the identity.
    rf_by_rebalance = fr.risk_free_by_rebalance(
        pd.DatetimeIndex(fwd_gross.index.get_level_values(0).unique()), grid=grid)
    if rf_by_rebalance is None:
        log.warning(
            "no Ken French cache: standalone leg diagnostics fall back to the "
            "uncorrected convention and will not match the reported figures")

    for regime, net in (("gross", False), ("net", True)):
        cfg = _cfg(headline_width, headline_scheme, net)
        fwd = fwd_net if net else fwd_gross
        # The headline book was already run in the grid loop above; reuse it
        # rather than paying for the same portfolio construction again.
        joint = headline_res.get(regime)
        if joint is None:
            joint = bt.run_portfolio(panel, scores, fwd, cfg=cfg, risk_cache=risk_cache)
        legs = {"combined": _summarise(joint, cfg)}
        leg_pnls: dict[str, pd.Series] = {}
        excess_basis = True
        # Read the cap off the config `run_leg` is actually given, so the net
        # investment cannot drift from the exposure the leg was built at.
        leg_gross = float(getattr(cfg, "gross_leverage_cap", 0.0) or 0.0)
        for side in ("long", "short"):
            # Standalone: each leg normalised on its own. Informative about
            # whether the leg is viable alone; NOT additive, and never used for
            # attribution. `run_leg` is a return-only diagnostic and charges no
            # costs, so these figures are gross in both regimes.
            leg_pnls[side] = bt.run_leg(panel, scores, fwd, side=side, cfg=cfg, risk_cache=risk_cache)
            # The stored series stays raw: it is what `_leg_correlation` and the
            # equity figures consume, and correlation is invariant to the shift
            # anyway. Only the reported standalone summary moves to the excess
            # basis, which is the basis the manuscript quotes it on.
            net_investment = leg_gross if side == "long" else -leg_gross
            rf_side = _rf_for(rf_by_rebalance, leg_pnls[side].index, f"{side} leg, {regime}")
            legs[f"{side}_standalone"] = mt.perf_summary(
                mt.excess_return(leg_pnls[side], rf_side, net_investment))
            excess_basis = excess_basis and (rf_side is not None)
            out["series"][f"leg_{side}|{regime}"] = leg_pnls[side].copy()
        # Additive: split the joint book by the sign of the weight, so the two
        # contributions sum back to the combined return exactly. `weights` is a
        # long frame on a (rebalance_date, permno) MultiIndex, so the forward
        # return is aligned on that same index rather than pivoted.
        legs["additive_annualised"] = _additive_legs(joint, fwd)
        legs["leg_correlation"] = _leg_correlation(leg_pnls["long"], leg_pnls["short"])
        # Recorded rather than assumed: a downstream check can assert that the
        # shipped figures really are on the basis the manuscript quotes them on,
        # instead of trusting that the rate happened to be available.
        legs["excess_basis"] = bool(excess_basis)
        out["legs"][regime] = legs

    # ---- ranking quality ---------------------------------------------------
    ic = mt.rank_ic_by_date(scores, fwd_gross)
    out["ranking"] = {
        "IC_mean": float(ic.mean()) if len(ic) else np.nan,
        "IC_std": float(ic.std(ddof=1)) if len(ic) > 1 else np.nan,
        "ICIR": float(ic.mean() / ic.std(ddof=1)) if len(ic) > 1 and ic.std(ddof=1) > 0 else np.nan,
        "IC_t_stat": float(ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))) if len(ic) > 1 else np.nan,
        **mt.ranking_summary(scores, fwd_gross, k=k_tail, labels=labels),
        **mt.tail_classification(scores, fwd_gross, k=k_tail),
    }
    out["series"]["rank_ic"] = ic

    # ---- factor spanning ---------------------------------------------------
    if "gross" in out["series"]:
        out["factor"]["gross"] = fr.factor_regression(out["series"]["gross"], grid=grid)
    if "net" in out["series"]:
        out["factor"]["net"] = fr.factor_regression(out["series"]["net"], grid=grid)

    return out


def _rf_for(rf: Optional[pd.Series], index: pd.Index, what: str) -> Optional[pd.Series]:
    """Risk-free series aligned to `index`, or None if it does not cover it.

    Partial coverage is the dangerous case. Correcting the periods that have a
    rate and leaving the rest raw would mix two conventions inside one Sharpe
    ratio; dropping the uncovered periods would quietly shorten the sample. So
    coverage is all-or-nothing, and the shortfall is named in the log rather
    than absorbed. The usual cause is a Ken French cache that ends before the
    last rebalance's forward window closes.
    """
    if rf is None:
        return None
    aligned = rf.reindex(index)
    missing = int(aligned.isna().sum())
    if missing:
        log.warning(
            "%s: risk-free rate covers %d of %d periods, so the standalone "
            "figures fall back to the uncorrected convention and will not match "
            "the reported ones; refresh the Ken French cache",
            what, len(aligned) - missing, len(aligned))
        return None
    return aligned


def _additive_legs(res: bt.BacktestResult, fwd: pd.DataFrame) -> dict:
    """Split the realized book return by the sign of the weight.

    The two contributions sum to the pre-cost portfolio return by construction,
    which is what makes this the correct decomposition for attribution. The
    standalone leg backtests do not have that property and must never be used
    for it.
    """
    if res.weights is None or len(res.weights) == 0:
        return {"long": float("nan"), "short": float("nan"), "check_max_abs_error": float("nan")}
    w = res.weights["weight"]
    f = fwd["fwd_ret"].reindex(w.index)
    contrib = {}
    for side, mask in (("long", w > 0), ("short", w < 0)):
        contrib[side] = (w.where(mask, 0.0) * f.fillna(0.0)).groupby(level="rebalance_date").sum()
    total = contrib["long"] + contrib["short"]
    # The identity is the point of the decomposition, so it is verified rather
    # than assumed: the two legs must reproduce the pre-cost book return.
    err = float((total - res.pnl.reindex(total.index) - res.costs.reindex(total.index).fillna(0.0)).abs().max())
    return {
        "long": float(contrib["long"].mean() * PERIODS_PER_YEAR),
        "short": float(contrib["short"].mean() * PERIODS_PER_YEAR),
        "check_max_abs_error": err,
    }


def _leg_correlation(long_pnl: pd.Series, short_pnl: pd.Series) -> float:
    joined = pd.concat([long_pnl.rename("l"), short_pnl.rename("s")], axis=1).dropna()
    if len(joined) < 3:
        return float("nan")
    return float(joined["l"].corr(joined["s"]))


# ---------------------------------------------------------------------------
# Paired inference between two specifications
# ---------------------------------------------------------------------------
def paired_contrast(a: pd.Series, b: pd.Series, n_boot: int = 20_000,
                    seed: int = 0, nw_lag: Optional[int] = None) -> dict:
    """Paired comparison of two return series that share their dates.

    Reports the Sharpe difference with a paired moving-block bootstrap interval
    and a HAC test on the mean difference. Pairing is essential: the two books
    share the universe, the dates and the environment, so an unpaired comparison
    would be badly calibrated.
    """
    from .config import STATS
    lag = STATS.newey_west_lag if nw_lag is None else nw_lag
    joined = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    n = len(joined)
    if n < 24:
        return {}
    A, B = joined["a"].to_numpy(), joined["b"].to_numpy()
    sr = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(PERIODS_PER_YEAR)
    d = B - A

    se = np.sqrt(mt._newey_west_var(d, lag=lag) / n)
    t = float(d.mean() / se) if se > 0 else np.nan
    # Student-t reference with n-1 degrees of freedom: at the guard's minimum
    # n=24 the normal reference is modestly anti-conservative.
    from scipy.stats import t as _t_dist
    p_hac = float(2.0 * _t_dist.sf(abs(t), df=n - 1)) if np.isfinite(t) else np.nan

    rng = np.random.default_rng(seed)
    block = max(1, int(round(n ** (1 / 3))))
    n_blocks = int(np.ceil(n / block))
    boot = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        boot[i] = sr(B[idx]) - sr(A[idx])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # Add-one correction: without it the bootstrap p can print exactly 0.0,
    # which is anti-conservative at the resolution floor of 1/n_boot and feeds
    # straight into the Holm family where the smallest p drives everything.
    p_boot = 2.0 * min((1 + (boot > 0).sum()) / (n_boot + 1),
                       (1 + (boot < 0).sum()) / (n_boot + 1))
    return {
        "n_obs": int(n),
        "sharpe_a": float(sr(A)), "sharpe_b": float(sr(B)),
        "delta_sharpe": float(sr(B) - sr(A)),
        "ci_low": float(lo), "ci_high": float(hi),
        "p_bootstrap": float(min(p_boot, 1.0)),
        "mean_diff": float(d.mean()), "t_hac": t, "p_hac": p_hac,
        "block_length": int(block), "return_correlation": float(np.corrcoef(A, B)[0, 1]),
    }

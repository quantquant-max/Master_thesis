"""Backtester: scores -> ranks -> long/short decile portfolio with vol targeting.

Forward returns are execution-lagged and use the active label return
convention so the PnL window lines up with the training labels.

Portfolio return is the NAV-weighted sum(w_i * r_i), never divided by the
number of holdings: an equal-weight average of constituent returns is a
diagnostic, not an executable strategy return. Sector neutralisation uses the
sector observed on the rebalance date rather than a last-observed full-sample
map.

Costs are charged on traded notional |delta_w|, so an unchanged holding pays
nothing: a per-name spread plus commission, a volatility-scaled impact charge,
borrow on the short notional and financing on the debit balance, each annualised
and taken pro-rata over the holding period. `rescale(target_vol, fit_mask=...)`
computes the normalisation factor on training-period volatility alone, so a
subperiod statistic carries no look-ahead.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .config import BACKTEST, FEATURES as FCFG, LABELS, effective_execution_lag_days, effective_return_convention
from .panel_ops import dense_pivot


def _periods_per_year(cfg=BACKTEST) -> int:
    if hasattr(cfg, "annualization_periods"):
        return int(cfg.annualization_periods())
    return int(getattr(cfg, "periods_per_year", getattr(cfg, "weeks_per_year", 52)))


def _execution_price_column(panel: pd.DataFrame, mode: str) -> str:
    if mode == "open_to_open":
        return "adj_open" if "adj_open" in panel.columns else "open"
    return "adj_price" if "adj_price" in panel.columns else "price"


# ---------------------------------------------------------------------------
# Helper panels
# ---------------------------------------------------------------------------
@dataclass
class BacktestCache:
    sigma_an: pd.Series                    # (rebalance_date, permno) -> annualized vol
    adv: pd.Series | None = None           # (rebalance_date, permno) -> trailing ADV
    sector: pd.Series | None = None        # (rebalance_date, permno) -> sector label
    half_spread: pd.Series | None = None   # (rebalance_date, permno) -> half quoted spread, fraction


def _per_asset_vol(panel: pd.DataFrame, span: int = FCFG.vol_span) -> pd.DataFrame:
    rets = dense_pivot(panel, "ret")
    sigma_d = rets.ewm(span=span, adjust=False, min_periods=span // 2).std()
    return sigma_d * np.sqrt(252.0)


def _adv_panel(panel: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Trailing average daily dollar volume per (date, permno)."""
    dv = dense_pivot(panel, "dollar_vol")
    return dv.rolling(lookback, min_periods=max(5, lookback // 4)).mean()


def _select_long_short(
    scores_tau: pd.Series,
    cfg=BACKTEST,
) -> pd.Series:
    """Return signed signal X_tau in {-1, 0, +1} -- equal-weight within each tail.

    Long and short tails are sized independently from `long_pct` / `short_pct`.

    Non-finite scores are dropped before ranking. `np.lexsort` sorts NaN keys
    LAST, so under an ascending sort of `-scores` every NaN-scored name landed
    among the largest ranks and was selected into the SHORT side at full
    weight -- a diverged seed or an all-NaN feature row would have been silently
    shorted rather than skipped. Dropping them is a no-op on a clean run;
    run_backtest counts and reports any occurrence.
    """
    finite = np.isfinite(scores_tau.to_numpy(dtype=np.float64, copy=False))
    if not finite.all():
        scores_tau = scores_tau[finite]

    n = len(scores_tau)
    if n < 2 * cfg.min_side_names:
        return pd.Series(0, index=scores_tau.index)
    n_long = max(cfg.min_side_names, int(round(cfg.long_pct * n)))
    n_short = max(cfg.min_side_names, int(round(cfg.short_pct * n)))
    # Deterministic tie-break on (score desc, permno asc): `method="first"`
    # alone breaks ties by ROW ORDER, so a re-sorted scores file could flip
    # which of two tied names crosses the cutoff.
    order = np.lexsort((scores_tau.index.to_numpy(), -scores_tau.to_numpy()))
    ranks = pd.Series(np.empty(n, dtype=np.int64), index=scores_tau.index)
    ranks.iloc[order] = np.arange(1, n + 1)

    sig = pd.Series(0, index=scores_tau.index)
    sig[ranks <= n_long] = 1
    sig[ranks > n - n_short] = -1
    return sig


def _equal_weights(signal: pd.Series, cfg=BACKTEST) -> pd.Series:
    """Equal magnitude on every selected name, at the common gross exposure.

    This is eq. (4.11) of the thesis: the book reflects the selected set and
    nothing else, so a comparison against inverse-volatility sizing separates a
    claim about which names the model picks from a claim about how they are
    sized. Both schemes are normalised to the same gross exposure
    `gross_leverage_cap`, which is what makes that comparison meaningful --
    otherwise a difference in performance would partly reflect how much capital
    was deployed rather than how it was distributed.

    Both schemes normalise exactly to the cap and are dollar-neutral by
    construction (the inverse-volatility path scales each side to half the
    gross cap), so the H4 comparison isolates sizing within a common exposure.
    """
    sig = signal.astype(float)
    held = sig != 0.0
    n_held = int(held.sum())
    if n_held == 0:
        return pd.Series(0.0, index=signal.index)
    w = pd.Series(0.0, index=signal.index)
    w.loc[held] = np.sign(sig.loc[held]) * (float(cfg.gross_leverage_cap) / n_held)
    return w


def _portfolio_weights(signal: pd.Series, sigma_an_tau: pd.Series, cfg=BACKTEST) -> pd.Series:
    """Dispatch on the configured weighting scheme."""
    scheme = str(getattr(cfg, "weight_scheme", "inverse_vol")).strip().lower()
    if scheme in {"equal", "ew", "equal_weight"}:
        return _equal_weights(signal, cfg)
    if scheme in {"inverse_vol", "inverse_volatility", "iv", "vol_target"}:
        return _vol_scaled_weights(signal, sigma_an_tau, cfg)
    raise ValueError(f"unknown weight_scheme: {scheme!r}")


def _vol_scaled_weights(signal: pd.Series, sigma_an_tau: pd.Series, cfg=BACKTEST) -> pd.Series:
    """Inverse-volatility sizing, normalised to an exactly dollar-neutral book.

    Raw sizes are `vol_target / sigma`, clipped at `per_asset_lev_cap` so a
    tiny-vol name cannot dominate. Each side is then scaled to deploy exactly
    half of `gross_leverage_cap` (a one-sided book, e.g. a leg diagnostic,
    receives the full cap). Normalising each side separately is what makes the
    book exactly dollar-neutral: a single one-sided gross renormalisation would
    preserve whatever net exposure the two tails' vol profiles imply, and since
    momentum books short high-vol losers, the "L/S" book would carry a
    systematic net-long tilt showing up as market beta -- confounding the
    comparison against equal weighting, which IS exactly neutral.

    A name with missing volatility is filled with the cross-section's 95th
    percentile, so absent risk data yields a conservatively SMALL position
    rather than a near-maximum one. Measured sigmas keep the 5th-percentile
    floor as a lower clip.
    """
    sig_an = sigma_an_tau.reindex(signal.index)
    if sig_an.notna().any():
        floor = np.nanpercentile(sig_an.values, 5)
        missing_fill = np.nanpercentile(sig_an.values, 95)
    else:
        floor = missing_fill = np.nan
    sig_an = sig_an.fillna(missing_fill).clip(lower=floor)
    raw = (cfg.vol_target / sig_an).clip(upper=cfg.per_asset_lev_cap)
    w = signal.astype(float) * raw
    long_gross = float(w[w > 0].sum())
    short_gross = float(-w[w < 0].sum())
    two_sided = long_gross > 0 and short_gross > 0
    side_budget = float(cfg.gross_leverage_cap) / (2.0 if two_sided else 1.0)
    out = pd.Series(0.0, index=signal.index)
    if long_gross > 0:
        out[w > 0] = w[w > 0] * (side_budget / long_gross)
    if short_gross > 0:
        out[w < 0] = w[w < 0] * (side_budget / short_gross)
    return out


def _round_to_integer_shares(w: pd.Series, exec_px: pd.Series, aum: float) -> pd.Series:
    """Round NAV-fraction weights to whole-share positions at `exec_px`.

    shares_i = sign(w_i) * floor(|w_i| * AUM / price_i); the realised weight is
    shares_i * price_i / AUM. Names whose target dollar position is smaller than
    one share collapse to 0 (you cannot buy a fraction of a share). Names with a
    missing/non-positive execution price keep their fractional weight so the
    rounding never silently drops a holding for a data gap.
    """
    if aum <= 0 or w.empty:
        return w
    px = pd.to_numeric(exec_px.reindex(w.index), errors="coerce")
    valid = px.notna() & (px > 0.0)
    if not valid.any():
        return w
    target_usd = w.abs() * float(aum)
    shares = np.sign(w) * np.floor((target_usd / px).where(valid, 0.0))
    w_round = (shares * px) / float(aum)
    return w_round.where(valid, w).fillna(0.0)


@dataclass
class BacktestResult:
    weights: pd.DataFrame                # (rebalance_date, permno) -> weight
    pnl: pd.Series                       # weekly portfolio return, indexed by tau
    turnover: pd.Series                  # one-side NET turnover per tau
    n_long: pd.Series
    n_short: pd.Series
    costs: pd.Series                     # per-tau total cost (tx + adv + borrow)
    pnl_scale: float = 1.0               # diagnostic risk-normalization scale

    def rescale(
        self,
        target_vol: float = BACKTEST.vol_target,
        fit_mask: Optional[pd.Series] = None,
    ) -> "BacktestResult":
        """Risk-normalize PnL by target_vol / realized_vol.

        If `fit_mask` is provided (boolean, indexed by self.pnl.index), the
        realized vol is computed only on rows where fit_mask is True. This
        supports explicitly defined estimation windows when needed.

        We intentionally leave `weights` unchanged. The stored weights are the
        executable book after per-asset and gross leverage caps. Scaling them
        after the fact would create diagnostics that violate the actual caps.

        Caveat for NET books: this is a LINEAR scaling of a PnL
        whose cost components are not all linear in book size -- impact scales
        roughly as size^1.5 and financing is kinked at gross = 1 -- so rescaled
        net figures are exact for Sharpe (scale-invariant) and a small-error
        approximation for return/drawdown levels at moderate scale factors.
        Do not use it to extrapolate capacity; re-run with the target AUM.
        """
        src = self.pnl if fit_mask is None else self.pnl[fit_mask.reindex(self.pnl.index, fill_value=False)]
        rv = src.std() * np.sqrt(_periods_per_year(BACKTEST))
        if rv == 0 or not np.isfinite(rv):
            return self
        scale = target_vol / rv
        self.pnl = self.pnl * scale
        self.pnl_scale *= float(scale)
        return self


def _drifted_weights(w_prev: pd.Series, ret_prev: Optional[pd.Series]) -> pd.Series:
    """The previous book as it actually stands when the next rebalance arrives.

    Nothing is traded during a holding period, so name i's position grows by
    (1 + r_i) while the book's NAV grows by (1 + R_p), R_p = sum_j w_j r_j.
    Its weight at the end of the window is therefore

        w_i (1 + r_i) / (1 + R_p),

    and it is THIS book, not the book as it was set, that the next rebalance
    has to trade away from. Measuring turnover against the as-set weights
    charges nothing for a name whose target is unchanged, when in reality the
    drifted position must be traded back to target, and it sizes an exit at
    the old weight rather than the realised one. Both errors understate
    turnover, and therefore understate spread and impact.

    Applies to every weighting scheme: drift is a property of holding the
    book, not of how the targets were computed.

    One deliberate conservatism: a name that left the panel mid-window (an
    acquisition settling in cash, say) is carried here at its drifted weight
    and charged a full exit, though in practice it converted to cash without a
    trade. The population is small and the direction is toward higher cost.
    """
    if ret_prev is None or w_prev.empty:
        return w_prev
    r = pd.to_numeric(ret_prev, errors="coerce").reindex(w_prev.index).fillna(0.0)
    nav = 1.0 + float((w_prev * r).sum())
    if not np.isfinite(nav) or abs(nav) < 1e-12:
        return w_prev
    return w_prev * (1.0 + r) / nav


def _sector_snapshot(panel: pd.DataFrame, rebalance_dates: pd.Index) -> pd.Series:
    """Point-in-time sector map indexed by (rebalance_date, permno).

    Scores are built for names present on each rebalance date, so the sector
    value on that date is the correct as-of value. Missing sectors are handled
    later as "Other"; we never use future sector observations.
    """
    if "sector" not in panel.columns:
        return pd.Series(dtype=object)
    rb = pd.DatetimeIndex(rebalance_dates).unique()
    snap = panel.loc[panel["date"].isin(rb), ["date", "permno", "sector"]].dropna(subset=["sector"])
    if snap.empty:
        return pd.Series(dtype=object)
    snap = snap.drop_duplicates(["date", "permno"], keep="last")
    snap = snap.rename(columns={"date": "rebalance_date"})
    out = snap.set_index(["rebalance_date", "permno"])["sector"].sort_index()
    out.index.names = ["rebalance_date", "permno"]
    return out


def build_backtest_cache(
    panel: pd.DataFrame,
    rebalance_dates: pd.Index,
    cfg=BACKTEST,
    permnos: pd.Index | np.ndarray | None = None,
    vol_span: int = FCFG.vol_span,
) -> BacktestCache:
    """Precompute only the risk inputs needed on rebalance dates.

    We compute annualized vol / ADV snapshots directly on
    the long panel and keep only rows for the requested rebalance dates.
    """
    rb = pd.DatetimeIndex(sorted(pd.Index(rebalance_dates).unique()))
    if len(rb) == 0:
        empty_idx = pd.MultiIndex.from_arrays([[], []], names=["rebalance_date", "permno"])
        return BacktestCache(
            sigma_an=pd.Series(dtype=np.float32, index=empty_idx),
            adv=None,
            sector=None,
            half_spread=None,
        )

    _sigma_impact_on = float(getattr(cfg, "impact_coef_sigma", 0.0) or 0.0) > 0
    need_adv = bool(cfg.apply_tx_costs and (
        cfg.hard_to_borrow_bps_yr > 0 or _sigma_impact_on
    ))
    need_spread = bool(cfg.apply_tx_costs)
    need_sector = bool("sector" in panel.columns and cfg.sector_neutralize != "off")

    cols = ["date", "permno", "ret"]
    if need_adv:
        cols.append("dollar_vol")
    if need_sector:
        cols.append("sector")
    if need_spread:
        cols.extend(c for c in ("bid", "ask") if c in panel.columns)

    work = panel.loc[panel["date"] <= rb.max(), cols]
    if permnos is not None:
        ids = pd.Index(permnos).unique()
        work = work.loc[work["permno"].isin(ids)]
    if work.empty:
        empty_idx = pd.MultiIndex.from_arrays([[], []], names=["rebalance_date", "permno"])
        return BacktestCache(
            sigma_an=pd.Series(dtype=np.float32, index=empty_idx),
            adv=None,
            sector=None,
            half_spread=None,
        )

    work = work.sort_values(["permno", "date"]).reset_index(drop=True)
    rb_mask = work["date"].isin(rb)

    sigma_all = (
        work.groupby("permno", sort=False)["ret"]
            .ewm(span=vol_span, adjust=False, min_periods=vol_span // 2)
            .std()
            .reset_index(level=0, drop=True)
            .astype(np.float32)
    ) * np.float32(np.sqrt(252.0))
    sigma_snap = (work.loc[rb_mask, ["date", "permno"]]
                    .rename(columns={"date": "rebalance_date"})
                    .copy())
    sigma_snap["sigma_an"] = sigma_all.to_numpy(copy=False)[rb_mask.to_numpy(copy=False)]
    sigma_series = (sigma_snap
                    .drop_duplicates(["rebalance_date", "permno"], keep="last")
                    .set_index(["rebalance_date", "permno"])["sigma_an"]
                    .sort_index())
    sigma_series.index.names = ["rebalance_date", "permno"]

    adv_series = None
    if need_adv:
        adv_all = (
            work.groupby("permno", sort=False)["dollar_vol"]
                .rolling(cfg.adv_lookback_days, min_periods=max(5, cfg.adv_lookback_days // 4))
                .mean()
                .reset_index(level=0, drop=True)
                .astype(np.float32)
        )
        adv_snap = (work.loc[rb_mask, ["date", "permno"]]
                      .rename(columns={"date": "rebalance_date"})
                      .copy())
        adv_snap["adv"] = adv_all.to_numpy(copy=False)[rb_mask.to_numpy(copy=False)]
        adv_series = (adv_snap
                      .drop_duplicates(["rebalance_date", "permno"], keep="last")
                      .set_index(["rebalance_date", "permno"])["adv"]
                      .sort_index())
        adv_series.index.names = ["rebalance_date", "permno"]

    sector_series = None
    if need_sector:
        sec_snap = (work.loc[rb_mask, ["date", "permno", "sector"]]
                      .dropna(subset=["sector"])
                      .rename(columns={"date": "rebalance_date"})
                      .drop_duplicates(["rebalance_date", "permno"], keep="last"))
        sector_series = (sec_snap
                         .set_index(["rebalance_date", "permno"])["sector"]
                         .sort_index())
        sector_series.index.names = ["rebalance_date", "permno"]

    # Quoted half-spread per name on the rebalance date. CRSP publishes a closing
    # bid and ask; the relative quoted spread is (ask - bid) / midpoint and a
    # marketable order crosses half of it per side. Names without a usable quote
    # keep NaN here and fall back to the flat charge, so the cost model degrades
    # to the previous behaviour rather than to zero.
    half_spread_series = None
    if {"bid", "ask"}.issubset(work.columns):
        bid = pd.to_numeric(work["bid"], errors="coerce")
        ask = pd.to_numeric(work["ask"], errors="coerce")
        mid = 0.5 * (bid + ask)
        rel = ((ask - bid) / mid).where((bid > 0) & (ask > bid) & (mid > 0))
        hs_snap = (work.loc[rb_mask, ["date", "permno"]]
                     .rename(columns={"date": "rebalance_date"})
                     .copy())
        hs_snap["half_spread"] = (0.5 * rel).to_numpy(copy=False)[rb_mask.to_numpy(copy=False)]
        half_spread_series = (hs_snap
                              .drop_duplicates(["rebalance_date", "permno"], keep="last")
                              .set_index(["rebalance_date", "permno"])["half_spread"]
                              .sort_index()
                              .astype(np.float32))
        half_spread_series.index.names = ["rebalance_date", "permno"]

    return BacktestCache(
        sigma_an=sigma_series,
        adv=adv_series,
        sector=sector_series,
        half_spread=half_spread_series,
    )


def _execution_costs(
    delta_w: pd.Series,
    hs_tau: pd.Series | None,
    hs_carry: pd.Series | None,
    adv_tau: pd.Series | None,
    cfg,
    *,
    aum: float,
    sigma_tau: pd.Series | None = None,
) -> float:
    """Spread + commission + market impact on traded notional |delta_w|.

    Spread: the name's own half quoted spread (clipped to [0, 5%]) plus the
    commission floor; a name missing a quote at this date falls back to its
    last known half-spread (`hs_carry`), then to the flat floor alone.
    Impact: the volatility-scaled square-root law -- cost per traded dollar =
    impact_coef_sigma * sigma_daily * sqrt($traded / ADV) -- which is the
    empirically supported form, since impact scales with the name's own
    volatility rather than with a common dollar coefficient. A name with missing
    ADV is charged at the cross-section median ADV rather than zero, and missing
    sigma fills with the cross-section median sigma, so a data gap never zeroes
    the charge and is never rewarded.
    """
    cost = 0.0
    floor = max(float(cfg.tx_cost_bps), 0.0) / 1e4
    traded = delta_w.abs()
    if hs_tau is not None:
        per_name = hs_tau.reindex(delta_w.index).clip(lower=0.0, upper=0.05)
        if hs_carry is not None:
            per_name = per_name.fillna(hs_carry.reindex(delta_w.index).clip(lower=0.0, upper=0.05))
        per_name = per_name.fillna(0.0) + floor
        cost += float((traded * per_name).sum())
    elif floor > 0:
        cost += floor * float(traded.sum())

    impact_y = float(getattr(cfg, "impact_coef_sigma", 0.0) or 0.0)
    if impact_y > 0 and adv_tau is not None and aum > 0:
        adv_al = adv_tau.reindex(delta_w.index)
        valid = np.isfinite(adv_al) & (adv_al > 0)
        med = adv_al[valid].median()
        adv_filled = adv_al.where(valid, med) if (np.isfinite(med) and med > 0) else adv_al
        participation = ((traded * aum) / adv_filled).where(
            np.isfinite(adv_filled) & (adv_filled > 0), 0.0
        ).fillna(0.0).clip(lower=0.0)
        if sigma_tau is not None:
            sig_d = sigma_tau.reindex(delta_w.index).astype(float) / np.sqrt(252.0)
        else:
            sig_d = pd.Series(np.nan, index=delta_w.index)
        sig_med = sig_d[np.isfinite(sig_d)].median()
        sig_d = sig_d.where(np.isfinite(sig_d), sig_med if np.isfinite(sig_med) else 0.0)
        cost += float((traded * impact_y * sig_d * np.sqrt(participation)).sum())
    return cost


def run_portfolio(
    panel: pd.DataFrame,
    scores: pd.Series,                   # (rebalance_date, permno) -> score
    fwd: pd.DataFrame,                   # (rebalance_date, permno) -> fwd_ret
    cfg=BACKTEST,
    risk_cache: BacktestCache | None = None,
    side: Optional[str] = None,          # None = both tails; "long" / "short" = one-sided
) -> BacktestResult:
    if side not in (None, "long", "short"):
        raise ValueError("side must be None, 'long' or 'short'")
    if cfg.pnl_aggregation not in ("sum", "nav"):
        raise ValueError(
            "backtest.pnl_aggregation must be 'sum' for NAV-consistent accounting; "
            "the old 'mean' mode divided weighted PnL by holdings and is disabled."
        )
    if risk_cache is None:
        risk_cache = build_backtest_cache(
            panel,
            scores.index.get_level_values("rebalance_date"),
            cfg=cfg,
            permnos=scores.index.get_level_values("permno"),
        )
    sigma_an = risk_cache.sigma_an
    execution_lag_days = effective_execution_lag_days(cfg)
    adv = risk_cache.adv
    periods_per_year = float(_periods_per_year(cfg))
    aum = float(getattr(cfg, "initial_capital", 1_000_000.0) or 0.0)
    htb_bps = float(getattr(cfg, "hard_to_borrow_bps_yr", 0.0) or 0.0)
    htb_adv_threshold = float(getattr(cfg, "hard_to_borrow_adv_threshold", 0.0) or 0.0)
    financing_spread_bps = float(getattr(cfg, "financing_spread_bps_yr", 0.0) or 0.0)

    # Optional whole-share rounding needs the per-name execution price at entry
    # (open for open-entry conventions, close otherwise). Built once, only when enabled.
    entry_px_panel: pd.DataFrame | None = None
    entry_trading_days: pd.DatetimeIndex | None = None
    if bool(getattr(cfg, "enforce_integer_shares", False)) and aum > 0:
        convention = effective_return_convention(cfg, LABELS.return_convention)
        exec_col = "adj_open" if convention in {"open_to_open", "open_to_close"} else "adj_price"
        if exec_col not in panel.columns:
            exec_col = "open" if exec_col == "adj_open" else "price"
        if exec_col in panel.columns:
            entry_px_panel = dense_pivot(panel, exec_col)
            entry_trading_days = entry_px_panel.index

    sector_map = risk_cache.sector

    weights_rows = []
    pnls = {}
    turnover = {}
    costs = {}
    n_long, n_short = {}, {}
    prev_w: Optional[pd.Series] = None
    # Returns the previous book earned over its own holding window; drives the
    # drift from the weights as set to the weights as carried into this date.
    prev_ret: Optional[pd.Series] = None
    hs_carry: Optional[pd.Series] = None
    prev_sig: Optional[pd.Series] = None
    # Snapshots persisted across iterations so the terminal liquidation can
    # price the unwind with the last rebalance's quotes/ADV/vol. Initialised
    # explicitly, so the terminal block never depends on loop-variable leakage.
    hs_tau: Optional[pd.Series] = None
    adv_tau: Optional[pd.Series] = None
    sig_cost_tau: Optional[pd.Series] = None

    for tau, scores_tau in scores.groupby(level="rebalance_date"):
        scores_tau = scores_tau.droplevel(0)
        fwd_tau = fwd.loc[tau]["fwd_ret"] if tau in fwd.index.get_level_values(0) else pd.Series(dtype=float)
        common = scores_tau.index.intersection(fwd_tau.index)
        if len(common) < 2 * cfg.min_side_names:
            continue
        scores_tau = scores_tau.loc[common]
        fwd_tau = fwd_tau.loc[common]

        # Sector neutralization: demean within sector before
        # ranking. Removes the large-cap-tech-momentum tilt that dominates the
        # raw L/S book post-2017. `observed=True` is explicit because the
        # sector series is categorical: for a transform the result is
        # identical under either setting, and pandas >= 2.3 warns on every
        # call when the default is left implicit.
        if sector_map is not None:
            try:
                sec_tau = sector_map.loc[tau].reindex(scores_tau.index).fillna("Other")
            except KeyError:
                sec_tau = pd.Series("Other", index=scores_tau.index)
            scores_tau = scores_tau - scores_tau.groupby(sec_tau, observed=True).transform("mean")

        try:
            sigma_an_tau = sigma_an.loc[tau].reindex(common)
        except KeyError:
            sigma_an_tau = pd.Series(np.nan, index=common)

        sig = _select_long_short(scores_tau, cfg)
        # A one-sided book is masked here rather than assembled separately, so
        # weighting, spread, impact, borrow, financing and the terminal unwind
        # all stay on the engine the two-sided book uses. `_vol_scaled_weights`
        # gives a one-sided book the FULL gross cap, so it draws a debit balance
        # and pays the financing spread a dollar-neutral book at the same cap
        # does not; `run_leg` is the costless return-only counterpart.
        if side is not None:
            sig = sig.where(sig == (1 if side == "long" else -1), 0)
        w = _portfolio_weights(sig, sigma_an_tau, cfg)

        # Optional: round to whole-share positions at the entry execution price.
        if entry_px_panel is not None and entry_trading_days is not None:
            try:
                loc = entry_trading_days.get_loc(tau)
                entry_date = entry_trading_days[loc + execution_lag_days]
                exec_px_tau = entry_px_panel.loc[entry_date]
            except (KeyError, IndexError):
                exec_px_tau = None
            if exec_px_tau is not None:
                w = _round_to_integer_shares(w, exec_px_tau, aum)

        held = w[w != 0]
        if held.empty:
            continue

        realized_tau = fwd_tau.reindex(held.index)
        gross_pnl = (held * realized_tau.reindex(held.index)).sum()
        n_long[tau] = int((w > 0).sum())
        n_short[tau] = int((w < 0).sum())

        # ---- Net turnover (|delta_w| / 2), measured against the book as it
        # has DRIFTED to this date, not as it was set at the last one. A name
        # carried at an unchanged target still has to be traded back.
        if prev_w is None:
            delta_w = w.copy()
        else:
            carried = _drifted_weights(prev_w, prev_ret)
            joined = w.reindex(carried.index.union(w.index)).fillna(0.0)
            prev_full = carried.reindex(joined.index).fillna(0.0)
            delta_w = joined - prev_full
        tov_one_side = delta_w.abs().sum() / 2.0
        turnover[tau] = tov_one_side

        # ---- Costs (all in NAV-return units; AUM only enters $-participation) -
        # Spread and impact are charged on traded notional |delta_w| by
        # `_execution_costs`, both here and for the terminal liquidation of the
        # final book after the loop -- one implementation, so the unwind is
        # priced exactly like every other trade.
        cost = 0.0
        if cfg.apply_tx_costs:
            hs = getattr(risk_cache, "half_spread", None)
            hs_tau = None
            if hs is not None:
                try:
                    hs_tau = hs.loc[tau]
                except KeyError:
                    hs_tau = pd.Series(dtype=np.float32)
                # Last-known quote per name: a delisted or migrated name whose
                # quote is missing at this rebalance exits at its own most
                # recent half-spread rather than the generic flat charge:
                # performance-delisted names trade at multi-percent spreads,
                # not 10 bp.
                hs_carry = hs_tau.combine_first(hs_carry) if hs_carry is not None else hs_tau
            adv_tau = None
            if adv is not None:
                try:
                    adv_tau = adv.loc[tau]
                except KeyError:
                    adv_tau = None
            # Per-name annualized vol at this rebalance, for the sigma-scaled
            # impact law. Unlike `sigma_an_tau` above it is NOT reindexed to
            # `common`: delta_w also covers names being exited.
            try:
                sig_cost_tau = sigma_an.loc[tau]
            except KeyError:
                sig_cost_tau = None
            cost += _execution_costs(delta_w, hs_tau, hs_carry, adv_tau, cfg,
                                     aum=aum, sigma_tau=sig_cost_tau)

            # (c) Stock-loan (borrow) fee on the short book, per-name and
            #     per-period pro-rata. A general-collateral base rate plus a
            #     hard-to-borrow premium for names whose ADV sits below the
            #     configured threshold (small/illiquid names are expensive or
            #     impossible to locate).
            short_w = w[w < 0]
            if not short_w.empty and (cfg.borrow_cost_bps_yr > 0 or htb_bps > 0):
                rate = pd.Series(float(cfg.borrow_cost_bps_yr), index=short_w.index)
                if htb_bps > 0 and adv is not None and htb_adv_threshold > 0:
                    try:
                        adv_short = adv.loc[tau].reindex(short_w.index)
                    except KeyError:
                        adv_short = pd.Series(np.nan, index=short_w.index)
                    # Missing ADV -> treat as hard-to-borrow (conservative).
                    htb_mask = ~(adv_short >= htb_adv_threshold)
                    rate = rate + htb_mask.astype(float) * htb_bps
                borrow_period = (rate / 1e4) / periods_per_year
                cost += float((short_w.abs() * borrow_period).sum())

            # (d) Financing spread on the margin loan the book actually draws.
            #     The base is the DEBIT BALANCE -- long market value less the one
            #     unit of equity -- and not gross notional. A short sale is not
            #     funded by a margin loan: it releases cash, and the proceeds are
            #     pledged to the stock lender and earn a rebate. What the short
            #     book costs is the lender's fee, which block (c) above has
            #     already charged on exactly that notional, so levying the
            #     funding spread on it as well would price the same notional
            #     twice. The risk-free component is interest on the one unit of
            #     equity, which the excess-return convention removes, so only the
            #     spread is charged here and no risk-free term enters.
            #     This is eq:financing in the manuscript.
            if financing_spread_bps > 0:
                long_market_value = float(w[w > 0].sum())
                debit_balance = max(0.0, long_market_value - 1.0)
                cost += (financing_spread_bps / 1e4) / periods_per_year * debit_balance

        pnls[tau] = gross_pnl - cost
        costs[tau] = cost
        prev_w = w
        prev_ret = fwd_tau
        prev_sig = w[w != 0].pipe(lambda s: pd.Series(np.sign(s.values), index=s.index, dtype=float))

        weights_rows.append(
            pd.DataFrame({"weight": w.values}, index=pd.MultiIndex.from_product([[tau], w.index],
                                                                                names=["rebalance_date", "permno"]))
        )

    # Terminal liquidation: the final book does not unwind for
    # free. The unwind trade is priced by the same `_execution_costs` engine
    # as every other trade -- last rebalance's quotes/ADV/vol, with the
    # last-known-spread fallback -- and is charged into the final rebalance.
    # Borrow and financing are NOT charged again: the holding period ends here.
    # The book sold is the DRIFTED one, since that is what is actually held
    # when the window closes, and its notional is added to the turnover series
    # so `costs` and `turnover` describe the same set of trades.
    if cfg.apply_tx_costs and prev_w is not None and len(pnls):
        unwind = _drifted_weights(prev_w, prev_ret)
        unwind = unwind[unwind != 0]
        if not unwind.empty:
            last_tau = max(pnls)
            liq = _execution_costs(-unwind, hs_tau, hs_carry, adv_tau,
                                   cfg, aum=aum, sigma_tau=sig_cost_tau)
            pnls[last_tau] -= liq
            costs[last_tau] = costs.get(last_tau, 0.0) + liq
            turnover[last_tau] = turnover.get(last_tau, 0.0) + unwind.abs().sum() / 2.0

    weights = pd.concat(weights_rows) if weights_rows else pd.DataFrame()
    pnl = pd.Series(pnls).sort_index()
    pnl.index.name = "rebalance_date"
    return BacktestResult(
        weights=weights,
        pnl=pnl,
        turnover=pd.Series(turnover).sort_index(),
        n_long=pd.Series(n_long).sort_index(),
        n_short=pd.Series(n_short).sort_index(),
        costs=pd.Series(costs).sort_index(),
        pnl_scale=1.0,
    )


# ---------------------------------------------------------------------------
# Long-only / short-only legs -- diagnostic
# ---------------------------------------------------------------------------
def run_leg(
    panel: pd.DataFrame,
    scores: pd.Series,
    fwd: pd.DataFrame,
    side: str,                         # "long" or "short"
    cfg=BACKTEST,
    risk_cache: BacktestCache | None = None,
) -> pd.Series:
    """Return-only leg backtest (no costs) for diagnostics."""
    if risk_cache is None:
        risk_cache = build_backtest_cache(
            panel,
            scores.index.get_level_values("rebalance_date"),
            cfg=cfg,
            permnos=scores.index.get_level_values("permno"),
        )
    sigma_an = risk_cache.sigma_an
    sector_map = risk_cache.sector
    pnls = {}
    for tau, scores_tau in scores.groupby(level="rebalance_date"):
        scores_tau = scores_tau.droplevel(0)
        if tau not in fwd.index.get_level_values(0):
            continue
        f = fwd.loc[tau]["fwd_ret"]
        common = scores_tau.index.intersection(f.index)
        if len(common) < 2 * cfg.min_side_names:
            continue
        s = scores_tau.loc[common]
        f = f.loc[common]
        if sector_map is not None:
            try:
                sec_tau = sector_map.loc[tau].reindex(s.index).fillna("Other")
            except KeyError:
                sec_tau = pd.Series("Other", index=s.index)
            # observed=True: identical result for a transform; silences the
            # pandas >= 2.3 categorical-groupby FutureWarning (see run_portfolio).
            s = s - s.groupby(sec_tau, observed=True).transform("mean")
        sig = _select_long_short(s, cfg)
        if side == "long":
            sig = sig.where(sig == 1, 0)
        else:
            sig = sig.where(sig == -1, 0)
        try:
            sigma_an_tau = sigma_an.loc[tau].reindex(common)
        except KeyError:
            sigma_an_tau = pd.Series(np.nan, index=common)
        w = _portfolio_weights(sig, sigma_an_tau, cfg)
        held = w[w != 0]
        if held.empty:
            continue
        realized_tau = f.reindex(held.index)
        pnls[tau] = (held * realized_tau.reindex(held.index)).sum()
    return pd.Series(pnls).sort_index()



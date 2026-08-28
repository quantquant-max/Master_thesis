"""Forward returns + decile relevance grades.

The label runs from each rebalance to the NEXT rebalance in the grid, so the
label horizon and the holding period are the same window by construction: 19 to
23 trading days on the month-end calendar, and 15 in September 2001 when the
exchanges closed for four days. The measured maximum of 23 is what sizes the
purge. The final rebalance in the grid has no successor and carries no label.

Strict open-to-open mode does not substitute close-to-close compounded returns
for ordinary missing opens. The compounded path serves only to capture flagged
delisting windows; otherwise the observation stays NaN. Where no return is
available at all but the panel flags a delisting inside the holding window
(DlyDelFlg), `delisting_fallback_ret` applies, so an involuntary delist does not
disappear.

Termination is detected from the security's own last observed date, because the
vendor deletion-date field is populated on only a handful of daily records while
deletion *reasons* are populated for the large majority of securities. Names are
priced by reason: acquisition-type deletions settle at the last observed price,
while failure-type and unknown deletions are charged an explicit
performance-delisting return. On the CRSP path a delisting EVENT whose measured
DelRet is missing (~5% of events) would otherwise settle at the last traded
close, which is optimistic for failure-type or unrecorded reasons
(Shumway 1997); for those the configured performance-delisting return is
compounded onto the name's partial path. A measured DelRet is never overwritten,
and no selectable name is dropped silently.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    LABELS,
    BACKTEST,
    DATA_SOURCE,
    effective_execution_lag_days,
    effective_return_convention,
)
from .panel_ops import dense_pivot, panel_axes

# On the CRSP path the panel's `ret` incorporates the delisting payment on the
# delisting date: CRSP supplies it as a separate `DelRet` field, and
# `data_loader._read_clean_crsp` compounds it into `ret` on the row flagged by
# `del_flg` before the total-return index is built. A realized return compounded
# from `ret` -- or read off `adj_price` -- is therefore complete as it stands, and
# applying a reason-conditional terminal return on top would multiply the
# delisting move in twice. The Compustat path has no such field and must still
# impute one.
SOURCE_EMBEDS_DELISTING_RETURN = DATA_SOURCE == "crsp_parquet"


def _execution_price_columns(panel: pd.DataFrame, mode: str) -> tuple[str, str]:
    open_col = "adj_open" if "adj_open" in panel.columns else "open"
    close_col = "adj_price" if "adj_price" in panel.columns else "price"
    if mode == "open_to_open":
        return open_col, open_col
    if mode == "open_to_close":
        return open_col, close_col
    return close_col, close_col


def _security_delisting_action(panel: pd.DataFrame, index: pd.Index) -> pd.Series:
    """One CIZ delisting action per security, upper-cased, "" when absent.

    The vendor joins the delisting block onto every row of a delisted security,
    so any row carries it; `max` picks the single populated value and tolerates
    the empty string non-delisted securities carry.
    """
    if "del_action" not in panel.columns:
        return pd.Series("", index=index, dtype="string")
    action = (
        panel.loc[:, ["permno", "del_action"]]
        .astype({"del_action": "string"})
        .dropna(subset=["del_action"])
        .groupby("permno", sort=False)["del_action"]
        .max()
        .str.strip()
        .str.upper()
    )
    return action.reindex(index).fillna("")


def delisting_policy(
    panel: pd.DataFrame,
    grace_days: int = LABELS.delisting_termination_grace_days,
    acquisition_actions: tuple = LABELS.delisting_acquisition_actions,
    acquisition_ret: float = LABELS.delisting_acquisition_ret,
    performance_ret: float = LABELS.delisting_performance_ret,
) -> pd.DataFrame:
    """Terminal date and terminal return for every security in the panel.

    A security is treated as terminated when its last observed price precedes the
    end of the panel by more than ``grace_days`` calendar days; otherwise it is
    merely right-censored by the sample end and carries no terminal return. The
    terminal return is ``acquisition_ret`` when the CIZ delisting ACTION is a
    merger or an exchange (``MER``/``GEX``: the consideration is already in the
    last observed price), and ``performance_ret`` for dropped, liquidated or
    unrecorded deletions.

    Keyed on ``del_action`` rather than ``del_reason``: the reason field reports
    ``UNAV`` for 65% of events and carries no acquisition/failure split, while
    the action field separates them cleanly (mean measured DelRet +0.9% for MER
    against -13.7% for GDR).
    """
    if "permno" not in panel.columns or "date" not in panel.columns:
        raise KeyError("panel must carry 'permno' and 'date' columns")

    last_date = panel.groupby("permno", sort=False)["date"].max()
    panel_end = pd.Timestamp(panel["date"].max())
    terminated = last_date < (panel_end - pd.Timedelta(days=int(grace_days)))

    action = _security_delisting_action(panel, last_date.index)
    codes = tuple(str(code).strip().upper() for code in acquisition_actions)
    is_acquisition = action.isin(codes)

    terminal_ret = pd.Series(
        np.where(is_acquisition.to_numpy(), float(acquisition_ret), float(performance_ret)),
        index=last_date.index,
        dtype="float64",
    )
    terminal_ret[~terminated] = np.nan

    return pd.DataFrame(
        {
            "last_date": last_date,
            "terminated": terminated,
            "del_action": action,
            "terminal_ret": terminal_ret,
        }
    )


def forward_returns(
    panel: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    execution_lag_days: int | None = None,
    return_convention: str | None = None,
    strict_open_to_open: bool = LABELS.strict_open_to_open,
    delisting_fallback_ret: float = LABELS.delisting_fallback_ret,
    emit_dates: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Realized forward return per (rebalance_date, permno).

    Window   : each rebalance tau labels the period from tau to the NEXT
               rebalance in ``rebalance_dates``. The label horizon IS the
               holding period of the book formed at tau; the final rebalance
               has no successor and carries no label.
    Grid     : ``rebalance_dates`` MUST be the full rebalance grid, because it
               is what defines every label's exit date. Pass ``emit_dates`` to
               restrict which rebalances appear in the result. Handing a bare
               SUBSET as the grid would silently exit each label at the next
               date of the subset -- an over-long window wherever the subset
               skips a rebalance, and no label at all for its last date.
    Primary  : configurable price-to-price path. ``open_to_close`` enters at
               open(tau + lag) and exits at the close of the next rebalance,
               so a next-open net replay shares the gross window close.
    Fallback : when a price is missing, compound DlyRet over the same economic
               window INCLUSIVE of the exit date -- captures any delisting-day
               return that CRSP CIZ embeds in DlyRet on the delisting date.
    Backstop : if a name carries DlyDelFlg in the holding window AND the two
               paths above produced no value, charge `delisting_fallback_ret`.
    F2       : on the CRSP path, an in-window delisting event whose measured
               DelRet is MISSING and whose reason is failure-type/unrecorded
               earns `LABELS.delisting_performance_ret` compounded onto its
               partial path (Shumway 1997); acquisition-type events settle at
               the last price and a measured DelRet is never overwritten.
    """
    if execution_lag_days is None:
        execution_lag_days = effective_execution_lag_days(BACKTEST)
    if return_convention is None:
        return_convention = effective_return_convention(BACKTEST, LABELS.return_convention)
    mode = str(return_convention).strip().lower()
    if mode not in {"open_to_open", "open_to_close", "close_to_close"}:
        raise ValueError(
            "return convention must be 'open_to_open', 'open_to_close', or 'close_to_close'"
        )

    entry_price_col, exit_price_col = _execution_price_columns(panel, mode)
    # One set of grid coordinates for every column reshaped below; `dtype=None`
    # keeps each source dtype, so `ret` stays float64 as the loader intends.
    axes = panel_axes(panel)
    entry_prices = dense_pivot(panel, entry_price_col, axes=axes)
    if exit_price_col == entry_price_col:
        exit_prices = entry_prices
    else:
        exit_prices = dense_pivot(panel, exit_price_col, axes=axes)
    rets = dense_pivot(panel, "ret", axes=axes)

    # Delisting date per security whose event carries NO measured DelRet and a
    # failure-type / unrecorded reason; populated on the CRSP path below.
    unpaid_perf_event_date = pd.Series(dtype="datetime64[ns]")
    if "del_flg" in panel.columns:
        if pd.api.types.is_bool_dtype(panel["del_flg"]):
            is_del = panel["del_flg"].fillna(False).astype(bool)
        else:
            s = panel["del_flg"].astype(str).str.strip().str.upper()
            false_values = {"", "NAN", "N", "0", "NONE", "FALSE", "F", "NO"}
            is_del = ~s.isin(false_values)
        # Build a minimal three-column frame before pivoting: assigning onto the
        # full panel would deep-copy every column of a multi-gigabyte table.
        del_frame = pd.DataFrame(
            {
                "date": panel["date"].to_numpy(),
                "permno": panel["permno"].to_numpy(),
                "_d": is_del.to_numpy(),
            }
        )
        # Absent cells are False. `dense_pivot` fills them directly into a
        # packed bool grid, rather than materialising an object grid and two
        # masked intermediates the way a pivot plus fillna would.
        del_flag = dense_pivot(del_frame, "_d", axes=axes, dtype=bool, fill=False)
        del del_frame

        # Identify delisting EVENTS whose measured DelRet is missing
        # and whose reason is failure-type or unrecorded. The loader's fold
        # leaves `ret` untouched for them, so without correction the security
        # settles at its last traded close -- optimistic for exactly the names
        # most likely to sit in the short tail (Shumway 1997). The holding-window
        # loop below compounds the configured performance-delisting return onto
        # the partial path of these events. Gated on a finite DelRet, so a
        # measured payment is never touched; acquisition-type reasons settle at
        # the last price, matching `delisting_policy`.
        if SOURCE_EMBEDS_DELISTING_RETURN and "del_ret" in panel.columns:
            ev_mask = is_del.to_numpy(copy=False)
            if ev_mask.any():
                ev = pd.DataFrame({
                    "permno": panel["permno"].to_numpy(copy=False)[ev_mask],
                    "date": pd.to_datetime(panel["date"]).to_numpy()[ev_mask],
                    "del_ret": pd.to_numeric(panel["del_ret"], errors="coerce")
                                 .to_numpy(dtype=np.float64, copy=False)[ev_mask],
                })
                if "del_action" in panel.columns:
                    ev["action"] = (panel["del_action"].astype("string")
                                    .fillna("").str.strip().str.upper()
                                    .to_numpy(copy=False)[ev_mask])
                else:
                    ev["action"] = ""
                ev = ev.sort_values("date").drop_duplicates("permno", keep="last")
                acq_codes = tuple(str(c).strip().upper()
                                  for c in LABELS.delisting_acquisition_actions)
                perf_missing = (~np.isfinite(ev["del_ret"].to_numpy())
                                & ~ev["action"].isin(acq_codes).to_numpy())
                unpaid_perf_event_date = ev.loc[perf_missing].set_index("permno")["date"]
    else:
        del_flag = pd.DataFrame(False, index=rets.index, columns=rets.columns)

    trading_days = rets.index
    rb = pd.DatetimeIndex(sorted({d for d in rebalance_dates if d in trading_days}))
    rb_locs = trading_days.get_indexer(rb)

    if emit_dates is None:
        emit = None
    else:
        emit = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(emit_dates))))
        unknown = emit.difference(rb)
        if len(unknown):
            raise ValueError(
                f"{len(unknown)} emit_dates are absent from the rebalance grid "
                f"(first: {unknown[0].date()}). The grid defines every label's "
                "exit date, so a date outside it has no window."
            )
        emit = set(emit)

    policy = delisting_policy(panel)
    last_date = policy["last_date"]
    terminal_ret = policy["terminal_ret"]

    # Permnos whose unpaid delisting has already been charged, so that an event
    # on a boundary date shared by two windows is never charged twice.
    charged_unpaid: set = set()

    out = {}
    for k in range(len(rb) - 1):
        tau = rb[k]
        if emit is not None and tau not in emit:
            continue
        i = int(rb_locs[k])
        i_open = i + execution_lag_days
        # The window closes at the NEXT rebalance under every convention, so
        # the gross and net regimes share the exit close and the label horizon
        # equals the holding period of the book formed at tau.
        i_close = int(rb_locs[k + 1])
        if i_open >= i_close:
            continue
        d_open = trading_days[i_open]
        d_close = trading_days[i_close]

        # Primary: adjusted open-to-open or adjusted close-to-close, depending on config.
        # Label arithmetic runs in float64 regardless of the panel's storage
        # precision: the delisting completions below are compounded from the
        # float64 daily returns, and under pandas 3 assigning them into a
        # float32 series raises LossySetitemError rather than downcasting.
        # These are per-date 1-D series, so the upcast costs nothing.
        p0 = entry_prices.loc[d_open].astype(np.float64)
        p1 = exit_prices.loc[d_close].astype(np.float64)
        ret_primary = (p1 / p0 - 1.0).where((p0 > 0.0) & (p1 > 0.0))

        # Fallback: compound adjusted daily returns over the same economic
        # holding window. For close-to-close, ret[d_open] is the return into
        # the entry close, so compounding starts on the next trading day.
        comp_start = i_open + 1 if mode == "close_to_close" else i_open
        comp_window = trading_days[comp_start: i_close + 1]
        if len(comp_window):
            comp = (1.0 + rets.loc[comp_window[0]:comp_window[-1]]).prod(min_count=1) - 1.0
        else:
            comp = pd.Series(np.nan, index=ret_primary.index)

        flag_window = del_flag.loc[d_open:d_close]
        ret = ret_primary.copy()
        any_del = flag_window.any(axis=0).reindex(ret.index, fill_value=False)
        if SOURCE_EMBEDS_DELISTING_RETURN:
            # The compounded path already carries the delisting payment, so it is
            # the correct completion in every regime, including open-to-close
            # where a mid-window exit leaves no price at the window close.
            use_comp = ret.isna() & comp.notna()
        elif mode == "open_to_close":
            use_comp = pd.Series(False, index=ret.index)
        elif mode == "open_to_open" and strict_open_to_open:
            use_comp = ret.isna() & any_del & comp.notna()
        else:
            use_comp = ret.isna() & comp.notna()
        if use_comp.any():
            ret.loc[use_comp] = comp.loc[use_comp]

        if not SOURCE_EMBEDS_DELISTING_RETURN:
            # Delisting backstop: name flagged as delisted in [d_open, d_close]
            # whose realized return is still NaN -> conservative fallback.
            backstop = ret.isna() & any_del
            if backstop.any():
                ret.loc[backstop] = delisting_fallback_ret

        # Reason-aware termination policy. The vendor deletion-date field is too
        # sparse to rely on, so termination is detected from each security's own
        # last observed price. A name that is still trading at the rebalance but
        # leaves the panel before it can be entered carries no position and
        # returns zero; a name that leaves during the holding period earns its
        # partial path compounded with the terminal return implied by its
        # deletion reason. Securities that had already left the panel before the
        # rebalance are not part of that cross-section and keep no label.
        term_date = last_date.reindex(ret.index)
        alive_at_rebalance = term_date.notna() & (term_date >= tau)

        if not SOURCE_EMBEDS_DELISTING_RETURN:
            term_ret = terminal_ret.reindex(ret.index)
            is_terminal = term_ret.notna() & alive_at_rebalance

            gone_before_entry = is_terminal & (term_date < d_open)
            if gone_before_entry.any():
                ret.loc[gone_before_entry] = 0.0

            gone_in_window = (
                is_terminal
                & (term_date >= d_open)
                & (term_date <= d_close)
                & ret.isna()
            )
            if gone_in_window.any():
                partial = comp.reindex(ret.index).loc[gone_in_window].fillna(0.0)
                ret.loc[gone_in_window] = (
                    (1.0 + partial) * (1.0 + term_ret.loc[gone_in_window]) - 1.0
                ).astype(ret.dtype)
        else:
            # A name whose last observation is at or before the entry date cannot
            # be held: the position is entered at that date's close and the
            # security does not trade again. It therefore carries no exposure.
            # The delisting payment is embedded in the vendor's return on the
            # delisting date, which falls on or before entry in this case, so it
            # accrued to whoever held the name into that close -- not to a book
            # that entered at it. Nothing is imputed either way.
            gone_before_entry = alive_at_rebalance & (term_date <= d_open) & ret.isna()
            if gone_before_entry.any():
                ret.loc[gone_before_entry] = 0.0

            # An in-window delisting EVENT with no measured DelRet
            # earns the configured performance-delisting return on top of its
            # partial path. The entry boundary follows the convention: a
            # close-entry book is not exposed to the entry day's move (the
            # no-exposure rule above), while an open-entry book is exposed to
            # the delisting day itself when the event falls ON the entry date.
            # `<= d_close` keeps the charge inside the holding window. Events
            # with a measured DelRet never appear in this series.
            #
            # Consecutive windows share a boundary date whenever the execution
            # lag is zero (window k closes at the rebalance that opens window
            # k+1), so under the two open-entry conventions the inclusive entry
            # test and the inclusive exit test both admit an event landing
            # exactly on that date, and it would be charged in BOTH windows --
            # compounding to (1+p)^2-1, about -51% at the configured -30%. A
            # security has at most one unpaid event (the series is unique per
            # permno), so charging it at most once is exact rather than a
            # heuristic: the first window that admits it owns it. The live
            # configurations never reach the overlap -- gross is
            # close_to_close/lag 0 with its strict entry test, net is
            # open_to_close/lag 1 whose window opens past the shared date --
            # so this changes no current number and removes the trap for any
            # ablation that pairs an open convention with a zero lag.
            if len(unpaid_perf_event_date):
                ev_date = unpaid_perf_event_date.reindex(ret.index)
                entry_ok = (ev_date >= d_open) if mode in {"open_to_open", "open_to_close"} \
                    else (ev_date > d_open)
                needs = ev_date.notna() & entry_ok & (ev_date <= d_close)
                if len(charged_unpaid):
                    needs &= ~ret.index.isin(charged_unpaid)
                if needs.any():
                    charged_unpaid.update(ret.index[needs].tolist())
                    base = ret.loc[needs].astype(np.float64)
                    base = base.where(np.isfinite(base), 0.0)
                    ret.loc[needs] = (
                        (1.0 + base)
                        * (1.0 + float(LABELS.delisting_performance_ret))
                        - 1.0
                    )

        # A security that had already left the panel before this rebalance is not
        # part of this cross-section at all and must carry no label, whatever any
        # branch above produced.
        ret = ret.where(term_date.isna() | (term_date >= tau))

        out[tau] = ret

    if not out:
        empty = pd.MultiIndex.from_arrays([[], []], names=["rebalance_date", "permno"])
        return pd.DataFrame({"fwd_ret": pd.Series(dtype="float64", index=empty)})
    fwd = pd.concat(out, axis=1).T
    fwd.index.name = "rebalance_date"
    fwd.columns.name = "permno"
    # `dropna` is explicit rather than inherited from `stack`: pandas 3 keeps
    # missing entries where pandas 2 dropped them, and relying on that default
    # silently readmitted name-dates that have no realized return.
    return fwd.stack().dropna().rename("fwd_ret").to_frame()


def forward_returns_for_backtest(
    panel: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    cfg=BACKTEST,
    emit_dates: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Build realized returns for the explicit gross or net execution regime.

    ``rebalance_dates`` is the full grid; use ``emit_dates`` to restrict the
    output to an evaluation subset without changing any label's exit date.
    """
    return forward_returns(
        panel,
        rebalance_dates,
        execution_lag_days=effective_execution_lag_days(cfg),
        return_convention=effective_return_convention(cfg, LABELS.return_convention),
        emit_dates=emit_dates,
    )


def decile_labels(
    fwd: pd.DataFrame,
    n_bins: int = LABELS.n_bins,
) -> pd.Series:
    """Per-rebalance integer relevance bin in {0, ..., n_bins-1}."""
    def _q(x: pd.Series) -> pd.Series:
        try:
            return pd.qcut(x, q=n_bins, labels=False, duplicates="drop")
        except ValueError:
            return pd.Series(np.nan, index=x.index)

    s = fwd["fwd_ret"]
    out = s.groupby(level="rebalance_date").transform(_q)
    return out.rename("label").astype("Int64")

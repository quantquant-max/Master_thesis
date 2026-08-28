"""Daily panel loader for the CRSP CIZ daily stock file.

CRSP publishes a daily total return that folds in splits and distributions,
the delisting payment as a SEPARATE ``DelRet`` field, and closing bid/ask
quotes, so this path needs no adjustment-factor reconstruction and no return
sanitiser. ``DelRet`` is compounded into ``ret`` on the delisting date by
``_read_clean_crsp`` (see the note there), so the ``ret``/``adj_price`` pair
emitted below is a complete total return and no consumer has to special-case
a security that leaves the panel. ``load_panel`` accepts only the
``crsp_parquet`` source and raises on any other ``data_source``.

Output schema (long, indexed by [date, permno]):
    price, open, open_imputed, adj_price, adj_open, adj_low, adj_high,
    ret, mcap, dollar_vol, del_flg, del_reason, del_ret, sector,
    industry_code, cshoc, cshtrd, ajexdi, ipodate, bid, ask

``del_ret`` survives the fold into ``ret`` because the delisting regression
tests verify the fold against it (cash-deal terminal values); every other
diagnostic-only column (``retx``/``low``/``high``/``open_imputed``/
``price_is_quote``/``siccd``/``fic``/``gsector``/``gind``) was dropped with
the QA report -- none of them fed a feature, label, screen or the backtest.
``permno`` is the CRSP PERMNO; auxiliary Compustat data (gvkey-keyed ratios,
fundamentals, analyst files) attaches through the point-in-time bridge in
``auxiliary_data``, which is unaffected by this removal.
"""
from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .config import DATA_FILE, DATA_SOURCE, CACHE_DIR, UNIVERSE


log = logging.getLogger("data_loader")

_SELECTABLE_CACHE_VERSION = 2  # v2: fingerprint carries the panel build identity


def _selectable_cache_paths() -> tuple[Path, Path]:
    return CACHE_DIR / "selectable.parquet", CACHE_DIR / "selectable_meta.json"


def _selectable_cache_meta(
    panel: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    cfg=UNIVERSE,
) -> dict:
    return {
        "version": int(_SELECTABLE_CACHE_VERSION),
        # The panel's own build identity, not just its shape -- the very dict
        # that decides whether panel.parquet itself is current. Every historical
        # panel bump (v5 folding DelRet into `ret`, v6 dropping columns, v7
        # remapping sector, v8 adding adjusted highs/lows, v9 repairing
        # `del_flg`) left the row count, the permno count and the date range
        # untouched, so a fingerprint made only of those quantities validated a
        # universe built from the PREVIOUS panel: the selectable cache silently
        # outlived every semantic change to its own input.
        "panel_build": _panel_cache_meta(),
        "panel_rows": int(len(panel)),
        "panel_permnos": int(panel["permno"].nunique()),
        "panel_date_min": str(pd.Timestamp(panel["date"].min()).date()) if len(panel) else None,
        "panel_date_max": str(pd.Timestamp(panel["date"].max()).date()) if len(panel) else None,
        "rebalance_freq": str(cfg.rebalance_freq),
        "rebalance_day_of_month": None if cfg.rebalance_day_of_month is None else int(cfg.rebalance_day_of_month),
        "history_lookback_days": int(cfg.history_lookback_days),
        "min_history_days": int(cfg.min_history_days),
        "adv_lookback_days": int(cfg.adv_lookback_days),
        "min_adv_dollar": float(cfg.min_adv_dollar),
        "price_floor": float(cfg.price_floor),
        "top_n": int(cfg.top_n),
        "rebalance_count": int(len(rebalance_dates)),
        "rebalance_date_min": str(pd.Timestamp(rebalance_dates.min()).date()) if len(rebalance_dates) else None,
        "rebalance_date_max": str(pd.Timestamp(rebalance_dates.max()).date()) if len(rebalance_dates) else None,
    }


def _load_selectable_cache(
    panel: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    cfg=UNIVERSE,
) -> Dict[pd.Timestamp, pd.Index] | None:
    data_path, meta_path = _selectable_cache_paths()
    if not data_path.exists() or not meta_path.exists():
        return None
    try:
        expected = _selectable_cache_meta(panel, rebalance_dates, cfg=cfg)
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if cached != expected:
            return None
        frame = pd.read_parquet(data_path)
    except Exception:
        return None

    if frame.empty:
        return {}
    frame["rebalance_date"] = pd.to_datetime(frame["rebalance_date"])
    return {
        pd.Timestamp(tau): pd.Index(chunk["permno"].to_numpy(copy=False))
        for tau, chunk in frame.groupby("rebalance_date", sort=False)
    }


def _write_selectable_cache(
    selectable: Dict[pd.Timestamp, pd.Index],
    panel: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    cfg=UNIVERSE,
) -> None:
    data_path, meta_path = _selectable_cache_paths()
    rows: list[pd.DataFrame] = []
    for tau, permnos in selectable.items():
        if permnos is None or len(permnos) == 0:
            continue
        rows.append(
            pd.DataFrame(
                {
                    "rebalance_date": pd.Timestamp(tau),
                    "permno": np.asarray(permnos),
                }
            )
        )
    if rows:
        out = pd.concat(rows, ignore_index=True)
    else:
        out = pd.DataFrame(
            {
                "rebalance_date": pd.Series(dtype="datetime64[ns]"),
                "permno": pd.Series(dtype=panel["permno"].dtype),
            }
        )
    out.to_parquet(data_path, index=False)
    meta_path.write_text(json.dumps(_selectable_cache_meta(panel, rebalance_dates, cfg=cfg), indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Sector mapping -- Fama-French 12 industries from SIC codes
# ---------------------------------------------------------------------------
def _sic_to_ff12(sic) -> str:
    """Disjoint-range FF-12 mapping from SIC codes.

    This is THE sector vocabulary of the pipeline: the panel's ``sector``
    column is built from it, so backtest sector demeaning, the coarse
    industry-relative fallback in features, and (if enabled) sector one-hots
    all share one classification derived from one vendor field (SICCD, valid
    on 99.995% of rows over the full history). The ICB sector it replaced was
    empty ("Other") outside roughly 2008-2023, which silently disabled sector
    neutralization for more than half the sample.
    """
    if sic is None or not np.isfinite(sic):
        return "Other"
    s = int(sic)
    if (100 <= s <= 999) or (2000 <= s <= 2399) or (2700 <= s <= 2749) \
            or (2770 <= s <= 2799) or (3100 <= s <= 3199) or (3940 <= s <= 3989):
        return "NoDur"
    if (2500 <= s <= 2519) or (2590 <= s <= 2599) or (3630 <= s <= 3659) \
            or (3710 <= s <= 3711) or (3714 <= s <= 3714) or (3716 <= s <= 3716) \
            or (3750 <= s <= 3751) or (3792 <= s <= 3792) or (3900 <= s <= 3939) \
            or (3990 <= s <= 3999):
        return "Durbl"
    if (2520 <= s <= 2589) or (2600 <= s <= 2699) or (2750 <= s <= 2769) \
            or (3000 <= s <= 3099) or (3200 <= s <= 3569) or (3580 <= s <= 3621) \
            or (3623 <= s <= 3629) or (3700 <= s <= 3709) or (3712 <= s <= 3713) \
            or (3715 <= s <= 3715) or (3717 <= s <= 3749) or (3752 <= s <= 3791) \
            or (3793 <= s <= 3799) or (3830 <= s <= 3839) or (3860 <= s <= 3899):
        return "Manuf"
    if (1200 <= s <= 1399) or (2900 <= s <= 2999):
        return "Enrgy"
    if (2800 <= s <= 2829) or (2840 <= s <= 2899):
        return "Chems"
    if (3570 <= s <= 3579) or (3622 <= s <= 3622) or (3660 <= s <= 3692) \
            or (3694 <= s <= 3699) or (3810 <= s <= 3829) or (7370 <= s <= 7379):
        return "BusEq"
    if 4800 <= s <= 4899:
        return "Telcm"
    if 4900 <= s <= 4949:
        return "Utils"
    if (5000 <= s <= 5999) or (7200 <= s <= 7299) or (7600 <= s <= 7699):
        return "Shops"
    if (2830 <= s <= 2839) or (3693 <= s <= 3693) or (3840 <= s <= 3859) \
            or (8000 <= s <= 8099):
        return "Hlth"
    if 6000 <= s <= 6999:
        return "Money"
    return "Other"


# ---------------------------------------------------------------------------
# CRSP CIZ daily path
# ---------------------------------------------------------------------------
# Only columns with at least one downstream consumer are read. DlyClose, CUSIP,
# Ticker, DlyRetx and DlyPrcFlg have none. NAICS would be the industry_code
# fallback, but SICCD is valid on 99.995% of the screened panel and NAICS fills
# exactly zero rows; ICBIndustry has no consumer either, since the sector column
# is FF-12 from SICCD and the ICB field is empty outside ~2008-2023. DlyLow and
# DlyHigh are read because close_location_21 uses the true intraday range.
#
# DelActionType, not DelReasonType, is the field that separates acquisitions
# from failures. Measured on the vendor file over the 21,363 delisting events,
# mean DelRet by action is MER +0.92% (n=10,822), GEX +1.12% (549) and GLI
# +0.01% when a final payment was made (2,380), against GDR -13.71% (6,355, and
# 13.5% of them below -50%). DelReasonType cannot carry that split: 65% of
# events report UNAV.
_CRSP_COLS = [
    "PERMNO", "DlyCalDt",
    "DlyPrc", "DlyOpen", "DlyLow", "DlyHigh", "DlyBid", "DlyAsk",
    "DlyRet", "DlyCap", "DlyPrcVol", "DlyVol", "DlyFacPrc",
    "ShrOut", "SecurityBegDt",
    "SecurityType", "SecuritySubType", "ShareType", "IssuerType", "USIncFlg",
    "PrimaryExch", "SICCD",
    "DelistingDt", "DelRet", "DelReasonType", "DelActionType",
]

# CRSP common-stock screen. EQTY/COM excludes funds, ETFs and closed-end funds;
# ShareType NS is ordinary shares (drops ADRs, units, certificates); USIncFlg
# restricts to US incorporation; the issuer types keep operating corporations and
# REIT-structured operating companies while dropping trusts and similar wrappers.
# CRSP begins in 1990; the study's model history begins 1998-04-30 and the longest
# trailing characteristic looks back 756 trading days (~3 years). Rows before this
# floor can never be read by any feature, label, or screen, so carrying them only
# costs memory. The floor leaves more than three years of headroom before the
# first training date.
_CRSP_MIN_DATE = pd.Timestamp("1995-01-01")

_CRSP_SECURITY_TYPE = "EQTY"
_CRSP_SECURITY_SUBTYPE = "COM"
_CRSP_SHARE_TYPE = "NS"
_CRSP_ISSUER_TYPES = ("CORP", "ACOR")
_CRSP_EXCHANGES = ("N", "A", "Q")


def _crsp_total_return_index(frame: pd.DataFrame) -> pd.Series:
    """Total-return price index per security, from CRSP's own daily return.

    ``adj_price`` must satisfy ``adj_price[t+h] / adj_price[t] - 1 == the realized
    total return over (t, t+h]``, because that ratio is exactly what
    ``labels.forward_returns`` computes. Compounding ``frame["ret"]`` delivers
    that by construction and needs no adjustment factor: CRSP has already folded
    splits and ordinary/non-ordinary distributions into ``DlyRet``, and the
    caller has already compounded the delisting payment into ``ret`` on the
    delisting date. This is the single largest simplification of the vendor swap
    -- the Compustat path had to reconstruct the same quantity from ``ajexdi``
    and ``trfd`` and then repair the cases where those factors disagreed.

    Must run AFTER the ``DelRet`` fold in ``_read_clean_crsp``; compounding a
    ``ret`` series that still excludes the delisting payment silently drops the
    terminal value of every security that leaves the panel.
    """
    r = frame["ret"].fillna(0.0).astype(np.float64)
    tri = (1.0 + r).groupby(frame["permno"], sort=False).cumprod()
    # Anchor each security at its own first observed price so the index carries a
    # sensible scale. The scale is irrelevant to every downstream ratio.
    first_px = frame.groupby("permno", sort=False)["price"].transform("first")
    return (tri * first_px).astype(np.float64)


def _crsp_cumulative_adjustment_factor(frame: pd.DataFrame) -> pd.Series:
    """Cumulative share-adjustment factor from CRSP's per-event ``DlyFacPrc``.

    CRSP CIZ reports ``DlyFacPrc`` as a per-event daily factor: 4.0 on the day
    of a 4:1 split and 1.0 on every other day, with ``ShrOut`` already
    reflecting the split ON the event day. Every consumer of ``ajexdi`` expects
    Compustat's cumulative semantics instead: ``shares(t) x ajexdi(t)`` must be
    constant through a pure split, so that share-issuance features read zero
    across it. The cumulative factor at ``t`` is therefore the product of all
    event factors strictly AFTER ``t`` -- a suffix product that excludes the
    row's own factor, because the same-day share count has already absorbed it.

    Requires ``frame`` sorted by (permno, date), which ``_read_clean_crsp``
    guarantees before calling.
    """
    fac = pd.to_numeric(frame["ajexdi"], errors="coerce")
    fac = fac.where(np.isfinite(fac) & (fac > 0.0), 1.0).astype(np.float64)
    suffix_incl = (fac.iloc[::-1]
                      .groupby(frame["permno"].iloc[::-1], sort=False)
                      .cumprod()
                      .iloc[::-1])
    return (suffix_incl / fac).astype(np.float64)


def _read_clean_crsp(path: Path) -> pd.DataFrame:
    """Build the (date, permno) panel from a CRSP CIZ daily parquet.

    Emits exactly the schema the Compustat path emits, plus the CRSP-only
    columns (`bid`, `ask`, `del_ret`) that have no Compustat counterpart.
    Downstream modules consume the normalized panel, so nothing outside this
    function is vendor-aware.
    """
    import pyarrow.parquet as pq

    import pyarrow as pa

    log.info("reading CRSP CIZ parquet %s ...", path)
    pf = pq.ParquetFile(path)
    # Accumulate as Arrow tables rather than pandas frames. The panel is ~45M
    # rows after screening; a pandas concat consolidates every column into one
    # contiguous block per dtype and needs roughly twice the final footprint at
    # the moment of the copy, which does not fit. Arrow concatenates chunk-wise
    # and converts once, with the source buffers freed as it goes.
    tables: list[pa.Table] = []
    kept = 0
    raw = 0
    for g in range(pf.metadata.num_row_groups):
        chunk = pf.read_row_group(g, columns=_CRSP_COLS).to_pandas()
        raw += len(chunk)
        chunk = _filter_crsp_batch(chunk)
        if not chunk.empty:
            kept += len(chunk)
            tables.append(pa.Table.from_pandas(chunk, preserve_index=False))
        del chunk
    if not tables:
        raise ValueError(f"CRSP read produced no rows from {path}")
    table = pa.concat_tables(tables, promote_options="default")
    del tables
    log.info("CRSP: %d raw rows -> %d after security screens", raw, kept)

    # Sort in Arrow, not pandas. The total-return index below compounds within
    # each security in date order, so the frame must be ordered by
    # (permno, date) exactly once. A pandas sort_values copies every column into
    # a fresh block and does not fit at this row count; Arrow sorts by building
    # an index and taking chunk-wise.
    table = table.sort_by([("permno", "ascending"), ("date", "ascending")])
    df = table.to_pandas(split_blocks=True, self_destruct=True)
    del table
    gc.collect()

    # Defensive backstop only. Duplicates are removed per batch (see
    # `_filter_crsp_batch`); any survivor here would have to straddle a row-group
    # boundary. The frame is sorted, so duplicates are adjacent and the mask is
    # cheap.
    dup_mask = df.duplicated(["permno", "date"], keep="first")
    n_dup = int(dup_mask.sum())
    if n_dup:
        log.info("CRSP: dropped %d cross-batch duplicate (permno, date) rows", n_dup)
        df = df.loc[~dup_mask]
    del dup_mask

    # DelRet arrives as a security-level join populated on every row of a
    # delisted name; `del_flg` marks the one row where it is effective (the
    # delisting date, which is also the security's last row in the file --
    # verified: zero rows follow DelistingDt for any of the 21,363 delisted
    # securities). Restrict it to that row so no consumer can apply it to the
    # security's whole life.
    if "del_ret" in df.columns and "del_flg" in df.columns:
        # The frame's buffers come from `to_pandas(split_blocks=True,
        # self_destruct=True)` and are READ-ONLY, so both columns are rebuilt
        # from writable arrays and reassigned wholesale. An in-place `.loc`
        # assignment here raises "assignment destination is read-only" -- it
        # only worked in the previous ordering because the adj_price/adj_open/
        # ajexdi assignments above it had already forced a block copy.
        del_flg = df["del_flg"].to_numpy(dtype=bool, copy=True)
        del_ret = df["del_ret"].to_numpy(dtype=np.float32, copy=True)

        # `del_flg` marks the row whose date equals DelistingDt. For most
        # securities that row is also the last one in the file, but for 55 of
        # the 12,937 screened events it does not exist at all: the security's
        # final screened observation PRECEDES its delisting date. Those events
        # would keep no flagged row, so the fold below would drop their
        # measured DelRet (53 of the 55 carry one, averaging -14.3% and
        # reaching -83.9%) and, because labels.py keys its missing-DelRet
        # policy off the same flag, they would also escape that charge -- an
        # optimistic bias concentrated in exactly the failure-type names.
        # Move the flag to the security's last observed row: the delisting
        # payment is measured from the last trading close, so that is the row
        # it compounds onto and the holder who earns it. Securities whose
        # delisting-date row DOES survive are untouched.
        #
        # The frame is sorted by (permno, date), so group boundaries are
        # contiguous and both reductions are one pass with no allocation
        # beyond the group-sized arrays.
        permno = df["permno"].to_numpy()
        is_del_sec = (df["del_reason"].to_numpy(dtype=object) != "")
        starts = np.flatnonzero(np.r_[True, permno[1:] != permno[:-1]])
        ends = np.r_[starts[1:], len(df)] - 1
        any_flag = np.logical_or.reduceat(del_flg, starts)
        any_del = np.logical_or.reduceat(is_del_sec, starts)
        orphaned = any_del & ~any_flag
        n_orphaned = int(orphaned.sum())
        if n_orphaned:
            fix_rows = ends[orphaned]
            del_flg[fix_rows] = True
            df["del_flg"] = del_flg
            log.info(
                "CRSP: %d delisting event(s) had no row on DelistingDt; flag moved "
                "to the security's last observation (%d carry a measured DelRet)",
                n_orphaned, int(np.isfinite(del_ret[fix_rows]).sum()),
            )
        del permno, is_del_sec, starts, ends, any_flag, any_del, orphaned

        del_ret[~del_flg] = np.nan
        df["del_ret"] = del_ret

        # Compound the delisting payment into the daily total return. This must
        # happen BEFORE the total-return index below, which is a cumprod of
        # `ret`.
        #
        # CRSP does NOT fold DelRet into DlyRet: on the delisting date DlyRet
        # equals DlyRetx and equals the plain price change in 99.85% of screened
        # rows, while DelRet differs (WorldCom 2002-07-29: DlyRet +28.9%, DelRet
        # -44.9%). DelRet is measured from the LAST TRADING CLOSE -- Activision
        # Blizzard's final close of 94.42 x (1 + 0.006143) = 95.00, exactly
        # Microsoft's cash consideration -- so it compounds onto that day's
        # return rather than replacing it.
        #
        # A NaN daily return on the delisting row is treated as 0.0 so the name
        # still earns its measured terminal value; a NaN DelRet leaves `ret`
        # untouched (5.3% of delisting events carry no DelRet at all, and
        # nothing is imputed for them here).
        has_dr = np.isfinite(del_ret)
        if has_dr.any():
            # Only the delisting rows are touched, so the subset arithmetic runs
            # on ~1e4 elements; `ret` itself is copied once (the full-width
            # intermediates a vectorised form would need do not fit alongside
            # the panel).
            ret = df["ret"].to_numpy(dtype=np.float64, copy=True)
            base = ret[has_dr]
            base = np.where(np.isfinite(base), base, 0.0)
            ret[has_dr] = (1.0 + base) * (1.0 + del_ret[has_dr].astype(np.float64)) - 1.0
            df["ret"] = ret
            log.info("CRSP: compounded %d delisting returns into the daily total return",
                     int(has_dr.sum()))
            del ret, base
        del del_flg, del_ret, has_dr

    # Accumulated in double precision -- ~9000 daily factors per security -- and
    # stored single. Assigned in place so no second frame is materialized.
    df["adj_price"] = _crsp_total_return_index(df).astype(np.float32, copy=False)
    # Place the open, low and high on the same total-return scale by carrying
    # each intraday ratio onto the index, so all four price series remain
    # comparable across split and distribution events. The raw low/high are
    # dropped afterwards: every consumer works on the adjusted scale.
    ratio = (df["open"] / df["price"]).where(lambda s: np.isfinite(s) & (s > 0.0), 1.0)
    df["adj_open"] = (df["adj_price"] * ratio).astype(np.float32, copy=False)
    del ratio
    for raw_col, adj_col in (("low", "adj_low"), ("high", "adj_high")):
        ratio = (df[raw_col] / df["price"]).where(lambda s: np.isfinite(s) & (s > 0.0))
        df[adj_col] = (df["adj_price"] * ratio).astype(np.float32, copy=False)
        del ratio
    df = df.drop(columns=["low", "high"])
    # Convert the per-event DlyFacPrc into a cumulative adjustment factor so
    # `cshoc x ajexdi` is split-invariant (see the helper's docstring; audit
    # finding C1: the per-event factor made net_share_issuance read ~+300% for
    # 63/252 trading days after every split).
    df["ajexdi"] = _crsp_cumulative_adjustment_factor(df).astype(np.float32, copy=False)
    gc.collect()

    # Left in (permno, date) order. Every downstream consumer either pivots --
    # which reindexes anyway -- or sorts what it needs, so a second global sort
    # back into (date, permno) buys nothing and costs a full copy.
    for col in ("sector", "del_reason", "del_action"):
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df


def _filter_crsp_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Screen and normalize one CRSP row group into panel schema."""
    m = (
        df["SecurityType"].eq(_CRSP_SECURITY_TYPE)
        & df["SecuritySubType"].eq(_CRSP_SECURITY_SUBTYPE)
        & df["ShareType"].eq(_CRSP_SHARE_TYPE)
        & df["USIncFlg"].eq("Y")
        & df["IssuerType"].isin(_CRSP_ISSUER_TYPES)
        & df["PrimaryExch"].isin(_CRSP_EXCHANGES)
    )
    df = df.loc[m]
    if df.empty:
        return pd.DataFrame()

    out = pd.DataFrame(index=df.index)
    out["date"] = pd.to_datetime(df["DlyCalDt"], errors="coerce")
    out["permno"] = pd.to_numeric(df["PERMNO"], errors="coerce")

    # abs(): CRSP signs a quote-derived price negative to mark it as such; the
    # magnitude is still the best estimate either way.
    out["price"] = pd.to_numeric(df["DlyPrc"], errors="coerce").abs()

    open_raw = pd.to_numeric(df["DlyOpen"], errors="coerce").abs()
    # The flag lets the overnight/intraday feature decomposition exclude days
    # whose open is only the imputed close (execution and labels still want
    # the filled value).
    out["open_imputed"] = open_raw.isna()
    out["open"] = open_raw.where(open_raw.notna(), out["price"])
    out["low"] = pd.to_numeric(df["DlyLow"], errors="coerce").abs()
    out["high"] = pd.to_numeric(df["DlyHigh"], errors="coerce").abs()

    out["ret"] = pd.to_numeric(df["DlyRet"], errors="coerce")
    bid = pd.to_numeric(df["DlyBid"], errors="coerce").abs()
    ask = pd.to_numeric(df["DlyAsk"], errors="coerce").abs()
    valid_quote = bid.gt(0.0) & ask.gt(bid)
    out["bid"] = bid.where(valid_quote)
    out["ask"] = ask.where(valid_quote)

    out["cshoc"] = pd.to_numeric(df["ShrOut"], errors="coerce")
    out["cshtrd"] = pd.to_numeric(df["DlyVol"], errors="coerce")
    out["mcap"] = pd.to_numeric(df["DlyCap"], errors="coerce").abs()
    out.loc[out["mcap"] <= 0, "mcap"] = np.nan
    out["dollar_vol"] = pd.to_numeric(df["DlyPrcVol"], errors="coerce").abs()

    out["ajexdi"] = pd.to_numeric(df["DlyFacPrc"], errors="coerce")
    out["ipodate"] = pd.to_datetime(df["SecurityBegDt"], errors="coerce")
    # SICCD alone: it is valid on 99.995% of the screened panel, and a NAICS
    # fallback fills exactly zero rows.
    siccd = pd.to_numeric(df["SICCD"], errors="coerce")
    out["industry_code"] = (
        siccd.where(np.isfinite(siccd) & (siccd > 0)).astype("Int64").astype(float)
    )
    # One sector vocabulary for the whole pipeline: FF-12 from the same SIC
    # codes. Mapped over the batch's unique codes (a few hundred) rather than
    # row by row.
    ff12 = {code: _sic_to_ff12(code) for code in siccd.dropna().unique()}
    out["sector"] = siccd.map(ff12).fillna("Other")

    deldt = pd.to_datetime(df["DelistingDt"], errors="coerce")
    out["del_flg"] = deldt.eq(out["date"]).fillna(False).astype(bool)
    out["del_reason"] = df["DelReasonType"].fillna("").astype(str)
    # CIZ delisting ACTION (MER/GEX/GLI/GDR): the field that says whether the
    # security was bought out or dropped. Carried on every row of a delisted
    # security by the vendor's security-level join, like del_reason.
    out["del_action"] = df["DelActionType"].fillna("").astype(str).str.strip().str.upper()
    out["del_ret"] = pd.to_numeric(df["DelRet"], errors="coerce")

    out = out.dropna(subset=["date", "permno", "price"])
    out = out.loc[(out["price"] > 0.0) & out["date"].ge(_CRSP_MIN_DATE)]
    if out.empty:
        return pd.DataFrame()

    # The source file carries the distribution table joined onto the daily
    # record, so a security that paid more than one distribution on the same
    # ex-date appears once per distribution (DisSeqNbr 1, 2, ...). Those rows
    # repeat the daily price, return and capitalisation verbatim -- verified on
    # the vendor file, where price, return and cap each resolve to exactly one
    # distinct value within every duplicated (PERMNO, date) key -- and no
    # distribution column is read here, so collapsing them is lossless. Doing it
    # per batch keeps the concatenated frame smaller as well.
    out = out.drop_duplicates(["permno", "date"], keep="first")
    out["permno"] = out["permno"].astype(np.int64)

    # Downcast per batch rather than after the concat: the concatenated panel is
    # ~45M rows and holding it in double precision does not fit. `ret` stays
    # double because the total-return index compounds it across the full history.
    for col in (
        "price", "open", "low", "high", "mcap", "dollar_vol", "industry_code",
        "cshoc", "cshtrd", "ajexdi", "bid", "ask", "del_ret",
    ):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32, copy=False)
    out["ret"] = pd.to_numeric(out["ret"], errors="coerce").astype(np.float64, copy=False)
    for col in ("sector", "del_reason"):
        out[col] = out[col].astype("string")
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Compustat security-daily CSV path (streaming)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Public: cached panel loader
# ---------------------------------------------------------------------------
# Bump whenever the semantics of `_read_clean_crsp` change in a way that alters
# panel CONTENT (new columns are caught by the meta's schema hash implicitly
# through the version; a silent behavioral edit is not detectable from the
# file system, so the version is the honest contract).
_PANEL_CACHE_VERSION = 9  # v9: del_action (CIZ DelActionType) carried for the acquisition carve-out + del_flg moved to the last observation when no row falls on DelistingDt; v8: adj_low/adj_high (intraday range, TRI scale) + open_imputed flag re-added for the feature block; v7: sector = FF-12 from SICCD (ICB retired; full-history coverage); v6: QA-only columns dropped (retx/low/high/open_imputed/price_is_quote/siccd/fic/gsector/gind) and NAICS retired from industry_code; v5: DelRet compounded into ret on the delisting date; v4: eps/dvi/divd/div dropped; v3: DlyPrcFlg provenance; v2: cumulative ajexdi


def _panel_cache_meta() -> dict:
    """Everything that determines the content of panel.parquet."""
    src = Path(DATA_FILE)
    try:
        stat = src.stat()
        stamp = {"size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
    except OSError:
        stamp = {"size": None, "mtime_ns": None}
    return {
        "panel_cache_version": _PANEL_CACHE_VERSION,
        "data_file": str(src),
        "data_source": str(DATA_SOURCE),
        "min_date": str(_CRSP_MIN_DATE.date()),
        "screens": {
            "security_type": _CRSP_SECURITY_TYPE,
            "security_subtype": _CRSP_SECURITY_SUBTYPE,
            "share_type": _CRSP_SHARE_TYPE,
            "issuer_types": list(_CRSP_ISSUER_TYPES),
            "exchanges": list(_CRSP_EXCHANGES),
        },
        "source_stamp": stamp,
    }


def load_panel(use_cache: bool = True) -> pd.DataFrame:
    if DATA_SOURCE != "crsp_parquet":
        raise ValueError(
            f"data_source must be 'crsp_parquet'; got {DATA_SOURCE!r}."
        )
    cache = CACHE_DIR / "panel.parquet"
    meta_path = CACHE_DIR / "panel_meta.json"
    expected_meta = _panel_cache_meta()
    if use_cache and cache.exists():
        # A cached panel is served only when its recorded provenance matches
        # the current raw file (path + size + mtime), screens, and builder
        # version. Without the comparison a replaced raw file or an edited
        # screen would be ignored for the life of the cache.
        stale_reason = None
        if not meta_path.exists():
            stale_reason = "no panel_meta.json beside the cache"
        else:
            try:
                cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                stale_reason = f"unreadable panel_meta.json ({exc})"
            else:
                if cached_meta != expected_meta:
                    stale_reason = "provenance mismatch with the current source/screens"
        if stale_reason is None:
            # Low-RAM read: memory-map the file (avoids a full in-RAM copy of
            # the parquet bytes) and let pyarrow free each column buffer as it
            # converts to pandas (split_blocks + self_destruct). This roughly
            # halves peak memory versus pd.read_parquet on the ~2.6 GB panel.
            import pyarrow.parquet as _pq

            _table = _pq.read_table(cache, memory_map=True)
            panel = _table.to_pandas(split_blocks=True, self_destruct=True)
            del _table
            return panel
        log.info("panel cache stale (%s); rebuilding from raw source", stale_reason)
    if meta_path.exists():
        meta_path.unlink()
    panel = _read_clean_crsp(DATA_FILE)
    panel.to_parquet(cache, index=False)
    meta_path.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")
    return panel


# ---------------------------------------------------------------------------
# Rebalance calendar + selectable / tracking universe
# ---------------------------------------------------------------------------
def build_rebalance_dates(panel: pd.DataFrame, freq: str = UNIVERSE.rebalance_freq,
                          day_of_month: int | None = UNIVERSE.rebalance_day_of_month) -> pd.DatetimeIndex:
    """Last trading day on or before each calendar period end in the panel.

    If ``day_of_month`` is set (1..31), use the last trading day on-or-before
    the Nth calendar day of each month instead of ``freq``. This lets us avoid
    the crowded month-end print where index funds and risk-parity strategies
    rebalance.
    """
    trading_days = pd.DatetimeIndex(np.sort(panel["date"].unique()))
    if day_of_month is not None:
        d = int(day_of_month)
        d = max(1, min(28, d))  # cap at 28 so every month has the date
        months = pd.date_range(trading_days.min().to_period("M").to_timestamp(),
                               trading_days.max(), freq="MS")
        period_ends = months + pd.Timedelta(days=d - 1)
    else:
        period_ends = pd.date_range(trading_days.min(), trading_days.max(), freq=freq)
    pos = trading_days.searchsorted(period_ends, side="right") - 1
    pos = pos[pos >= 0]
    return trading_days[np.unique(pos)]


def build_selectable(
    panel: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex,
    cfg=UNIVERSE,
) -> Dict[pd.Timestamp, pd.Index]:
    """For each tau, return the set of permnos eligible to open new positions."""
    cols = ["date", "permno", "price", "mcap", "ret"]
    use_adv = "dollar_vol" in panel.columns and float(cfg.min_adv_dollar) > 0.0
    if use_adv:
        cols.append("dollar_vol")
    df = panel.loc[:, cols].sort_values(["permno", "date"], kind="mergesort").reset_index(drop=True)

    permnos = df["permno"].to_numpy(copy=False)
    dates = pd.to_datetime(df["date"]).to_numpy(dtype="datetime64[ns]")
    prices = df["price"].to_numpy(dtype=np.float32, copy=False)
    mcaps = df["mcap"].to_numpy(dtype=np.float32, copy=False)
    rets = df["ret"].to_numpy(dtype=np.float32, copy=False)
    dollar_vol = df["dollar_vol"].to_numpy(dtype=np.float32, copy=False) if use_adv else None

    unique_permnos, starts = np.unique(permnos, return_index=True)
    ends = np.r_[starts[1:], len(df)]
    rb = pd.DatetimeIndex(rebalance_dates)
    rb_values = rb.to_numpy(dtype="datetime64[ns]")

    lb = int(cfg.history_lookback_days)
    adv_lb = int(cfg.adv_lookback_days)
    min_history = int(cfg.min_history_days)
    min_adv = float(cfg.min_adv_dollar)
    price_floor = float(cfg.price_floor)
    top_n = int(cfg.top_n)
    buckets: Dict[pd.Timestamp, list[tuple[object, float]]] = {}

    for i, (permno, start, end) in enumerate(zip(unique_permnos, starts, ends), start=1):
        d = dates[start:end]
        pos = np.searchsorted(d, rb_values)
        in_bounds = pos < len(d)
        if not in_bounds.any():
            continue
        locs = pos[in_bounds]
        tau_hits = rb[in_bounds]
        exact = d[locs] == rb_values[in_bounds]
        if not exact.any():
            continue
        locs = locs[exact]
        tau_hits = tau_hits[exact]
        price_tau = prices[start:end][locs]
        mcap_tau = mcaps[start:end][locs]

        valid = np.isfinite(rets[start:end]).astype(np.int32)
        valid_csum = np.cumsum(valid, dtype=np.int32)
        prev_valid = locs - lb
        rolling_valid = valid_csum[locs].copy()
        valid_mask = prev_valid >= 0
        if valid_mask.any():
            rolling_valid[valid_mask] = rolling_valid[valid_mask] - valid_csum[prev_valid[valid_mask]]

        if dollar_vol is not None:
            dv = dollar_vol[start:end]
            finite_dv = np.isfinite(dv)
            dv_sum = np.cumsum(np.where(finite_dv, dv, 0.0), dtype=np.float64)
            dv_cnt = np.cumsum(finite_dv.astype(np.int32), dtype=np.int32)
            prev_adv = locs - adv_lb
            win_sum = dv_sum[locs].copy()
            win_cnt = dv_cnt[locs].copy()
            adv_mask = prev_adv >= 0
            if adv_mask.any():
                win_sum[adv_mask] = win_sum[adv_mask] - dv_sum[prev_adv[adv_mask]]
                win_cnt[adv_mask] = win_cnt[adv_mask] - dv_cnt[prev_adv[adv_mask]]
            adv_tau = np.where(win_cnt >= 5, win_sum / win_cnt, np.nan)
        else:
            adv_tau = np.full(len(locs), np.inf, dtype=np.float64)

        adv_ok = (adv_tau >= min_adv) if dollar_vol is None else (np.isfinite(adv_tau) & (adv_tau >= min_adv))
        eligible = (
            np.isfinite(price_tau)
            & (price_tau > price_floor)
            & np.isfinite(mcap_tau)
            & (mcap_tau > 0.0)
            & adv_ok
            & (rolling_valid >= min_history)
        )

        for tau, mcap in zip(tau_hits[eligible], mcap_tau[eligible]):
            buckets.setdefault(pd.Timestamp(tau), []).append((permno, float(mcap)))

        if i % 1000 == 0:
            log.info("  selectable permnos processed=%d/%d", i, len(unique_permnos))

    selectable: Dict[pd.Timestamp, pd.Index] = {}
    for tau in rb:
        candidates = buckets.get(pd.Timestamp(tau), [])
        if not candidates:
            continue
        perm_arr = np.asarray([permno for permno, _ in candidates])
        mcap_arr = np.asarray([mcap for _, mcap in candidates], dtype=np.float32)
        take = np.argsort(-mcap_arr, kind="mergesort")[:top_n]
        selectable[pd.Timestamp(tau)] = pd.Index(perm_arr[take])
    return selectable


def load_all(use_cache: bool = True) -> Tuple[pd.DataFrame, pd.DatetimeIndex, Dict[pd.Timestamp, pd.Index]]:
    panel = load_panel(use_cache=use_cache)
    rdates = build_rebalance_dates(panel)
    sel = _load_selectable_cache(panel, rdates, cfg=UNIVERSE) if use_cache else None
    if sel is None:
        sel = build_selectable(panel, rdates)
        # Persist the universe even when the panel was rebuilt from source.
        # Recomputing it in memory alone would leave the old file on disk, and a
        # later run reusing caches would pair a refreshed panel with a stale
        # universe with no signal that the two disagreed.
        _write_selectable_cache(sel, panel, rdates, cfg=UNIVERSE)
    return panel, rdates, sel

"""Point-in-time auxiliary fundamental data for selectable LMom rows."""
from __future__ import annotations

import logging
import hashlib
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import (
    AUX_FUNDAMENTALS_FILE,
    AUX_IBES_BRIDGE_FILE,
    AUX_RATIOS_FILE,
    AUX_RECOMMENDATIONS_FILE,
    AUX_SUE_FILE,
    CACHE_DIR,
    DATA_SOURCE,
    FEATURES as FCFG,
)


log = logging.getLogger("auxiliary_data")

NA_VALUES = ["", " ", "NA", "N/A", "NaN", "nan", "None", "null", "."]
ID_COLS = {"gvkey", "permno", "CUSIP", "Ticker", "TICKER", "OFTIC", "tic", "iid"}

# The vendor's pre-computed `accrual` ratio is not read. The pipeline carries
# ONE accruals feature, the statement-based Hribar-Collins construction
# (fund_stmt_accruals), whose inputs and point-in-time dating are controlled
# here rather than taken on trust.
MFR_SOURCE_COLS = [
    "gvkey", "permno", "public_date",
    "bm", "pe_exi", "pe_inc", "pcf", "evm",
    "roa", "roe", "GProf", "at_turn", "de_ratio",
    # Read for its SIGN only. Total debt is non-negative, so sign(debt_ebitda)
    # is sign(EBITDA), and with evm = EV/EBITDA that recovers sign(EV) -- which
    # `evm` alone cannot supply. See `fund_ebitda_to_ev` below.
    "debt_ebitda",
    # EBITDA/sales: the sign fallback for the 11.6% of rows with no debt
    # reported, a bucket 6.6x more cash-rich than the rest and therefore
    # enriched in the negative-EV names the guard targets.
    "opmbd",
]

FUNDAMENTAL_SOURCE_COLS = [
    "gvkey", "datadate", "rdq", "fdateq", "pdateq", "fqtr", "fyearq",
    "ATQ", "CAPXQ", "CAPXY", "DLTTQ", "DLCQ", "CEQQ", "IBQ", "OANCFQ", "OANCFY",
]

MFR_FEATURE_COLS = [
    "fund_bm",
    "fund_ep_exi",
    "fund_ep_inc",
    "fund_cf_to_price",
    "fund_ebitda_to_ev",
    "fund_roa",
    "fund_roe",
    "fund_gp_to_assets",
    "fund_asset_turnover",
    "fund_debt_to_equity",
]

STATEMENT_FEATURE_COLS = [
    "fund_asset_growth_yoy",
    "fund_capex_to_assets",
    "fund_stmt_accruals",
    "fund_stmt_debt_to_equity",
]

# No *_age_days freshness features: within a monthly cross-section they are
# near-degenerate. Observation age is computed inside `_merge_asof_selected`,
# where it drives the staleness gates protecting the kept features, but it is
# not emitted as a feature.
AUX_FEATURE_COLS = MFR_FEATURE_COLS + STATEMENT_FEATURE_COLS

RECOMMENDATION_SOURCE_COLS = [
    "TICKER", "CUSIP", "OFTIC", "STATPERS",
    "MEANREC", "MEDREC", "STDEV", "NUMREC", "NUMUP", "NUMDOWN", "BUYPCT", "SELLPCT", "HOLDPCT",
]

# PYEAR/PMON/surpstdev were read and coerced but consumed by no feature; they
# were trimmed with the same audit that retired the *_age_days features.
SUE_SOURCE_COLS = [
    "TICKER", "OFTIC", "MEASURE", "FISCALP", "anndats",
    "actual", "surpmean", "suescore",
]

RECOMMENDATION_FEATURE_COLS = [
    "analyst_rec_score",
    "analyst_med_rec_score",
    "analyst_rec_dispersion",
    "analyst_log_num_rec",
    "analyst_buy_pct",
    "analyst_sell_pct",
    "analyst_hold_pct",
    "analyst_buy_minus_sell",
    "analyst_revision_pressure",
    "analyst_rec_score_chg_3m",
    "analyst_buy_minus_sell_chg_3m",
    "analyst_log_num_rec_chg_3m",
]

# No beat/miss family (positive_flag, beats, positive_frac): its discreteness
# is near-degenerate within a monthly cross-section. The rolling windows are
# named _4y because the delivered file is pinned to ANNUAL periodicity below,
# so four consecutive announcements span four YEARS.
SUE_FEATURE_COLS = [
    "analyst_sue_score",
    "analyst_sue_abs_score",
    "analyst_sue_surprise_to_estimate",
    "analyst_sue_score_avg_4y",
    "analyst_sue_score_std_4y",
    "analyst_sue_score_chg_4y",
]

ANALYST_FEATURE_COLS = RECOMMENDATION_FEATURE_COLS + SUE_FEATURE_COLS


def _configured_analyst_sources() -> set[str]:
    return {str(src).strip().lower() for src in getattr(FCFG, "aux_analyst_sources", ("recommendations", "sue"))}


def _configured_analyst_feature_cols(sources: set[str] | None = None) -> list[str]:
    src = _configured_analyst_sources() if sources is None else set(sources)
    cols: list[str] = []
    if src.intersection({"recommendations", "recommendation", "rec"}):
        cols.extend(RECOMMENDATION_FEATURE_COLS)
    if "sue" in src:
        cols.extend(SUE_FEATURE_COLS)
    return cols


def _configured_path(path: Path | None, name: str) -> Path:
    if path is None:
        raise FileNotFoundError(f"auxiliary {name} file is not configured")
    if not path.exists():
        raise FileNotFoundError(f"auxiliary {name} file not found: {path}")
    return path


def _read_header(path: Path) -> list[str]:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            members = [name for name in zf.namelist() if not name.endswith("/")]
            if len(members) != 1:
                raise ValueError(f"expected exactly one CSV in {path}, found {members}")
            with zf.open(members[0]) as fh:
                return list(pd.read_csv(fh, nrows=0).columns)
    return list(pd.read_csv(path, nrows=0).columns)


# The pandas C tokenizer materialises EVERY field of a chunk before `usecols`
# drops anything, so the parser's peak allocation scales with rows x TOTAL
# columns, not with the handful of columns actually requested. The Compustat
# fundamentals extract is 697 columns wide: a 500k-row chunk asked the parser
# for 348 million fields in one allocation, which fails on a 16 GB machine
# while the 7.3 GB daily panel is resident. Budgeting fields rather than rows
# keeps the peak flat across files of very different widths, and the parsed
# result is unchanged -- chunk boundaries do not affect the concatenated frame
# (asserted in tests/test_auxiliary_csv_reader.py).
_MAX_FIELDS_PER_CHUNK = 20_000_000


def _chunksize_for(n_columns: int, cap: int = 500_000) -> int:
    return max(10_000, min(cap, _MAX_FIELDS_PER_CHUNK // max(int(n_columns), 1)))


def _read_selected_csv(path: Path, requested_cols: Iterable[str],
                       chunksize: int | None = None) -> pd.DataFrame:
    header = _read_header(path)
    if chunksize is None:
        chunksize = _chunksize_for(len(header))
    usecols = [col for col in requested_cols if col in header]
    if not usecols:
        raise ValueError(f"none of the requested columns exist in {path.name}")
    missing = sorted(set(requested_cols).difference(usecols))
    if missing:
        log.info("%s missing optional auxiliary columns: %s", path.name, ", ".join(missing))

    dtype = {col: "string" for col in usecols if col in ID_COLS}
    kwargs = {
        "usecols": usecols,
        "dtype": dtype,
        "na_values": NA_VALUES,
        "keep_default_na": True,
        "low_memory": False,
    }
    if path.suffix.lower() == ".zip":
        kwargs["compression"] = "zip"
    log.info("reading %s (%d columns, %d requested) in chunks of %d rows",
             path.name, len(header), len(usecols), int(chunksize))
    frames: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=int(chunksize), **kwargs):
        frames.append(chunk)
    if not frames:
        return pd.DataFrame(columns=usecols)
    return pd.concat(frames, ignore_index=True)


def _cache_token(path: Path, lag_bdays: int, extra: str = "") -> str:
    stat = path.stat()
    payload = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|lag={int(lag_bdays)}|{extra}".encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:12]


def _calendar_token(trading_days: pd.DatetimeIndex) -> str:
    """Stamp of the trading calendar baked into an observation cache.

    Every `usable_date` is snapped to the panel's trading days, and rows whose
    known_date falls after the panel's last day are dropped at build time -- so
    a cache built against a shorter panel silently loses the newest
    observations if it is reused after the panel is extended. Folding the
    calendar bounds into the token invalidates it instead.
    """
    if trading_days is None or len(trading_days) == 0:
        return "cal-empty"
    return f"{pd.Timestamp(trading_days.min()).date()}_{pd.Timestamp(trading_days.max()).date()}_{len(trading_days)}"


def _to_numeric(frame: pd.DataFrame, cols: Iterable[str]) -> None:
    for col in cols:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(np.float32)


def _to_date(frame: pd.DataFrame, cols: Iterable[str]) -> None:
    for col in cols:
        if col in frame.columns:
            frame[col] = pd.to_datetime(frame[col], errors="coerce")


def _clean_text(series: pd.Series) -> pd.Series:
    out = series.astype("string").str.strip()
    return out.mask(out.str.len().fillna(0).eq(0))


def _clean_upper(series: pd.Series) -> pd.Series:
    return _clean_text(series).str.upper()


def _clean_cusip(series: pd.Series) -> pd.Series:
    cleaned = _clean_upper(series).str.replace(r"[^0-9A-Z]", "", regex=True)
    return cleaned.mask(cleaned.str.len().fillna(0).eq(0))


def _cusip8(series: pd.Series) -> pd.Series:
    cleaned = _clean_cusip(series)
    out = cleaned.where(cleaned.str.len().ge(8), pd.NA).str.slice(0, 8)
    short_numeric = cleaned.str.fullmatch(r"\d{1,7}").fillna(False)
    out = out.where(~short_numeric, cleaned.str.zfill(8))
    return out.astype("string")


def _stable_unique_map(frame: pd.DataFrame, keys: list[str], keep_cols: list[str]) -> pd.DataFrame:
    cols = keys + [col for col in keep_cols if col in frame.columns]
    required = keys + ["gvkey"]
    work = frame.loc[:, cols].dropna(subset=[col for col in required if col in cols]).copy()
    if work.empty:
        return pd.DataFrame(columns=cols)
    grouped = work.groupby(keys, as_index=False, sort=False)
    first = grouped.first()
    gvkey_counts = grouped["gvkey"].nunique().rename(columns={"gvkey": "gvkey_nunique"})
    out = first.merge(gvkey_counts, on=keys, how="left")
    return out.loc[out["gvkey_nunique"].eq(1)].drop(columns="gvkey_nunique")


def _percentage_to_unit(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").astype(np.float32)
    finite = numeric[np.isfinite(numeric)]
    if not finite.empty and finite.abs().quantile(0.95) > 1.5:
        numeric = numeric / 100.0
    return numeric.astype(np.float32)


def _safe_inverse(values: pd.Series, *, positive_only: bool = False, min_abs: float = 1e-4) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").astype(np.float32)
    if positive_only:
        denom = numeric.where(np.isfinite(numeric) & (numeric > min_abs))
    else:
        denom = numeric.where(np.isfinite(numeric) & (numeric.abs() > min_abs))
    return (1.0 / denom).astype(np.float32)


def _enterprise_value_yield(
    evm: pd.Series,
    debt_ebitda: pd.Series | None,
    ebitda_margin: pd.Series | None = None,
) -> pd.Series:
    """EBITDA/EV from the vendor multiple, left missing where EV is negative.

    The signed inverse of ``evm`` is the right transform for a distressed firm:
    negative EBITDA over positive EV gives a negative yield, which ranks in the
    bad tail exactly as a negative P/E does. But the sign of ``evm`` alone does
    not say WHY it is negative. EV/EBITDA is also negative when net cash exceeds
    market value (EV < 0) while the firm is profitable -- the opposite economic
    case, and one of the cheapest positions available -- and both landed at the
    expensive extreme.

    There is no value that would place them correctly either: EBITDA/EV has a
    pole at EV = 0 and is not on a common scale across it, so where EV is
    negative the yield is left missing for the per-date median fill to centre,
    rather than asserting an ordering the ratio cannot support.

    Two vendor fields recover the sign of EV, both through the sign of EBITDA.
    ``debt_ebitda`` is exact: total debt is non-negative, so evm/debt_ebitda is
    EV/debt with EBITDA cancelling. It is missing or zero for 11.6% of rows, and
    that bucket cannot simply be waved through -- debt-free firms are 6.6 times
    more cash-rich than the rest (median cash ratio 2.49 against 0.38), so it is
    ENRICHED in exactly the negative-EV names this guard exists for. ``opmbd``
    (EBITDA/sales) fills it: sales are positive, so it carries EBITDA's sign, it
    agrees with ``debt_ebitda`` on 99.72% of the 1.76M rows where both exist,
    and it resolves 92.8% of the bucket.

    Measured on the vendor file: 69.65% of observations are ordinary
    (EV > 0, EBITDA > 0) and 18.74% are distressed and stay in the bad tail.
    The guard masks 734 negative-EV rows on ``debt_ebitda`` alone, 353 of them
    profitable, and 470 more through the margin fallback: 1,204 in total, 0.06%
    of observations. The
    ~7% of the bucket that neither field resolves keeps the signed inverse.
    """
    out = _safe_inverse(evm)
    if debt_ebitda is None and ebitda_margin is None:
        return out
    multiple = np.sign(pd.to_numeric(evm, errors="coerce"))
    if debt_ebitda is None:
        ebitda_sign = pd.Series(np.nan, index=out.index)
    else:
        ebitda_sign = np.sign(pd.to_numeric(debt_ebitda, errors="coerce"))
    if ebitda_margin is not None:
        # Zero means "no debt reported", not "EBITDA is zero", so it is as
        # uninformative as a missing value and takes the fallback too.
        fallback = np.sign(pd.to_numeric(ebitda_margin, errors="coerce"))
        ebitda_sign = ebitda_sign.where(ebitda_sign.notna() & (ebitda_sign != 0), fallback)
    negative_ev = (multiple * ebitda_sign) < 0
    return out.mask(negative_ev.fillna(False))


def _surprise_to_estimate(actual: pd.Series, consensus: pd.Series,
                          min_abs: float = 0.01) -> pd.Series:
    """Earnings surprise scaled by the MAGNITUDE of the consensus estimate.

    Scaling by the signed estimate inverts the feature for every loss-making
    firm: a consensus of $-1.00 against an actual of $-0.50 is a fifty-cent
    beat, but the signed denominator returns $-0.50 and the model reads a miss.
    Negative consensus EPS is not a rare corner -- it concentrates in small caps
    and in downturns, which is where the short leg is most active -- so the
    inversion was systematic. Positive-consensus observations are unchanged.
    """
    return _safe_divide(actual - consensus, consensus.abs(), min_abs=min_abs)


def _safe_divide(numer: pd.Series, denom: pd.Series, min_abs: float = 1e-6) -> pd.Series:
    numer = pd.to_numeric(numer, errors="coerce")
    denom = pd.to_numeric(denom, errors="coerce")
    denom = denom.where(np.isfinite(denom) & (denom.abs() > min_abs))
    return (numer / denom).astype(np.float32)


def _next_trading_after(known_dates: pd.Series, trading_days: pd.DatetimeIndex, lag_bdays: int) -> pd.Series:
    known = pd.to_datetime(known_dates, errors="coerce")
    out = pd.Series(pd.NaT, index=known.index, dtype="datetime64[ns]")
    valid = known.notna()
    if not valid.any() or len(trading_days) == 0:
        return out
    days = pd.DatetimeIndex(trading_days).sort_values().to_numpy(dtype="datetime64[ns]")
    known_values = known.loc[valid].to_numpy(dtype="datetime64[ns]")
    lag = max(int(lag_bdays), 1)
    positions = np.searchsorted(days, known_values, side="right") + lag - 1
    in_range = positions < len(days)
    valid_index = known.loc[valid].index.to_numpy()
    out.loc[valid_index[in_range]] = days[positions[in_range]]
    return out


def _conservative_known_date(
    frame: pd.DataFrame,
    *,
    datadate_col: str = "datadate",
    candidate_cols: tuple[str, ...] = ("rdq", "pdateq", "fdateq"),
    default_lag_days: int = 90,
    q4_lag_days: int | None = None,
    fqtr_col: str | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Point-in-time "known" date for a statement-style frame.

    An announcement-style date (``rdq``/``pdateq``/``fdateq``) is trusted only
    when it is on or after the fiscal period end (``datadate``). When no usable
    announcement date exists, the observation is treated as known only after a
    conservative lag from the fiscal period end, so a missing ``rdq`` can never
    make a statement usable earlier than it plausibly was. The selected source is
    returned so the share of rows relying on each fallback is auditable.
    """
    datadate = pd.to_datetime(frame[datadate_col], errors="coerce")
    known = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    source = pd.Series("conservative_lag", index=frame.index, dtype="string")
    for col in candidate_cols:
        if col not in frame.columns:
            continue
        candidate = pd.to_datetime(frame[col], errors="coerce")
        mask = known.isna() & candidate.notna() & datadate.notna() & candidate.ge(datadate)
        known.loc[mask] = candidate.loc[mask]
        source.loc[mask] = col
    if q4_lag_days is not None and fqtr_col is not None and fqtr_col in frame.columns:
        fqtr = pd.to_numeric(frame[fqtr_col], errors="coerce")
        lag_days = np.where(fqtr.eq(4), int(q4_lag_days), int(default_lag_days))
    else:
        lag_days = np.full(len(frame), int(default_lag_days), dtype=np.int64)
    fallback = datadate + pd.to_timedelta(lag_days, unit="D")
    known = known.where(known.notna(), fallback)
    return known, source


def _build_identifier_bridge() -> pd.DataFrame:
    ratios_path = _configured_path(AUX_RATIOS_FILE, "monthly financial ratios identifier bridge")
    ratios = _read_selected_csv(ratios_path, ["gvkey", "permno", "public_date", "Ticker", "CUSIP"])
    _to_date(ratios, ["public_date"])
    ratios["gvkey"] = pd.to_numeric(ratios["gvkey"], errors="coerce").astype("Int64")
    ratios["crsp_permno"] = pd.to_numeric(ratios.get("permno"), errors="coerce").astype("Int64")
    ratios["cusip8"] = _cusip8(ratios["CUSIP"])
    ratios["ticker"] = _clean_upper(ratios["Ticker"])
    ratio_bridge = ratios.loc[:, ["public_date", "gvkey", "crsp_permno", "cusip8", "ticker"]].rename(columns={"public_date": "asof_date"})
    ratio_bridge["source"] = "ratios"

    parts = [ratio_bridge]
    if AUX_FUNDAMENTALS_FILE is not None and AUX_FUNDAMENTALS_FILE.exists():
        fundamentals = _read_selected_csv(
            AUX_FUNDAMENTALS_FILE,
            ["gvkey", "datadate", "rdq", "fdateq", "pdateq", "tic", "CUSIP"],
        )
        _to_date(fundamentals, ["datadate", "rdq", "fdateq", "pdateq"])
        fundamentals["gvkey"] = pd.to_numeric(fundamentals["gvkey"], errors="coerce").astype("Int64")
        fundamentals["cusip8"] = _cusip8(fundamentals["CUSIP"])
        fundamentals["ticker"] = _clean_upper(fundamentals["tic"])
        # Conservative point-in-time as-of date: an announcement date is trusted
        # only when it is on or after the fiscal period end; otherwise the row is
        # treated as known only after a conservative lag from the period end. This
        # closes the loose rdq->datadate fallback that could make an identifier
        # mapping active before the statement was plausibly public.
        known_asof, _known_asof_source = _conservative_known_date(
            fundamentals,
            datadate_col="datadate",
            candidate_cols=("rdq", "pdateq", "fdateq"),
            default_lag_days=90,
        )
        fundamentals["asof_date"] = known_asof
        fundamental_bridge = fundamentals.loc[:, ["asof_date", "gvkey", "cusip8", "ticker"]]
        fundamental_bridge["crsp_permno"] = pd.Series(pd.NA, index=fundamental_bridge.index, dtype="Int64")
        fundamental_bridge["source"] = "fundamentals"
        parts.append(fundamental_bridge)

    bridge = pd.concat(parts, ignore_index=True, sort=False)
    bridge = bridge.dropna(subset=["asof_date", "gvkey"])
    bridge["gvkey"] = pd.to_numeric(bridge["gvkey"], errors="coerce").astype("Int64")
    bridge["crsp_permno"] = pd.to_numeric(bridge["crsp_permno"], errors="coerce").astype("Int64")
    return bridge.drop_duplicates(["asof_date", "gvkey", "crsp_permno", "cusip8", "ticker", "source"])


def _identifier_bridge() -> pd.DataFrame:
    # The cache name embeds a content token (path + size + mtime) of every
    # input file the bridge is built from, so a refreshed WRDS pull invalidates
    # it automatically. Without that, newly listed gvkeys would keep whatever
    # links the stale bridge held.
    ratios_path = _configured_path(AUX_RATIOS_FILE, "monthly financial ratios identifier bridge")
    token_parts = [_cache_token(ratios_path, 0)]
    if AUX_FUNDAMENTALS_FILE is not None and AUX_FUNDAMENTALS_FILE.exists():
        token_parts.append(_cache_token(AUX_FUNDAMENTALS_FILE, 0))
    cache = CACHE_DIR / f"extra_identifier_bridge_{'_'.join(token_parts)}.parquet"
    legacy = CACHE_DIR / "extra_identifier_bridge.parquet"
    if legacy.exists():
        legacy.unlink()
    if cache.exists():
        try:
            bridge = pd.read_parquet(cache)
            bridge["asof_date"] = pd.to_datetime(bridge["asof_date"], errors="coerce")
            bridge["gvkey"] = pd.to_numeric(bridge["gvkey"], errors="coerce").astype("Int64")
            if "crsp_permno" not in bridge.columns:
                bridge["crsp_permno"] = pd.Series(pd.NA, index=bridge.index, dtype="Int64")
            else:
                bridge["crsp_permno"] = pd.to_numeric(bridge["crsp_permno"], errors="coerce").astype("Int64")
            return bridge
        except Exception as exc:  # pragma: no cover - defensive cache fallback
            log.warning("failed to read cached identifier bridge %s: %s", cache, exc)

    bridge = _build_identifier_bridge()
    cache.parent.mkdir(parents=True, exist_ok=True)
    bridge.to_parquet(cache, index=False)
    return bridge


# ---------------------------------------------------------------------------
# Panel identifier space
# ---------------------------------------------------------------------------
# The auxiliary files are keyed on Compustat's gvkey. The panel is keyed on
# whatever the price vendor uses: gvkey for the Compustat path, CRSP's PERMNO for
# the CRSP path. Everything below funnels through `panel_id` so that exactly one
# function knows which space the panel is in.
PANEL_ID_SPACE = "permno" if DATA_SOURCE == "crsp_parquet" else "gvkey"


def _gvkey_permno_asof() -> pd.DataFrame:
    """Point-in-time gvkey -> PERMNO map, with ambiguity dropped rather than resolved.

    Three properties are load-bearing and are asserted by the tests:

    1. *Point in time.* Rows carry the `asof_date` at which the link was
       observed. Callers resolve with a backward `merge_asof`, so a link that
       only appears later can never be used earlier.
    2. *Unique per (gvkey, asof_date).* A gvkey that resolves to more than one
       PERMNO on the same date is dropped for that date, never resolved by
       position. 3% of linked gvkeys change PERMNO at some point in the sample --
       usually a share-class or reincorporation event -- and those transitions
       must be honoured rather than flattened to a single value.
    3. *No fan-out.* The map has one row per (gvkey, asof_date), so joining it
       onto an observation frame cannot duplicate observations.
    """
    bridge = _identifier_bridge()
    link = bridge.loc[
        bridge["crsp_permno"].notna() & bridge["gvkey"].notna(),
        ["asof_date", "gvkey", "crsp_permno"],
    ].copy()
    # A bridge with no linked rows at all is a configuration failure, not a data
    # condition, and must not be mistaken for "everything was ambiguous" below.
    if link.empty:
        raise ValueError(
            "CRSP panel requires a gvkey->PERMNO identifier bridge, but the bridge "
            "carries no linked rows. Rebuild outputs/cache/extra_identifier_bridge.parquet."
        )
    link["asof_date"] = pd.to_datetime(link["asof_date"], errors="coerce")
    link = link.dropna(subset=["asof_date"])
    link["gvkey"] = link["gvkey"].astype("Int64")
    link["crsp_permno"] = link["crsp_permno"].astype("Int64")
    link = link.drop_duplicates(["asof_date", "gvkey", "crsp_permno"])

    # Drop (gvkey, date) pairs that carry more than one PERMNO. Picking one would
    # silently attach a company's fundamentals to the wrong share class.
    n_ids = link.groupby(["asof_date", "gvkey"])["crsp_permno"].transform("nunique")
    dropped = int((n_ids > 1).sum())
    if dropped:
        log.info("identifier bridge: dropped %d ambiguous gvkey-date links", dropped)
    link = link.loc[n_ids.eq(1)]

    out = (
        link.rename(columns={"crsp_permno": "permno"})
        .drop_duplicates(["asof_date", "gvkey"])
        .sort_values(["asof_date", "gvkey"], kind="mergesort")
        .reset_index(drop=True)
    )
    return out


def _attach_panel_id(obs: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Add a `panel_id` column to a gvkey-keyed observation frame.

    Under the Compustat panel this is the gvkey itself and the function is a
    rename. Under the CRSP panel it resolves gvkey -> PERMNO as of `date_col`,
    which is the date the observation first becomes usable, so the link is never
    read ahead of the information it carries. Observations with no link on or
    before that date are dropped: an unmapped fundamental is a missing feature,
    which the cross-sectional median fill already handles, whereas a mis-mapped
    one is a wrong feature attached to a real traded name.
    """
    if obs.empty:
        return obs.assign(panel_id=pd.Series(dtype="Int64"))
    if PANEL_ID_SPACE == "gvkey":
        return obs.assign(panel_id=obs["gvkey"].astype("Int64"))

    link = _gvkey_permno_asof()
    if link.empty:
        # Every candidate link was ambiguous. That is a data condition, not a
        # configuration failure: drop the observations rather than resolve them.
        log.warning("identifier bridge: no unambiguous gvkey->PERMNO links; dropping all auxiliary observations")
        return obs.iloc[:0].assign(panel_id=pd.Series(dtype="Int64"))
    left = obs.copy()
    left["gvkey"] = left["gvkey"].astype("Int64")
    left[date_col] = pd.to_datetime(left[date_col], errors="coerce")
    left = left.dropna(subset=["gvkey", date_col])
    left["__aux_order"] = np.arange(len(left), dtype=np.int64)

    n_before = len(left)
    merged = pd.merge_asof(
        left.sort_values(date_col, kind="mergesort"),
        link.rename(columns={"asof_date": "__link_date"}),
        by="gvkey",
        left_on=date_col,
        right_on="__link_date",
        direction="backward",
    )
    assert len(merged) == n_before, "identifier bridge fanned out the observation frame"
    merged = merged.rename(columns={"permno": "panel_id"}).drop(columns=["__link_date"])
    n_mapped = int(merged["panel_id"].notna().sum())
    if n_before:
        log.info(
            "identifier bridge: mapped %d of %d auxiliary observations to PERMNO (%.1f%%)",
            n_mapped, n_before, 100.0 * n_mapped / n_before,
        )
    merged = merged.dropna(subset=["panel_id"])
    merged["panel_id"] = merged["panel_id"].astype("Int64")
    return merged.sort_values("__aux_order", kind="mergesort").drop(columns="__aux_order").reset_index(drop=True)


def _mapped_recommendations(path: Path) -> pd.DataFrame:
    cache = CACHE_DIR / "auxiliary" / f"recommendations_mapped_{_cache_token(path, 0)}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    log.info("loading analyst recommendations from %s", path)
    frame = _read_selected_csv(path, RECOMMENDATION_SOURCE_COLS)
    _to_date(frame, ["STATPERS"])
    _to_numeric(frame, [col for col in RECOMMENDATION_SOURCE_COLS if col not in {"TICKER", "CUSIP", "OFTIC", "STATPERS"}])
    frame["ibes_ticker"] = _clean_text(frame["TICKER"])
    frame["oftic"] = _clean_upper(frame["OFTIC"])
    frame["cusip8"] = _cusip8(frame["CUSIP"])

    bridge = _identifier_bridge()
    cusip_bridge = _stable_unique_map(bridge.dropna(subset=["cusip8", "gvkey"]), ["cusip8"], ["gvkey", "crsp_permno"])
    mapped = frame.merge(cusip_bridge, on="cusip8", how="left")
    mapped["gvkey"] = pd.to_numeric(mapped["gvkey"], errors="coerce").astype("Int64")
    if "crsp_permno" in mapped.columns:
        mapped["crsp_permno"] = pd.to_numeric(mapped["crsp_permno"], errors="coerce").astype("Int64")
    cache.parent.mkdir(parents=True, exist_ok=True)
    mapped.to_parquet(cache, index=False)
    return mapped


def _recommendation_observations(path: Path, trading_days: pd.DatetimeIndex, lag_bdays: int, mapped: pd.DataFrame | None = None) -> pd.DataFrame:
    cache = CACHE_DIR / "auxiliary" / f"recommendation_observations_{_cache_token(path, lag_bdays, _calendar_token(trading_days))}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    frame = _mapped_recommendations(path) if mapped is None else mapped.copy()
    frame = frame.dropna(subset=["gvkey", "STATPERS"]).copy()
    if frame.empty:
        return pd.DataFrame(columns=["gvkey", "known_date", "usable_date"] + RECOMMENDATION_FEATURE_COLS)

    frame["known_date"] = pd.to_datetime(frame["STATPERS"], errors="coerce")
    for col in ["MEANREC", "MEDREC", "STDEV", "NUMREC", "NUMUP", "NUMDOWN"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(np.float32)
    for col in ["BUYPCT", "SELLPCT", "HOLDPCT"]:
        frame[col] = _percentage_to_unit(frame[col])
    frame = frame.sort_values(["gvkey", "known_date"], kind="mergesort")

    grouped = frame.groupby(["gvkey", "known_date"], as_index=False, sort=False).agg({
        "MEANREC": "mean",
        "MEDREC": "mean",
        "STDEV": "mean",
        "NUMREC": "mean",
        "NUMUP": "mean",
        "NUMDOWN": "mean",
        "BUYPCT": "mean",
        "SELLPCT": "mean",
        "HOLDPCT": "mean",
    })
    grouped = grouped.sort_values(["gvkey", "known_date"], kind="mergesort")

    out = pd.DataFrame(index=grouped.index)
    out["gvkey"] = grouped["gvkey"].astype("Int64")
    out["known_date"] = grouped["known_date"]
    out["usable_date"] = _next_trading_after(out["known_date"], trading_days, lag_bdays)
    out["analyst_rec_score"] = (6.0 - grouped["MEANREC"]).astype(np.float32)
    out["analyst_med_rec_score"] = (6.0 - grouped["MEDREC"]).astype(np.float32)
    out["analyst_rec_dispersion"] = grouped["STDEV"].astype(np.float32)
    out["analyst_log_num_rec"] = np.log1p(grouped["NUMREC"].clip(lower=0.0)).astype(np.float32)
    out["analyst_buy_pct"] = grouped["BUYPCT"].astype(np.float32)
    out["analyst_sell_pct"] = grouped["SELLPCT"].astype(np.float32)
    out["analyst_hold_pct"] = grouped["HOLDPCT"].astype(np.float32)
    out["analyst_buy_minus_sell"] = (grouped["BUYPCT"] - grouped["SELLPCT"]).astype(np.float32)
    out["analyst_revision_pressure"] = _safe_divide(grouped["NUMUP"] - grouped["NUMDOWN"], grouped["NUMREC"])
    by_gvkey = out.groupby("gvkey", sort=False)
    out["analyst_rec_score_chg_3m"] = by_gvkey["analyst_rec_score"].diff(3).astype(np.float32)
    out["analyst_buy_minus_sell_chg_3m"] = by_gvkey["analyst_buy_minus_sell"].diff(3).astype(np.float32)
    out["analyst_log_num_rec_chg_3m"] = by_gvkey["analyst_log_num_rec"].diff(3).astype(np.float32)

    out = out.dropna(subset=["gvkey", "known_date", "usable_date"])
    out = out.sort_values(["gvkey", "usable_date", "known_date"]).drop_duplicates(["gvkey", "usable_date"], keep="last")
    for col in RECOMMENDATION_FEATURE_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache, index=False)
    return out


def _ibes_ticker_bridge() -> pd.DataFrame:
    """The persisted IBES ticker -> gvkey crosswalk.

    Built once by ``scripts/build_ibes_bridge.py`` from the identifier columns
    of the IBES recommendations file (the only delivered IBES file that pairs
    the IBES ticker with a CUSIP). Consuming the small parquet here means the
    SUE path never loads the full recommendations file at runtime; the
    disambiguation applied on top (``_stable_unique_map``) is unchanged, so
    the resulting SUE mapping is identical -- asserted at build time by the
    script.
    """
    path = AUX_IBES_BRIDGE_FILE
    if path is None or not path.exists():
        raise FileNotFoundError(
            f"IBES ticker bridge not found: {path}. Build it once with "
            "'python scripts/build_ibes_bridge.py' (requires the IBES "
            "recommendations file configured as paths.aux_recommendations_file)."
        )
    bridge = pd.read_parquet(path)
    required = {"ibes_ticker", "oftic", "cusip8", "gvkey"}
    missing = required.difference(bridge.columns)
    if missing:
        raise ValueError(f"IBES ticker bridge {path} is missing columns {sorted(missing)}")
    bridge["gvkey"] = pd.to_numeric(bridge["gvkey"], errors="coerce").astype("Int64")
    for col in ("ibes_ticker", "oftic", "cusip8"):
        bridge[col] = bridge[col].astype("string")
    return bridge.dropna(subset=["ibes_ticker", "gvkey"])


def _map_sue(path: Path, ibes_bridge: pd.DataFrame) -> pd.DataFrame:
    # The bridge content is part of the mapping's identity: a rebuilt crosswalk
    # must invalidate this cache, so its token joins the SUE file's. The schema
    # tag pins the emitted column set.
    bridge_token = _cache_token(AUX_IBES_BRIDGE_FILE, 0) if AUX_IBES_BRIDGE_FILE.exists() else "nobridge"
    cache = CACHE_DIR / "auxiliary" / f"sue_mapped_{_cache_token(path, 0, bridge_token + '|sue-v2')}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    log.info("loading analyst SUE data from %s", path)
    sue = _read_selected_csv(path, SUE_SOURCE_COLS)
    _to_date(sue, ["anndats"])
    _to_numeric(sue, ["actual", "surpmean", "suescore"])
    sue["ibes_ticker"] = _clean_text(sue["TICKER"])
    sue["oftic"] = _clean_upper(sue["OFTIC"])

    ibes_oftic_bridge = _stable_unique_map(ibes_bridge, ["ibes_ticker", "oftic"], ["gvkey", "cusip8"])
    mapped = sue.merge(ibes_oftic_bridge, on=["ibes_ticker", "oftic"], how="left")

    missing = mapped["gvkey"].isna()
    if missing.any():
        ibes_only_bridge = _stable_unique_map(ibes_bridge, ["ibes_ticker"], ["gvkey", "cusip8"])
        fallback = sue.loc[missing].merge(ibes_only_bridge, on="ibes_ticker", how="left")
        for col in ["gvkey", "cusip8"]:
            if col in fallback.columns:
                mapped.loc[missing, col] = fallback[col].to_numpy()

    missing = mapped["gvkey"].isna()
    if missing.any():
        bridge = _identifier_bridge()
        ticker_bridge = _stable_unique_map(bridge.dropna(subset=["ticker", "gvkey"]), ["ticker"], ["gvkey", "cusip8"])
        ticker_bridge = ticker_bridge.rename(columns={"ticker": "oftic"})
        fallback = sue.loc[missing].merge(ticker_bridge, on="oftic", how="left")
        for col in ["gvkey", "cusip8"]:
            if col in fallback.columns:
                mapped.loc[missing, col] = fallback[col].to_numpy()

    mapped["gvkey"] = pd.to_numeric(mapped["gvkey"], errors="coerce").astype("Int64")
    cache.parent.mkdir(parents=True, exist_ok=True)
    mapped.to_parquet(cache, index=False)
    return mapped


def _sue_observations(
    path: Path,
    trading_days: pd.DatetimeIndex,
    lag_bdays: int,
    ibes_bridge: pd.DataFrame,
) -> pd.DataFrame:
    bridge_token = _cache_token(AUX_IBES_BRIDGE_FILE, 0) if AUX_IBES_BRIDGE_FILE.exists() else "nobridge"
    # sue-v4: analyst_sue_surprise_to_estimate is scaled by |consensus|, so the
    # sign of the surprise never depends on the sign of the estimate.
    cache = CACHE_DIR / "auxiliary" / f"sue_observations_{_cache_token(path, lag_bdays, _calendar_token(trading_days) + '|' + bridge_token + '|sue-v4')}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    frame = _map_sue(path, ibes_bridge)
    if "MEASURE" in frame.columns:
        frame = frame.loc[_clean_upper(frame["MEASURE"]).eq("EPS")].copy()
    # Pin the fiscal periodicity. The delivered file is 100% annual, so the
    # "_4y" rolling windows span four ANNUAL announcements -- which is what
    # the names now say. Filtering here keeps that semantic stable: a future
    # re-pull containing QTR rows would otherwise silently change what every
    # rolling feature measures.
    if "FISCALP" in frame.columns:
        fiscalp = _clean_upper(frame["FISCALP"])
        n_qtr = int(fiscalp.eq("QTR").sum())
        if n_qtr:
            log.info("SUE: dropping %d QTR rows; features are pinned to ANN periodicity", n_qtr)
        frame = frame.loc[fiscalp.eq("ANN")].copy()
    frame = frame.dropna(subset=["gvkey", "anndats"]).copy()
    if frame.empty:
        return pd.DataFrame(columns=["gvkey", "known_date", "usable_date"] + SUE_FEATURE_COLS)

    frame["known_date"] = pd.to_datetime(frame["anndats"], errors="coerce")
    for col in ["actual", "surpmean", "suescore"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(np.float32)
    frame["analyst_sue_score"] = frame["suescore"]
    frame["analyst_sue_abs_score"] = frame["suescore"].abs().astype(np.float32)
    # Scaled by the MAGNITUDE of the consensus, not the signed value. Dividing
    # by a signed estimate inverts the feature for every loss-making firm: a
    # consensus of -1.00 against an actual of -0.50 is a 50-cent BEAT, but the
    # signed denominator returns -0.50 and the model reads it as a miss. Firms
    # with negative consensus EPS are not a rare corner -- they concentrate in
    # small caps and in downturns, which is exactly where the short leg is most
    # active -- so the inversion was systematic rather than incidental. The
    # absolute value leaves every positive-consensus observation unchanged.
    frame["analyst_sue_surprise_to_estimate"] = _surprise_to_estimate(
        frame["actual"], frame["surpmean"])

    work = frame.sort_values(["gvkey", "known_date"], kind="mergesort")
    work = work.groupby(["gvkey", "known_date"], as_index=False, sort=False).agg({
        "analyst_sue_score": "mean",
        "analyst_sue_abs_score": "mean",
        "analyst_sue_surprise_to_estimate": "mean",
    })
    work = work.sort_values(["gvkey", "known_date"], kind="mergesort")
    by_gvkey = work.groupby("gvkey", sort=False)
    work["analyst_sue_score_avg_4y"] = by_gvkey["analyst_sue_score"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    work["analyst_sue_score_std_4y"] = by_gvkey["analyst_sue_score"].transform(lambda s: s.rolling(4, min_periods=2).std())
    work["analyst_sue_score_chg_4y"] = by_gvkey["analyst_sue_score"].diff(4)

    out = pd.DataFrame(index=work.index)
    out["gvkey"] = work["gvkey"].astype("Int64")
    out["known_date"] = work["known_date"]
    out["usable_date"] = _next_trading_after(out["known_date"], trading_days, lag_bdays)
    for col in SUE_FEATURE_COLS:
        out[col] = pd.to_numeric(work[col], errors="coerce").astype(np.float32)

    out = out.dropna(subset=["gvkey", "known_date", "usable_date"])
    out = out.sort_values(["gvkey", "usable_date", "known_date"]).drop_duplicates(["gvkey", "usable_date"], keep="last")
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache, index=False)
    return out


def _mfr_observations(path: Path, trading_days: pd.DatetimeIndex, lag_bdays: int) -> pd.DataFrame:
    # mfr-v2: accrual retired, evm inverse keeps the sign (negative multiples
    # land in the bad tail instead of NaN -> median).
    # mfr-v3: fund_gpm (gross margin) replaced by fund_gp_to_assets, the
    # canonical Novy-Marx gross profitability GProf = gross profit / assets.
    # mfr-v4: fund_ebitda_to_ev is left missing where debt_ebitda shows the
    # enterprise value is negative, instead of ranking those firms as the most
    # expensive in the cross-section.
    cache = CACHE_DIR / "auxiliary" / f"mfr_observations_{_cache_token(path, lag_bdays, _calendar_token(trading_days) + '|mfr-v5')}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    log.info("loading MFR auxiliary fundamentals from %s", path)
    frame = _read_selected_csv(path, MFR_SOURCE_COLS)
    _to_date(frame, ["public_date"])
    _to_numeric(frame, [col for col in MFR_SOURCE_COLS if col not in {"gvkey", "permno", "public_date"}])
    frame["gvkey"] = pd.to_numeric(frame["gvkey"], errors="coerce").astype("Int64")
    if "permno" in frame.columns:
        frame["crsp_permno"] = pd.to_numeric(frame["permno"], errors="coerce").astype("Int64")
    else:
        frame["crsp_permno"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")

    out = pd.DataFrame(index=frame.index)
    out["gvkey"] = frame["gvkey"]
    out["known_date"] = frame["public_date"]
    out["usable_date"] = _next_trading_after(out["known_date"], trading_days, lag_bdays)
    out["crsp_permno"] = frame["crsp_permno"]
    out["fund_bm"] = frame.get("bm", np.nan)
    out["fund_ep_exi"] = _safe_inverse(frame["pe_exi"]) if "pe_exi" in frame.columns else np.nan
    out["fund_ep_inc"] = _safe_inverse(frame["pe_inc"]) if "pe_inc" in frame.columns else np.nan
    out["fund_cf_to_price"] = _safe_inverse(frame["pcf"]) if "pcf" in frame.columns else np.nan
    # Signed inverse: a negative EV/EBITDA multiple becomes a negative yield and
    # ranks in the bad tail, exactly like a negative P/E does for fund_ep_*.
    #
    # But the sign of `evm` alone does not identify WHY it is negative. Since
    # evm = EV/EBITDA, a negative multiple is either a distressed firm
    # (EV > 0, EBITDA < 0) or a firm whose net cash exceeds its market value
    # (EV < 0, EBITDA > 0) -- the opposite economic case, and one of the
    # cheapest positions available. A signed inverse alone puts both at the
    # expensive extreme. The ratio also has a pole at EV = 0: EBITDA/EV is not
    # on a common scale
    # either side of it, so there is no value that places a negative-EV firm
    # correctly against a positive-EV one.
    #
    # `debt_ebitda` resolves the ambiguity (total debt is non-negative, so its
    # sign is EBITDA's), and where it shows EV < 0 the yield is left missing
    # for the per-date median fill to centre, rather than asserting a sign the
    # ratio cannot support. Measured on the vendor file: 69.65% of observations
    # are ordinary (EV > 0, EBITDA > 0), 18.74% distressed and correctly kept in
    # the bad tail, and 0.04% carry a negative enterprise value, 353 of them
    # profitable. The 11.6%
    # whose EBITDA sign is not determinable (no debt reported) keep the signed
    # inverse, which is right for the overwhelmingly more likely case.
    out["fund_ebitda_to_ev"] = (
        _enterprise_value_yield(frame["evm"], frame.get("debt_ebitda"), frame.get("opmbd"))
        if "evm" in frame.columns else np.nan
    )
    out["fund_roa"] = frame.get("roa", np.nan)
    out["fund_roe"] = frame.get("roe", np.nan)
    # Canonical gross profitability of Novy-Marx (2013): gross profit over
    # total ASSETS (the vendor's GProf field), not over sales as a gross margin
    # would be -- the denominator is the load-bearing choice.
    out["fund_gp_to_assets"] = frame.get("GProf", np.nan)
    out["fund_asset_turnover"] = frame.get("at_turn", np.nan)
    out["fund_debt_to_equity"] = frame.get("de_ratio", np.nan)
    out["known_date_source"] = "public_date"

    out = out.dropna(subset=["gvkey", "known_date", "usable_date"])
    out = out.sort_values(["gvkey", "usable_date", "known_date"]).drop_duplicates(["gvkey", "usable_date"], keep="last")
    for col in MFR_FEATURE_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache, index=False)
    return out


def _quarterly_from_ytd(
    values: pd.Series,
    group_keys: list[pd.Series],
    fqtr: pd.Series | None = None,
) -> pd.Series:
    """De-cumulate a year-to-date flow into a single-quarter flow.

    Compustat delivers ``CAPXY``/``OANCFY`` cumulated from the start of the
    fiscal year, so quarter q is recovered by differencing against q-1 inside
    the same ``(gvkey, fyearq)`` group. Two conditions have to hold for that
    difference to mean anything, and without ``fqtr`` neither can be checked:

    * the row must be Q1, whose year-to-date value already IS one quarter, or
    * the preceding row must be the immediately preceding quarter.

    Neither is rare enough to ignore. On this file 0.64% of rows begin their
    group at Q2, Q3 or Q4, where the year-to-date value is a two-, three- or
    four-quarter total that would be booked as a single quarter, overstated two-
    to fourfold; a further 0.17% carry a non-consecutive step, including
    repeated quarters that difference to roughly zero and fiscal-year changes
    that step backwards. Both feed ``fund_capex_to_assets`` and
    ``fund_stmt_accruals``.

    Rows that satisfy neither condition are returned MISSING rather than
    guessed: the quarterly flow is genuinely unrecoverable there, and the
    cross-sectional median fill downstream is the honest treatment.
    """
    grouped = values.groupby(group_keys, sort=False)
    prev = grouped.shift(1)
    if fqtr is None:
        return values.where(prev.isna(), values - prev)

    q = pd.to_numeric(fqtr, errors="coerce")
    prev_q = q.groupby(group_keys, sort=False).shift(1)

    out = pd.Series(np.nan, index=values.index, dtype="float64")
    consecutive = prev.notna() & prev_q.notna() & q.sub(prev_q).eq(1)
    out = out.mask(consecutive, values - prev)
    # Q1 last: its year-to-date value is already a single quarter, whatever
    # precedes it in the frame.
    out = out.mask(q.eq(1), values)
    return out


def _statement_known_date(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    # Quarterly statements: trust rdq/pdateq/fdateq only on-or-after the fiscal
    # period end; otherwise charge a conservative lag (120 bdays for Q4 annual
    # filings, 90 otherwise) from datadate before the row is treated as known.
    return _conservative_known_date(
        frame,
        datadate_col="datadate",
        candidate_cols=("rdq", "pdateq", "fdateq"),
        default_lag_days=90,
        q4_lag_days=120,
        fqtr_col="fqtr",
    )


def _fundamental_observations(path: Path, trading_days: pd.DatetimeIndex, lag_bdays: int) -> pd.DataFrame:
    # The `stmt-v2` tag versions the TRANSFORM, and it has to be bumped by hand
    # whenever `_quarterly_from_ytd` changes. This cache is keyed on its INPUTS
    # -- source file, lag, trading calendar -- none of which move when the
    # transform is edited, so without a code token the parquet outlives the code
    # that built it. The outer feature cache does hash auxiliary_data.py and
    # would rebuild, but the rebuild reads these observations straight back out
    # of here, so an un-bumped tag silences the change in the one place it
    # matters.
    cache = CACHE_DIR / "auxiliary" / f"compustat_statement_observations_{_cache_token(path, lag_bdays, _calendar_token(trading_days) + '|stmt-v2')}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    log.info("loading Compustat statement auxiliary fundamentals from %s", path)
    frame = _read_selected_csv(path, FUNDAMENTAL_SOURCE_COLS)
    _to_date(frame, ["datadate", "rdq", "fdateq", "pdateq"])
    _to_numeric(frame, [col for col in FUNDAMENTAL_SOURCE_COLS if col not in {"gvkey", "datadate", "rdq", "fdateq", "pdateq"}])
    frame["gvkey"] = pd.to_numeric(frame["gvkey"], errors="coerce").astype("Int64")
    frame = frame.dropna(subset=["gvkey", "datadate"]).sort_values(["gvkey", "datadate"])

    atq = frame["ATQ"] if "ATQ" in frame.columns else pd.Series(np.nan, index=frame.index)
    atq_lag1 = atq.groupby(frame["gvkey"], sort=False).shift(1)
    atq_lag4 = atq.groupby(frame["gvkey"], sort=False).shift(4)

    # The fiscal-year key groups the year-to-date cumulation; the fiscal-quarter
    # number is what says whether a difference inside that group is meaningful.
    _ytd_group = [frame["gvkey"], frame.get("fyearq", frame["datadate"].dt.year)]
    _fqtr = frame.get("fqtr")
    if _fqtr is None:
        log.warning("fundamentals carry no fqtr: year-to-date de-cumulation "
                    "cannot verify the quarter sequence and will keep the old "
                    "unguarded behaviour")

    if "CAPXQ" in frame.columns:
        capex_q = frame["CAPXQ"]
    elif "CAPXY" in frame.columns:
        capex_q = _quarterly_from_ytd(frame["CAPXY"], _ytd_group, _fqtr)
    else:
        capex_q = pd.Series(np.nan, index=frame.index)

    if "OANCFQ" in frame.columns:
        operating_cash_flow_q = frame["OANCFQ"]
    elif "OANCFY" in frame.columns:
        operating_cash_flow_q = _quarterly_from_ytd(frame["OANCFY"], _ytd_group, _fqtr)
    else:
        operating_cash_flow_q = pd.Series(np.nan, index=frame.index)

    dlttq = frame["DLTTQ"] if "DLTTQ" in frame.columns else pd.Series(np.nan, index=frame.index)
    dlcq = frame["DLCQ"] if "DLCQ" in frame.columns else pd.Series(np.nan, index=frame.index)
    debt = dlttq.add(dlcq, fill_value=0.0).where(dlttq.notna() | dlcq.notna())
    ceqq = frame["CEQQ"] if "CEQQ" in frame.columns else pd.Series(np.nan, index=frame.index)
    ibq = frame["IBQ"] if "IBQ" in frame.columns else pd.Series(np.nan, index=frame.index)

    known_date, known_date_source = _statement_known_date(frame)
    out = pd.DataFrame(index=frame.index)
    out["gvkey"] = frame["gvkey"]
    out["period_date"] = frame["datadate"]
    out["known_date"] = known_date
    out["known_date_source"] = known_date_source
    out["usable_date"] = _next_trading_after(out["known_date"], trading_days, lag_bdays)
    out["fund_asset_growth_yoy"] = _safe_divide(atq, atq_lag4) - 1.0
    out["fund_capex_to_assets"] = _safe_divide(capex_q, atq_lag1)
    out["fund_stmt_accruals"] = _safe_divide(ibq - operating_cash_flow_q, atq_lag1)
    out["fund_stmt_debt_to_equity"] = _safe_divide(debt, ceqq)

    out = out.dropna(subset=["gvkey", "period_date", "known_date", "usable_date"])
    out = out.sort_values(["gvkey", "usable_date", "period_date"]).drop_duplicates(["gvkey", "usable_date"], keep="last")
    for col in STATEMENT_FEATURE_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache, index=False)
    return out


def _selected_frame(index: pd.MultiIndex) -> pd.DataFrame:
    """Panel index as a frame keyed on `panel_id`.

    The panel's identifier level is always called `permno`, but it holds a gvkey
    under the Compustat path and a CRSP PERMNO under the CRSP path. Renaming to
    `panel_id` here keeps that ambiguity in one place.
    """
    selected = index.to_frame(index=False).rename(columns={"permno": "panel_id"})
    selected["rebalance_date"] = pd.to_datetime(selected["rebalance_date"], errors="coerce")
    selected["panel_id"] = pd.to_numeric(selected["panel_id"], errors="coerce").astype("Int64")
    selected["__row_order"] = np.arange(len(selected), dtype=np.int64)
    return selected


def _merge_asof_selected(
    selected: pd.DataFrame,
    observations: pd.DataFrame,
    feature_cols: list[str],
    stale_days: int,
) -> pd.DataFrame:
    base_cols = ["gvkey", "usable_date", "known_date"] + feature_cols
    obs = observations.loc[:, [col for col in base_cols if col in observations.columns]].dropna(subset=["gvkey", "usable_date"])
    if obs.empty:
        out = selected.loc[:, ["rebalance_date", "panel_id", "__row_order"]].copy()
        for col in feature_cols:
            out[col] = np.nan
        return out

    # Single choke point for the identifier swap. Observations arrive keyed on
    # gvkey from the auxiliary files; `panel_id` is gvkey under the Compustat
    # panel and the as-of resolved PERMNO under the CRSP panel. Resolving on
    # `usable_date` -- the date the observation first becomes usable -- keeps the
    # link point-in-time.
    obs = _attach_panel_id(obs, "usable_date")
    if obs.empty:
        out = selected.loc[:, ["rebalance_date", "panel_id", "__row_order"]].copy()
        for col in feature_cols:
            out[col] = np.nan
        return out

    left = selected.dropna(subset=["rebalance_date", "panel_id"]).copy()
    left["panel_id"] = left["panel_id"].astype(np.int64)
    left["rebalance_date"] = pd.to_datetime(left["rebalance_date"], errors="coerce").astype("datetime64[ns]")
    obs = obs.copy()
    obs["panel_id"] = obs["panel_id"].astype(np.int64)
    obs["usable_date"] = pd.to_datetime(obs["usable_date"], errors="coerce").astype("datetime64[ns]")
    if "known_date" in obs.columns:
        obs["known_date"] = pd.to_datetime(obs["known_date"], errors="coerce").astype("datetime64[ns]")
    # A gvkey change can map two gvkeys onto one PERMNO. Keep the most recently
    # usable observation per (panel_id, usable_date) so the as-of join stays 1:1.
    obs = obs.sort_values(["panel_id", "usable_date"], kind="mergesort")
    obs = obs.drop_duplicates(["panel_id", "usable_date"], keep="last")
    left = left.sort_values(["rebalance_date", "panel_id"], kind="mergesort")
    obs = obs.sort_values(["usable_date", "panel_id"], kind="mergesort")
    merged = pd.merge_asof(
        left,
        obs,
        by="panel_id",
        left_on="rebalance_date",
        right_on="usable_date",
        direction="backward",
    )
    # The observation age is computed here solely to enforce the staleness
    # gate. It is not emitted as a feature.
    age = (merged["rebalance_date"] - merged["known_date"]).dt.days.astype(np.float32)
    fresh = merged["known_date"].notna() & age.ge(0.0) & age.le(float(stale_days))
    for col in feature_cols:
        if col in merged.columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").where(fresh).astype(np.float32)
        else:
            merged[col] = np.nan
    return merged.loc[:, ["rebalance_date", "panel_id", "__row_order", *feature_cols]]


def build_auxiliary_fundamental_features(panel: pd.DataFrame, selected_index: pd.MultiIndex) -> pd.DataFrame:
    """Return point-in-time auxiliary features indexed like `selected_index`.

    Only observations whose `usable_date` is on or before the rebalance date are
    eligible. Statement rows without report/publication dates receive a
    conservative lag from fiscal period-end before they can be used.
    """
    if selected_index.empty:
        return pd.DataFrame(index=selected_index)

    trading_days = pd.DatetimeIndex(np.sort(pd.to_datetime(panel["date"].unique())))
    lag_bdays = int(getattr(FCFG, "aux_publication_lag_bdays", 1))
    selected = _selected_frame(selected_index)
    parts: list[pd.DataFrame] = []

    sources = {str(src).strip().lower() for src in getattr(FCFG, "aux_fundamental_sources", ("mfr", "compustat"))}
    if "mfr" in sources:
        mfr_path = _configured_path(AUX_RATIOS_FILE, "monthly financial ratios")
        mfr = _mfr_observations(mfr_path, trading_days, lag_bdays)
        parts.append(_merge_asof_selected(
            selected,
            mfr,
            MFR_FEATURE_COLS,
            int(getattr(FCFG, "aux_mfr_stale_days", 120)),
        ))

    if "compustat" in sources or "fundamentals" in sources:
        stmt_path = _configured_path(AUX_FUNDAMENTALS_FILE, "Compustat quarterly fundamentals")
        stmt = _fundamental_observations(stmt_path, trading_days, lag_bdays)
        parts.append(_merge_asof_selected(
            selected,
            stmt,
            STATEMENT_FEATURE_COLS,
            int(getattr(FCFG, "aux_stmt_stale_days", 548)),
        ))

    if not parts:
        return pd.DataFrame(index=selected_index)

    out = selected.loc[:, ["__row_order"]].copy()
    for part in parts:
        out = out.merge(part.drop(columns=["rebalance_date", "panel_id"]), on="__row_order", how="left")
    out = out.sort_values("__row_order", kind="mergesort").drop(columns="__row_order")
    out.index = selected_index

    for col in AUX_FEATURE_COLS:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    return out.loc[:, AUX_FEATURE_COLS]


def build_auxiliary_analyst_features(panel: pd.DataFrame, selected_index: pd.MultiIndex) -> pd.DataFrame:
    """Return point-in-time analyst recommendation and SUE features.

    The merge is strictly backward-looking: recommendation STATPERS and SUE
    announcement dates are shifted to the next available trading day plus the
    configured publication lag before they can be matched to a rebalance date.
    """
    if selected_index.empty:
        return pd.DataFrame(index=selected_index)

    trading_days = pd.DatetimeIndex(np.sort(pd.to_datetime(panel["date"].unique())))
    lag_bdays = int(getattr(FCFG, "aux_publication_lag_bdays", 1))
    selected = _selected_frame(selected_index)
    parts: list[pd.DataFrame] = []

    sources = _configured_analyst_sources()
    requested_feature_cols = _configured_analyst_feature_cols(sources)

    if "recommendations" in sources or "recommendation" in sources or "rec" in sources:
        # Recommendation FEATURES genuinely need the full file; the SUE path
        # below does not -- it consumes the persisted crosswalk instead.
        rec_path = _configured_path(AUX_RECOMMENDATIONS_FILE, "analyst recommendations")
        recommendations_mapped = _mapped_recommendations(rec_path)
        rec = _recommendation_observations(rec_path, trading_days, lag_bdays, recommendations_mapped)
        parts.append(_merge_asof_selected(
            selected,
            rec,
            RECOMMENDATION_FEATURE_COLS,
            int(getattr(FCFG, "aux_recommendation_stale_days", 93)),
        ))

    if "sue" in sources:
        sue_path = _configured_path(AUX_SUE_FILE, "analyst SUE")
        sue = _sue_observations(sue_path, trading_days, lag_bdays, _ibes_ticker_bridge())
        parts.append(_merge_asof_selected(
            selected,
            sue,
            SUE_FEATURE_COLS,
            int(getattr(FCFG, "aux_sue_stale_days", 548)),
        ))

    if not parts:
        return pd.DataFrame(index=selected_index)

    out = selected.loc[:, ["__row_order"]].copy()
    for part in parts:
        out = out.merge(part.drop(columns=["rebalance_date", "panel_id"]), on="__row_order", how="left")
    out = out.sort_values("__row_order", kind="mergesort").drop(columns="__row_order")
    out.index = selected_index

    for col in requested_feature_cols:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    return out.loc[:, requested_feature_cols]

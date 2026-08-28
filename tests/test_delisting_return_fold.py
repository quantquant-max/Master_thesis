"""Regression tests for the DelRet fold in src/data_loader.py::_read_clean_crsp.

CRSP does NOT put the delisting payment inside ``DlyRet``. It supplies it as a
separate ``DelRet`` field, measured from the security's LAST TRADING CLOSE, and
the loader compounds it into ``ret`` on the row flagged by ``del_flg``. Before
that fold existed the payment was loaded, masked, stored and never read, so a
security that left the panel silently forfeited its terminal value.

Two facts pinned here, both verified against the vendor file:

* ``DelRet`` is measured from the last close, so it COMPOUNDS onto that day's
  return rather than replacing it. Activision Blizzard's final close of 94.42
  times (1 + 0.006143) is 95.00, exactly Microsoft's cash consideration;
  Precision Castparts' 234.95 times (1 + 0.000213) is 235.00, exactly
  Berkshire's.
* The delisting date is the security's LAST row in the file -- zero rows follow
  ``DelistingDt`` for any of the 21,363 delisted securities -- so ``del_flg``
  marks exactly one row per delisted name and a fold there cannot leak forward.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import data_loader as dl
from src import labels as labels_mod


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
def _crsp_rows(n_days: int = 6, permno: int = 10001, **overrides) -> pd.DataFrame:
    """A minimal CRSP CIZ row group carrying every column `_CRSP_COLS` requests."""
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    base = {
        "PERMNO": permno,
        "DlyCalDt": dates,
        "DlyPrc": np.full(n_days, 100.0),
        "DlyOpen": np.full(n_days, 100.0),
        "DlyClose": np.full(n_days, 100.0),
        "DlyLow": np.full(n_days, 99.0),
        "DlyHigh": np.full(n_days, 101.0),
        "DlyBid": np.full(n_days, 99.9),
        "DlyAsk": np.full(n_days, 100.1),
        "DlyRet": np.zeros(n_days),
        "DlyRetx": np.zeros(n_days),
        "DlyCap": np.full(n_days, 1e9),
        "DlyPrcVol": np.full(n_days, 5e7),
        "DlyVol": np.full(n_days, 5e5),
        "DlyFacPrc": np.ones(n_days),
        "DlyPrcFlg": "TR",
        "ShrOut": np.full(n_days, 1e7),
        "SecurityBegDt": "2010-01-04",
        "SecurityType": "EQTY",
        "SecuritySubType": "COM",
        "ShareType": "NS",
        "IssuerType": "CORP",
        "USIncFlg": "Y",
        "PrimaryExch": "N",
        "SICCD": 3711,
        "ICBIndustry": "TECH",
        "NAICS": 336111,
        "DelistingDt": pd.NaT,
        "DelRet": np.nan,
        "DelReasonType": "",
        "DelActionType": "",
        "CUSIP": "03783310",
        "Ticker": "TEST",
    }
    base.update(overrides)
    return pd.DataFrame(base)


def _delisted_rows(n_days: int = 6, *, dly_ret: float, del_ret: float,
                   permno: int = 10001, **overrides) -> pd.DataFrame:
    """Rows whose LAST day is the delisting date, as the vendor file always has it."""
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    rets = np.full(n_days, 0.0)
    rets[-1] = dly_ret
    return _crsp_rows(
        n_days=n_days,
        permno=permno,
        DlyRet=rets,
        DelistingDt=pd.Series([dates[-1]] * n_days),
        DelRet=np.full(n_days, del_ret),
        DelReasonType="BKPY",
        DelActionType="GDR",
        **overrides,
    )


def _read_via_parquet(frame: pd.DataFrame, tmp_path: Path) -> pd.DataFrame:
    """Round-trip a batch through `_read_clean_crsp`, which is where the fold lives."""
    path = tmp_path / "crsp.parquet"
    frame.to_parquet(path, index=False)
    return dl._read_clean_crsp(path)


# --------------------------------------------------------------------------
# The fold itself
# --------------------------------------------------------------------------
def test_delret_is_compounded_onto_the_delisting_day_return(tmp_path):
    """ret[T] == (1 + DlyRet[T]) * (1 + DelRet) - 1, and no other row moves."""
    out = _read_via_parquet(_delisted_rows(dly_ret=-0.10, del_ret=-0.60), tmp_path)
    out = out.sort_values("date").reset_index(drop=True)

    expected = (1.0 - 0.10) * (1.0 - 0.60) - 1.0
    assert out["ret"].iloc[-1] == pytest.approx(expected)
    # It compounds; it does not replace. Both single-leg readings must be wrong.
    assert out["ret"].iloc[-1] != pytest.approx(-0.60)
    assert out["ret"].iloc[-1] != pytest.approx(-0.10)
    assert out["ret"].iloc[:-1].eq(0.0).all(), "only the delisting row may change"


def test_fold_is_gated_on_the_delisting_flag(tmp_path):
    """DelRet is joined onto every row of a delisted name; only del_flg's row folds."""
    out = _read_via_parquet(_delisted_rows(dly_ret=0.0, del_ret=-0.50), tmp_path)
    assert int(out["del_flg"].sum()) == 1
    assert int(out["ret"].ne(0.0).sum()) == 1
    assert int(out["del_ret"].notna().sum()) == 1
    assert out.loc[out["del_flg"], "ret"].iloc[0] == pytest.approx(-0.50)


def test_del_ret_column_survives_unmodified_for_audit(tmp_path):
    """The raw measured quantity stays readable after being folded into `ret`."""
    out = _read_via_parquet(_delisted_rows(dly_ret=0.20, del_ret=-0.35), tmp_path)
    assert out.loc[out["del_flg"], "del_ret"].iloc[0] == pytest.approx(-0.35)


def test_survivor_is_untouched(tmp_path):
    """A security that never delists must not acquire a terminal adjustment."""
    out = _read_via_parquet(_crsp_rows(DlyRet=np.full(6, 0.01)), tmp_path)
    assert out["ret"].eq(0.01).all()
    assert not out["del_flg"].any()
    assert out["del_ret"].isna().all()


def test_missing_delret_leaves_the_return_alone(tmp_path):
    """5.3% of delisting events carry no DelRet; nothing is imputed for them."""
    dates = pd.bdate_range("2020-01-02", periods=6)
    frame = _crsp_rows(
        DlyRet=np.full(6, -0.04),
        DelistingDt=pd.Series([dates[-1]] * 6),
        DelRet=np.full(6, np.nan),
        DelReasonType="BKPY",
    )
    out = _read_via_parquet(frame, tmp_path)
    assert out["ret"].eq(-0.04).all()
    assert out["del_ret"].isna().all()


def test_missing_daily_return_still_earns_the_delisting_payment(tmp_path):
    """A NaN DlyRet on the delisting row is treated as 0.0, not as a lost payment."""
    dates = pd.bdate_range("2020-01-02", periods=6)
    rets = np.zeros(6)
    rets[-1] = np.nan
    frame = _crsp_rows(
        DlyRet=rets,
        DelistingDt=pd.Series([dates[-1]] * 6),
        DelRet=np.full(6, -0.45),
        DelReasonType="BKPY",
    )
    out = _read_via_parquet(frame, tmp_path).sort_values("date")
    assert out["ret"].iloc[-1] == pytest.approx(-0.45)


def test_fold_is_per_security(tmp_path):
    """Two securities delisting on the same date must not cross-contaminate."""
    a = _delisted_rows(dly_ret=0.10, del_ret=-0.50, permno=10001)
    b = _crsp_rows(permno=10002, DlyRet=np.full(6, 0.02))
    out = _read_via_parquet(pd.concat([a, b], ignore_index=True), tmp_path)
    got_a = out.loc[out["permno"] == 10001].sort_values("date")["ret"]
    got_b = out.loc[out["permno"] == 10002]["ret"]
    assert got_a.iloc[-1] == pytest.approx((1.10 * 0.50) - 1.0)
    assert got_b.eq(0.02).all()


# --------------------------------------------------------------------------
# The identity the label and the backtest both rely on
# --------------------------------------------------------------------------
def test_adj_price_carries_the_delisting_payment(tmp_path):
    """adj_price[last]/adj_price[0] - 1 must equal the full realized total return."""
    out = _read_via_parquet(
        _delisted_rows(n_days=5, dly_ret=-0.20, del_ret=-0.60), tmp_path
    ).sort_values("date")
    realized = float(out["adj_price"].iloc[-1]) / float(out["adj_price"].iloc[0]) - 1.0
    assert realized == pytest.approx((1.0 - 0.20) * (1.0 - 0.60) - 1.0, rel=1e-6)


def test_total_wipeout_drives_the_index_to_zero(tmp_path):
    """DelRet of -1.0 (154 such events in the file) must terminate the index at 0."""
    out = _read_via_parquet(
        _delisted_rows(dly_ret=0.0, del_ret=-1.0), tmp_path
    ).sort_values("date")
    assert out["ret"].iloc[-1] == pytest.approx(-1.0)
    assert float(out["adj_price"].iloc[-1]) == pytest.approx(0.0)


def test_forward_return_includes_the_delisting_payment(tmp_path):
    """End to end: the label of a name that delists mid-window carries the payment.

    This is the regression that matters. Under the old loader the label was the
    partial price path only, so WorldCom's last 21-day label was a GAIN.

    The delisting must fall strictly INSIDE the holding window, so a survivor
    carries the trading calendar past the horizon while the delisting name stops
    at day 20 of a 21-day window opened at day 0.
    """
    survivor = _crsp_rows(n_days=40, permno=10002, DlyRet=np.zeros(40))
    dying = _delisted_rows(n_days=21, dly_ret=0.0, del_ret=-0.60, permno=10001)
    panel = _read_via_parquet(pd.concat([survivor, dying], ignore_index=True), tmp_path)

    trading_days = pd.DatetimeIndex(np.sort(panel["date"].unique()))
    tau = trading_days[0]
    fwd = labels_mod.forward_returns(
        panel,
        pd.DatetimeIndex([tau, trading_days[21]]),
        execution_lag_days=0,
        return_convention="close_to_close",
    )
    got = fwd["fwd_ret"].droplevel("rebalance_date")
    assert 10001 in got.index, "a delisting name must keep a label, not be dropped"
    assert float(got.loc[10001]) == pytest.approx(-0.60)
    assert float(got.loc[10002]) == pytest.approx(0.0)


# --------------------------------------------------------------------------
# Real-data pins. Skipped until the panel cache is rebuilt under v5.
# --------------------------------------------------------------------------
_CACHE_DIR = Path(__file__).resolve().parents[1] / "outputs" / "cache"
_PANEL_CACHE = _CACHE_DIR / "panel.parquet"
_PANEL_META = _CACHE_DIR / "panel_meta.json"


def _panel_cache_is_folded() -> bool:
    """True only once the panel has been rebuilt under the DelRet-folding version.

    A v4 cache holds the pre-fold returns, so these pins would fail against it
    for the right reason. Skip rather than fail until the rebuild has run.
    """
    import json

    if not (_PANEL_CACHE.exists() and _PANEL_META.exists()):
        return False
    try:
        meta = json.loads(_PANEL_META.read_text(encoding="utf-8"))
    except Exception:
        return False
    return int(meta.get("panel_cache_version", 0)) >= 5

# (permno, name, all-cash consideration per share)
_CASH_DEALS = [
    (79678, "Activision Blizzard / Microsoft", 95.00),
    (63830, "Precision Castparts / Berkshire", 235.00),
]


def _panel_slice(permnos: set[int]) -> pd.DataFrame:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(_PANEL_CACHE)
    cols = ["date", "permno", "price", "ret", "adj_price", "del_flg", "del_ret"]
    parts = []
    for g in range(pf.metadata.num_row_groups):
        ch = pf.read_row_group(g, columns=cols).to_pandas()
        hit = ch[ch["permno"].isin(permnos)]
        if len(hit):
            parts.append(hit)
    return pd.concat(parts).sort_values(["permno", "date"]) if parts else pd.DataFrame(columns=cols)


@pytest.mark.skipif(not _panel_cache_is_folded(),
                    reason="panel cache absent or still pre-fold (version < 5)")
@pytest.mark.parametrize("permno,label,consideration", _CASH_DEALS)
def test_cash_deal_terminal_value_matches_the_announced_price(permno, label, consideration):
    """The folded return must reprice the last close to the actual cash paid.

    Slow: scans the panel cache row group by row group.
    """
    sl = _panel_slice({permno})
    if sl.empty:
        pytest.skip(f"{label} not in the panel")
    last, prev = sl.iloc[-1], sl.iloc[-2]
    assert bool(last["del_flg"]), f"{label}: last row must be the delisting row"

    # `price` is the untouched last traded close; `del_ret` the measured payment.
    # Their product must be the price the acquirer actually paid.
    implied = float(last["price"]) * (1.0 + float(last["del_ret"]))
    assert implied == pytest.approx(consideration, abs=0.01), label

    # The fold happened: unwinding DelRet from the stored `ret` must recover the
    # ordinary close-to-close move. Tolerance covers any same-day distribution,
    # which DlyRet carries but the price ratio does not.
    unwound = (1.0 + float(last["ret"])) / (1.0 + float(last["del_ret"])) - 1.0
    price_move = float(last["price"]) / float(prev["price"]) - 1.0
    assert unwound == pytest.approx(price_move, abs=1e-4), f"{label}: DelRet was not folded in"

    # And the total-return index terminates on the consideration, not the close.
    terminal = float(last["adj_price"]) / float(prev["adj_price"]) - 1.0
    assert terminal == pytest.approx(float(last["ret"]), rel=1e-5), label

# --------------------------------------------------------------------------
# Events with no row on their delisting date
# --------------------------------------------------------------------------
def _no_row_on_delisting_date(del_ret: float, tmp_path: Path, **overrides):
    """A security whose last screened observation PRECEDES its DelistingDt.

    55 of the 12,937 screened events in the vendor file look like this: the
    delisting date carries no row at all, so an exact date match finds nothing.
    """
    dates = pd.bdate_range("2020-01-02", periods=6)
    gone = dates[-1] + pd.Timedelta(days=7)          # no row exists on this date
    frame = _crsp_rows(
        n_days=6,
        DlyRet=np.zeros(6),
        DelistingDt=pd.Series([gone] * 6),
        DelRet=np.full(6, del_ret),
        DelReasonType="BKPY",
        DelActionType="GDR",
        **overrides,
    )
    return _read_via_parquet(frame, tmp_path), dates


def test_delret_survives_when_no_row_falls_on_the_delisting_date(tmp_path):
    """The flag moves to the last observation instead of vanishing with the date.

    Without the repair the security keeps no flagged row, so its measured
    DelRet is dropped and it settles at its last traded close -- optimistic for
    exactly the failure-type names (the 53 affected events average -14.3% and
    reach -83.9%).
    """
    out, dates = _no_row_on_delisting_date(-0.62, tmp_path)
    out = out.sort_values("date").reset_index(drop=True)

    assert int(out["del_flg"].sum()) == 1, "the event must keep exactly one flagged row"
    assert out.loc[out["del_flg"], "date"].iloc[0] == dates[-1], (
        "the payment accrues to the holder at the last trading close"
    )
    assert out["ret"].iloc[-1] == pytest.approx(-0.62)
    assert out["ret"].iloc[:-1].eq(0.0).all(), "only the last row may change"
    assert out.loc[out["del_flg"], "del_ret"].iloc[0] == pytest.approx(-0.62)


def test_repair_does_not_fire_when_the_delisting_row_exists(tmp_path):
    """The ordinary case is untouched: no second row is ever flagged."""
    out = _read_via_parquet(_delisted_rows(dly_ret=0.0, del_ret=-0.50), tmp_path)
    assert int(out["del_flg"].sum()) == 1
    assert out.loc[out["del_flg"], "date"].iloc[0] == out["date"].max()


def test_repair_flags_an_unpaid_event_so_the_label_policy_can_see_it(tmp_path):
    """An orphaned event with no DelRet still gets a flag, so labels can charge it.

    Both the fold and the missing-DelRet policy in labels.py key off `del_flg`;
    an orphaned event previously escaped both.
    """
    out, dates = _no_row_on_delisting_date(np.nan, tmp_path)
    assert int(out["del_flg"].sum()) == 1
    assert out.loc[out["del_flg"], "date"].iloc[0] == dates[-1]
    assert out["del_ret"].isna().all(), "nothing may be imputed into the measured field"
    assert out["ret"].eq(0.0).all(), "an unmeasured payment must not move `ret`"


def test_survivor_never_acquires_a_repaired_flag(tmp_path):
    """A security with no delisting block must not be flagged by the repair pass."""
    out = _read_via_parquet(_crsp_rows(DlyRet=np.full(6, 0.01)), tmp_path)
    assert not out["del_flg"].any()

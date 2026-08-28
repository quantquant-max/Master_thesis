"""Regression tests for the CRSP CIZ ingestion path in src/data_loader.py.

The vendor swap moves the panel's price source from Compustat to CRSP. Every
downstream module consumes the normalized panel rather than vendor columns, so
these tests pin the normalization: the schema, the total-return identity that
`labels.forward_returns` depends on, and the security screens.

The fixtures deliberately carry MORE columns than `_CRSP_COLS` requests --
they mimic the raw vendor file, which still ships DlyClose, DlyPrcFlg, NAICS,
CUSIP etc. even though the loader no longer reads them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import data_loader as dl


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
def _crsp_rows(n_days: int = 6, permno: int = 10001, **overrides) -> pd.DataFrame:
    """A minimal CRSP CIZ row group that passes every security screen."""
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    base = {
        "PERMNO": permno,
        "PERMCO": 20001,
        "DlyCalDt": dates,
        "DlyPrc": np.linspace(100.0, 110.0, n_days),
        "DlyOpen": np.linspace(99.5, 109.5, n_days),
        "DlyClose": np.linspace(100.0, 110.0, n_days),
        "DlyLow": np.linspace(98.0, 108.0, n_days),
        "DlyHigh": np.linspace(101.0, 111.0, n_days),
        "DlyBid": np.linspace(99.9, 109.9, n_days),
        "DlyAsk": np.linspace(100.1, 110.1, n_days),
        "DlyRet": np.full(n_days, 0.01),
        "DlyRetx": np.full(n_days, 0.008),
        "DlyCap": np.full(n_days, 1e9),
        "DlyPrcVol": np.full(n_days, 5e7),
        "DlyVol": np.full(n_days, 5e5),
        "DlyFacPrc": np.ones(n_days),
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
        "Ticker": "AAPL",
        "DlyPrcFlg": "TR",
    }
    base.update(overrides)
    return pd.DataFrame(base)


# --------------------------------------------------------------------------
# Security screens
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "col,bad_value",
    [
        ("SecurityType", "FUND"),      # mutual funds
        ("SecuritySubType", "ETF"),    # exchange traded funds
        ("SecuritySubType", "CEF"),    # closed-end funds
        ("ShareType", "AD"),           # ADRs
        ("ShareType", "UG"),           # units
        ("USIncFlg", "N"),             # non-US incorporation
        ("IssuerType", "TRUST"),       # trusts
        ("PrimaryExch", "X"),          # off-exchange
    ],
)
def test_security_screens_exclude(col, bad_value):
    out = dl._filter_crsp_batch(_crsp_rows(**{col: bad_value}))
    assert out.empty, f"{col}={bad_value} should be screened out"


def test_security_screens_admit_common_stock():
    out = dl._filter_crsp_batch(_crsp_rows())
    assert len(out) == 6
    assert out["permno"].eq(10001).all()


@pytest.mark.parametrize("issuer", ["CORP", "ACOR"])
def test_operating_issuer_types_admitted(issuer):
    assert not dl._filter_crsp_batch(_crsp_rows(IssuerType=issuer)).empty


# --------------------------------------------------------------------------
# The total-return identity that labels.forward_returns depends on
# --------------------------------------------------------------------------
def test_adj_price_ratio_equals_compounded_return():
    """adj_price[t+h]/adj_price[t] - 1 must equal the realized total return.

    This is the single most important property of the swap: it is exactly what
    `labels.forward_returns` computes to build the label and the backtest return.
    """
    rng = np.random.default_rng(0)
    rets = rng.normal(0.0, 0.02, 40)
    frame = _crsp_rows(n_days=40, DlyRet=rets)
    panel = dl._filter_crsp_batch(frame).sort_values("date").reset_index(drop=True)
    panel["adj_price"] = dl._crsp_total_return_index(panel)

    for h in (1, 5, 21):
        got = panel["adj_price"].shift(-h) / panel["adj_price"] - 1.0
        want = pd.Series(1.0 + rets).rolling(h).apply(np.prod, raw=True).shift(-h) - 1.0
        mask = got.notna() & want.notna()
        assert mask.sum() > 0
        np.testing.assert_allclose(got[mask].to_numpy(), want[mask].to_numpy(), rtol=1e-9, atol=1e-12)


def test_adj_price_is_split_immune():
    """A 2:1 split shows in the raw price but must not show in adj_price."""
    n = 10
    prc = np.concatenate([np.full(5, 100.0), np.full(5, 50.0)])
    rets = np.zeros(n)  # split is not a return
    panel = dl._filter_crsp_batch(_crsp_rows(n_days=n, DlyPrc=prc, DlyRet=rets))
    panel = panel.sort_values("date").reset_index(drop=True)
    panel["adj_price"] = dl._crsp_total_return_index(panel)
    assert panel["adj_price"].nunique() == 1, "a pure split must leave the return index flat"


def test_adj_price_independent_across_securities():
    a = _crsp_rows(permno=10001, DlyRet=np.full(6, 0.01))
    b = _crsp_rows(permno=10002, DlyRet=np.full(6, -0.01))
    panel = dl._filter_crsp_batch(pd.concat([a, b], ignore_index=True))
    panel = panel.sort_values(["permno", "date"]).reset_index(drop=True)
    panel["adj_price"] = dl._crsp_total_return_index(panel)
    up = panel.loc[panel.permno == 10001, "adj_price"]
    dn = panel.loc[panel.permno == 10002, "adj_price"]
    assert up.is_monotonic_increasing and dn.is_monotonic_decreasing


# --------------------------------------------------------------------------
# Price normalization
# --------------------------------------------------------------------------
def test_price_magnitude_is_kept_and_sign_never_propagates():
    """A negatively signed price (CRSP's quote-derived marker) keeps its magnitude."""
    prc = np.array([100.0, -101.0, 102.0, 103.0, 104.0, 105.0])
    out = dl._filter_crsp_batch(_crsp_rows(DlyPrc=prc))
    assert (out["price"] > 0).all()
    assert out["price"].iloc[1] == pytest.approx(101.0)


def test_missing_open_is_imputed_from_close_and_flagged():
    op = np.array([99.5, np.nan, 101.5, 102.5, 103.5, 104.5])
    out = dl._filter_crsp_batch(_crsp_rows(DlyOpen=op))
    assert out["open"].iloc[1] == pytest.approx(out["price"].iloc[1])
    assert out["open"].notna().all()
    # The flag lets the overnight/intraday features exclude imputed opens.
    assert out["open_imputed"].tolist() == [False, True, False, False, False, False]


def test_crossed_or_missing_quotes_are_dropped_not_kept():
    bid = np.array([99.9, 0.0, 105.0, 100.0, np.nan, 109.9])
    ask = np.array([100.1, 5.0, 104.0, 101.0, 110.0, 110.1])   # idx2 crossed
    out = dl._filter_crsp_batch(_crsp_rows(DlyBid=bid, DlyAsk=ask))
    assert out["bid"].notna().tolist() == [True, False, False, True, False, True]
    valid = out.dropna(subset=["bid", "ask"])
    assert (valid["ask"] > valid["bid"]).all()


# --------------------------------------------------------------------------
# Sector, delisting, schema
# --------------------------------------------------------------------------
def test_sector_is_ff12_from_sic():
    """One sector vocabulary: FF-12 mapped from the same SICCD that feeds
    industry_code. The ICB field is no longer read (empty outside 2008-2023)."""
    for sic, want in [
        (100, "NoDur"),      # agriculture
        (2911, "Enrgy"),     # petroleum refining
        (3711, "Durbl"),     # motor vehicles
        (4911, "Utils"),     # electric services
        (5411, "Shops"),     # grocery stores
        (6020, "Money"),     # banks
        (7372, "BusEq"),     # prepackaged software
        (8062, "Hlth"),      # hospitals
    ]:
        assert dl._sic_to_ff12(sic) == want, (sic, want)
        out = dl._filter_crsp_batch(_crsp_rows(SICCD=sic))
        assert out["sector"].eq(want).all()


def test_unmapped_sic_falls_back_to_other():
    assert dl._sic_to_ff12(None) == "Other"
    assert dl._sic_to_ff12(float("nan")) == "Other"
    out = dl._filter_crsp_batch(_crsp_rows(SICCD=9995))  # outside every FF-12 range
    assert out["sector"].eq("Other").all()


def test_delisting_flag_only_on_the_delisting_date():
    dates = pd.bdate_range("2020-01-02", periods=6)
    out = dl._filter_crsp_batch(_crsp_rows(
        DelistingDt=pd.Series([dates[4]] * 6),
        DelRet=np.full(6, -0.35),
        DelReasonType="BKPY",
    ))
    assert out["del_flg"].sum() == 1
    assert out.loc[out["del_flg"], "date"].iloc[0] == dates[4]
    assert out["del_ret"].iloc[0] == pytest.approx(-0.35)


def test_measured_delisting_return_is_carried_through():
    """CRSP DelRet is an observed quantity; it must reach the panel unmodified."""
    out = dl._filter_crsp_batch(_crsp_rows(DelRet=np.full(6, -1.0)))
    assert out["del_ret"].eq(-1.0).all()


# The panel contract every downstream module consumes. It carries no Compustat
# vendor earnings or dividend fields (eps, dvi, divd, div), whose consumer was
# look-ahead-contaminated, and no diagnostic-only columns (retx,
# price_is_quote, siccd, fic, gsector, gind). It does carry the intraday range
# as adj_low/adj_high, which close_location_21 needs; open_imputed, so the
# overnight and intraday features can exclude imputed opens; and del_ret,
# which the delisting-fold regression tests verify `ret` against.
PANEL_SCHEMA = {
    "date", "permno", "price", "open", "open_imputed",
    "adj_price", "adj_open", "adj_low", "adj_high",
    "ret", "mcap", "dollar_vol", "del_flg", "del_reason", "del_ret",
    "sector", "industry_code", "cshoc", "cshtrd", "ajexdi", "ipodate",
    "bid", "ask",
}
RETIRED_COLUMNS = {
    "eps", "dvi", "divd", "div",
    "retx", "price_is_quote",
    "siccd", "fic", "gsector", "gind",
}
# adj_price/adj_open/adj_low/adj_high are deliberately NOT produced per batch:
# the total-return index compounds along each security's full history, which
# can span row groups, so the adjusted series are computed once after
# concatenation (the batch carries the raw low/high they are built from).
BATCH_SCHEMA = PANEL_SCHEMA - {"adj_price", "adj_open", "adj_low", "adj_high"}


def test_batch_schema_covers_the_panel_contract():
    out = dl._filter_crsp_batch(_crsp_rows())
    missing = BATCH_SCHEMA.difference(out.columns)
    assert not missing, f"CRSP batch missing panel columns: {sorted(missing)}"
    assert not RETIRED_COLUMNS.intersection(out.columns), (
        "retired columns must not reappear in the panel"
    )


def test_full_loader_emits_the_complete_schema(tmp_path):
    """End-to-end: a real parquet through _read_clean_crsp yields every column."""
    src = pd.concat([_crsp_rows(permno=10001), _crsp_rows(permno=10002)], ignore_index=True)
    path = tmp_path / "crsp.parquet"
    src.to_parquet(path, index=False)
    panel = dl._read_clean_crsp(path)
    missing = PANEL_SCHEMA.difference(panel.columns)
    assert not missing, f"loader missing panel columns: {sorted(missing)}"
    assert not RETIRED_COLUMNS.intersection(panel.columns)
    assert not panel.duplicated(["date", "permno"]).any()
    assert panel["adj_price"].gt(0).all()
    assert panel["adj_open"].gt(0).all()
    # left in (permno, date) order, which the return index requires
    assert panel[["permno", "date"]].apply(tuple, axis=1).is_monotonic_increasing


def test_no_duplicate_date_permno_keys():
    dup = pd.concat([_crsp_rows(), _crsp_rows()], ignore_index=True)
    out = dl._filter_crsp_batch(dup).drop_duplicates(["date", "permno"], keep="last")
    assert not out.duplicated(["date", "permno"]).any()


def test_nonpositive_prices_are_dropped():
    prc = np.array([100.0, 0.0, 102.0, 103.0, 104.0, 105.0])
    out = dl._filter_crsp_batch(_crsp_rows(DlyPrc=prc))
    assert len(out) == 5
    assert (out["price"] > 0).all()


def test_negative_market_cap_keeps_its_magnitude():
    """CRSP signs DlyCap negative on quote-derived days, exactly as it does DlyPrc.

    The magnitude is still the best capitalisation estimate, so it is kept and
    the sign is dropped -- consistent with the price handling. Discarding it
    would drop otherwise-investable names out of the top-1000 ranking on days
    when no trade printed, which is a selection effect rather than a data fix.
    """
    out = dl._filter_crsp_batch(_crsp_rows(DlyCap=np.full(6, -1e9)))
    assert out["mcap"].eq(1e9).all()
    assert (out["mcap"] > 0).all()


def test_zero_market_cap_is_missing_not_zero():
    out = dl._filter_crsp_batch(_crsp_rows(DlyCap=np.zeros(6)))
    assert out["mcap"].isna().all(), "a zero capitalisation must not rank in the universe"


def test_multiple_distributions_on_one_date_collapse_to_one_row():
    """The source joins the distribution table onto the daily record, so a
    security paying two distributions on one ex-date appears twice with the
    price data repeated. Those rows must collapse, not double-count the name."""
    rows = pd.concat([_crsp_rows(n_days=3), _crsp_rows(n_days=3)], ignore_index=True)
    out = dl._filter_crsp_batch(rows)
    assert len(out) == 3
    assert not out.duplicated(["permno", "date"]).any()


def test_dedup_preserves_the_price_data():
    """Collapsing distribution rows must not change any retained value."""
    single = dl._filter_crsp_batch(_crsp_rows(n_days=4))
    doubled = dl._filter_crsp_batch(
        pd.concat([_crsp_rows(n_days=4), _crsp_rows(n_days=4)], ignore_index=True)
    )
    for col in ("price", "open", "ret", "mcap", "dollar_vol", "bid", "ask"):
        np.testing.assert_allclose(
            single[col].to_numpy(dtype=float), doubled[col].to_numpy(dtype=float),
            rtol=0, atol=0, equal_nan=True,
        )


# --------------------------------------------------------------------------
# Cumulative adjustment factor
# --------------------------------------------------------------------------
def test_cumulative_adjustment_factor_makes_share_counts_split_invariant():
    """CRSP DlyFacPrc is per-event; the emitted ajexdi must be cumulative.

    A 4:1 split quadruples ShrOut on the event day and prints DlyFacPrc=4.0 on
    that day only. `cshoc x ajexdi` must be constant through the split so
    net_share_issuance reads zero across it.
    """
    n = 8
    split_day = 4
    fac = np.ones(n)
    fac[split_day] = 4.0
    shares = np.where(np.arange(n) >= split_day, 4e6, 1e6)
    frame = pd.DataFrame({
        "permno": np.full(n, 10001),
        "ajexdi": fac,
        "cshoc": shares,
    })
    cum = dl._crsp_cumulative_adjustment_factor(frame)
    adjusted = frame["cshoc"].to_numpy() * cum.to_numpy()
    assert np.allclose(adjusted, adjusted[0]), adjusted
    # After the last event the factor is exactly 1 (current basis).
    assert cum.iloc[-1] == pytest.approx(1.0)
    # Before the split it is exactly the split ratio.
    assert cum.iloc[0] == pytest.approx(4.0)


def test_cumulative_adjustment_factor_is_identity_without_events():
    frame = pd.DataFrame({
        "permno": np.repeat([1, 2], 5),
        "ajexdi": np.ones(10),
        "cshoc": np.full(10, 2e6),
    })
    cum = dl._crsp_cumulative_adjustment_factor(frame)
    assert np.allclose(cum.to_numpy(), 1.0)


def test_cumulative_adjustment_factor_does_not_bleed_across_permnos():
    """A split in one security must not adjust its neighbour in the sort order."""
    frame = pd.DataFrame({
        "permno": np.repeat([1, 2], 4),
        "ajexdi": [1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "cshoc": [1e6, 2e6, 2e6, 2e6, 5e6, 5e6, 5e6, 5e6],
    })
    cum = dl._crsp_cumulative_adjustment_factor(frame)
    first = frame["cshoc"].to_numpy()[:4] * cum.to_numpy()[:4]
    assert np.allclose(first, first[0])
    assert np.allclose(cum.to_numpy()[4:], 1.0)


def test_cumulative_adjustment_factor_treats_missing_factor_as_no_event():
    frame = pd.DataFrame({
        "permno": np.full(4, 7),
        "ajexdi": [1.0, np.nan, 1.0, 1.0],
        "cshoc": np.full(4, 1e6),
    })
    cum = dl._crsp_cumulative_adjustment_factor(frame)
    assert np.allclose(cum.to_numpy(), 1.0)

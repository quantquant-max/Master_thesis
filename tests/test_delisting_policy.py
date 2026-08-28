"""Regression tests for the reason-aware delisting policy in src/labels.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import labels as labels_mod


def _panel(records: list[tuple[int, str, float, str]]) -> pd.DataFrame:
    """Build a minimal daily panel from (permno, date, price, del_action) rows."""
    frame = pd.DataFrame(records, columns=["permno", "date", "price", "del_action"])
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values(["permno", "date"]).reset_index(drop=True)
    # Mirror the production panel's storage precision: prices are float32, the
    # daily return float64. The mixed-precision label path once raised
    # LossySetitemError on the real panel while float64-only fixtures passed.
    for col in ("price",):
        frame[col] = frame[col].astype(np.float32)
    frame["adj_price"] = frame["price"]
    frame["adj_open"] = frame["price"]
    frame["ret"] = frame.groupby("permno", sort=False)["price"].pct_change().astype(np.float64)
    frame["del_flg"] = False
    return frame


@pytest.fixture
def imputed_regime(monkeypatch):
    """Force the Compustat semantics: no vendor delisting return, so one is imputed."""
    monkeypatch.setattr(labels_mod, "SOURCE_EMBEDS_DELISTING_RETURN", False)


@pytest.fixture
def embedded_regime(monkeypatch):
    """Force the CRSP semantics: the daily return already carries the delisting payment."""
    monkeypatch.setattr(labels_mod, "SOURCE_EMBEDS_DELISTING_RETURN", True)


def _business_days(n: int, start: str = "2020-01-01") -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start, periods=n)]


def test_acquisition_and_failure_are_priced_differently():
    days = _business_days(60)
    rows: list[tuple[int, str, float, str]] = []
    # Survivor trades the whole window.
    rows += [(1, d, 100.0, "") for d in days]
    # Acquisition target stops on day 20.
    rows += [(2, d, 100.0, "MER") for d in days[:20]]
    # Failure stops on day 20.
    rows += [(3, d, 100.0, "GDR") for d in days[:20]]

    policy = labels_mod.delisting_policy(_panel(rows))
    assert bool(policy.loc[2, "terminated"])
    assert bool(policy.loc[3, "terminated"])
    assert not bool(policy.loc[1, "terminated"])
    assert policy.loc[2, "terminal_ret"] == pytest.approx(0.0)
    assert policy.loc[3, "terminal_ret"] == pytest.approx(-0.30)
    assert np.isnan(policy.loc[1, "terminal_ret"])


def test_unrecorded_reason_is_treated_conservatively():
    days = _business_days(60)
    rows = [(1, d, 100.0, "") for d in days]
    rows += [(2, d, 100.0, "") for d in days[:20]]
    policy = labels_mod.delisting_policy(_panel(rows))
    assert policy.loc[2, "terminal_ret"] == pytest.approx(-0.30)


def test_right_censored_survivor_has_no_terminal_return():
    days = _business_days(60)
    rows = [(1, d, 100.0, "MER") for d in days]
    policy = labels_mod.delisting_policy(_panel(rows))
    assert not bool(policy.loc[1, "terminated"])
    assert np.isnan(policy.loc[1, "terminal_ret"])


def test_terminating_name_keeps_a_label_instead_of_being_dropped(imputed_regime):
    days = _business_days(80)
    rows = [(1, d, 100.0, "") for d in days]
    # Name 2 is alive at the rebalance but disappears three days later.
    rows += [(2, d, 100.0, "GDR") for d in days[:23]]
    panel = _panel(rows)
    rebalance = pd.DatetimeIndex([pd.Timestamp(days[21]), pd.Timestamp(days[43])])

    fwd = labels_mod.forward_returns(
        panel,
        rebalance,
        execution_lag_days=1,
        return_convention="close_to_close",
    )
    labelled = fwd.reset_index()
    assert set(labelled["permno"]) == {1, 2}, "a terminating name must not lose its label"
    value = float(labelled.loc[labelled["permno"] == 2, "fwd_ret"].iloc[0])
    assert value < 0.0, "a failure-type termination must carry a loss"


def test_name_already_gone_before_the_rebalance_gets_no_label(imputed_regime):
    days = _business_days(80)
    rows = [(1, d, 100.0, "") for d in days]
    rows += [(2, d, 100.0, "GDR") for d in days[:10]]
    panel = _panel(rows)
    rebalance = pd.DatetimeIndex([pd.Timestamp(days[40]), pd.Timestamp(days[62])])

    fwd = labels_mod.forward_returns(
        panel,
        rebalance,
        execution_lag_days=1,
        return_convention="close_to_close",
    )
    labelled = fwd.reset_index()
    assert set(labelled["permno"]) == {1}, "a name that already left must not be resurrected"


# ---------------------------------------------------------------------------
# CRSP semantics: the daily total return already carries the delisting payment
# ---------------------------------------------------------------------------
def _panel_with_embedded_delisting(term_idx: int, term_ret: float, n_days: int = 80):
    """Panel where name 2 dies at `term_idx` with the delisting move inside `ret`."""
    days = _business_days(n_days)
    rows = [(1, d, 100.0, "") for d in days]
    rows += [(2, d, 100.0, "GDR") for d in days[: term_idx + 1]]
    panel = _panel(rows)
    last = (panel["permno"].eq(2)) & (panel["date"].eq(pd.Timestamp(days[term_idx])))
    panel.loc[last, "ret"] = term_ret          # the delisting payment, as CRSP reports it
    return panel, days


def test_embedded_delisting_return_is_used_not_reimputed(embedded_regime):
    """A mid-window failure must earn exactly the compounded path, delisting included."""
    panel, days = _panel_with_embedded_delisting(term_idx=30, term_ret=-0.40)
    fwd = labels_mod.forward_returns(
        panel, pd.DatetimeIndex([pd.Timestamp(days[21]), pd.Timestamp(days[43])]),
        execution_lag_days=1, return_convention="close_to_close",
    ).reset_index()
    assert set(fwd["permno"]) == {1, 2}
    got = float(fwd.loc[fwd["permno"] == 2, "fwd_ret"].iloc[0])
    assert got == pytest.approx(-0.40, abs=1e-9), (
        "the realized return must be the embedded delisting move alone, "
        "neither dropped nor multiplied by an imputed terminal return"
    )


def test_embedded_regime_does_not_double_count_the_delisting_move(embedded_regime):
    """The imputed regime would compound the move twice; the embedded one must not."""
    panel, days = _panel_with_embedded_delisting(term_idx=30, term_ret=-0.40)
    rb = pd.DatetimeIndex([pd.Timestamp(days[21]), pd.Timestamp(days[43])])
    kw = dict(execution_lag_days=1, return_convention="close_to_close")
    embedded = labels_mod.forward_returns(panel, rb, **kw).reset_index()
    got = float(embedded.loc[embedded["permno"] == 2, "fwd_ret"].iloc[0])
    double = (1.0 - 0.40) * (1.0 - 0.30) - 1.0     # what imputing on top would give
    assert got != pytest.approx(double, abs=1e-6)
    assert got > double, "double counting would make the loss strictly worse"


def test_name_gone_at_the_entry_close_carries_no_exposure(embedded_regime):
    """Entering at the last close of a name that never trades again is no position."""
    panel, days = _panel_with_embedded_delisting(term_idx=22, term_ret=-0.40)
    fwd = labels_mod.forward_returns(
        panel, pd.DatetimeIndex([pd.Timestamp(days[21]), pd.Timestamp(days[43])]),
        execution_lag_days=1, return_convention="close_to_close",
    ).reset_index()
    got = float(fwd.loc[fwd["permno"] == 2, "fwd_ret"].iloc[0])
    assert got == pytest.approx(0.0), "an unenterable name must carry zero, not a loss"


def test_already_gone_name_is_excluded_in_both_regimes(embedded_regime):
    days = _business_days(80)
    rows = [(1, d, 100.0, "") for d in days]
    rows += [(2, d, 100.0, "GDR") for d in days[:10]]
    fwd = labels_mod.forward_returns(
        _panel(rows), pd.DatetimeIndex([pd.Timestamp(days[40]), pd.Timestamp(days[62])]),
        execution_lag_days=1, return_convention="close_to_close",
    ).reset_index()
    assert set(fwd["permno"]) == {1}


def _crsp_event_panel(action: str, del_ret: float, term_idx: int = 30, n_days: int = 80):
    """CRSP-style panel: name 2 has a delisting EVENT (del_flg) at `term_idx`.

    `del_ret` NaN models the ~5% of events where CRSP measures no delisting
    return; a finite value models the measured case, with the payment already
    folded into `ret` on the event row as the loader does.
    """
    days = _business_days(n_days)
    rows = [(1, d, 100.0, "") for d in days]
    rows += [(2, d, 100.0, action) for d in days[: term_idx + 1]]
    panel = _panel(rows)
    panel["del_ret"] = np.nan
    last = (panel["permno"].eq(2)) & (panel["date"].eq(pd.Timestamp(days[term_idx])))
    panel.loc[last, "del_flg"] = True
    if np.isfinite(del_ret):
        panel.loc[last, "del_ret"] = del_ret
        panel.loc[last, "ret"] = del_ret     # the loader's fold, mimicked
    return panel, days


def test_missing_delret_performance_event_is_imputed(embedded_regime):
    """An unpaid failure-type event earns the -30% performance return."""
    panel, days = _crsp_event_panel(action="GDR", del_ret=np.nan)
    fwd = labels_mod.forward_returns(
        panel, pd.DatetimeIndex([pd.Timestamp(days[21]), pd.Timestamp(days[43])]),
        execution_lag_days=1, return_convention="close_to_close",
    ).reset_index()
    got = float(fwd.loc[fwd["permno"] == 2, "fwd_ret"].iloc[0])
    # Flat partial path (0.0) compounded with the configured -30%.
    assert got == pytest.approx(-0.30, abs=1e-9), (
        "a missing-DelRet failure event must not settle at the last close"
    )


def test_missing_delret_acquisition_event_settles_at_last_price(embedded_regime):
    """A merger with no DelRet keeps the last-close terminal value."""
    panel, days = _crsp_event_panel(action="MER", del_ret=np.nan)
    fwd = labels_mod.forward_returns(
        panel, pd.DatetimeIndex([pd.Timestamp(days[21]), pd.Timestamp(days[43])]),
        execution_lag_days=1, return_convention="close_to_close",
    ).reset_index()
    got = float(fwd.loc[fwd["permno"] == 2, "fwd_ret"].iloc[0])
    assert got == pytest.approx(0.0, abs=1e-9)


def test_measured_delret_event_is_never_reimputed(embedded_regime):
    """A finite DelRet (already folded into ret) must pass through untouched."""
    panel, days = _crsp_event_panel(action="GDR", del_ret=-0.40)
    fwd = labels_mod.forward_returns(
        panel, pd.DatetimeIndex([pd.Timestamp(days[21]), pd.Timestamp(days[43])]),
        execution_lag_days=1, return_convention="close_to_close",
    ).reset_index()
    got = float(fwd.loc[fwd["permno"] == 2, "fwd_ret"].iloc[0])
    assert got == pytest.approx(-0.40, abs=1e-9), (
        "the measured payment must not be compounded with the imputed one"
    )


def test_unpaid_event_on_the_entry_close_carries_no_exposure(embedded_regime):
    """Close-entry book entered at the event day's close holds nothing."""
    panel, days = _crsp_event_panel(action="GDR", del_ret=np.nan, term_idx=22)
    fwd = labels_mod.forward_returns(
        panel, pd.DatetimeIndex([pd.Timestamp(days[21]), pd.Timestamp(days[43])]),
        execution_lag_days=1, return_convention="close_to_close",
    ).reset_index()
    got = float(fwd.loc[fwd["permno"] == 2, "fwd_ret"].iloc[0])
    assert got == pytest.approx(0.0, abs=1e-9)


def test_no_nan_labels_survive_the_stack():
    """pandas 3 keeps missing entries in stack(); the label frame must not."""
    days = _business_days(80)
    rows = [(1, d, 100.0, "") for d in days]
    rows += [(2, d, 100.0, "") for d in days[:5]]
    fwd = labels_mod.forward_returns(
        _panel(rows), pd.DatetimeIndex([pd.Timestamp(days[40]), pd.Timestamp(days[62])]),
        execution_lag_days=1, return_convention="close_to_close",
    )
    assert fwd["fwd_ret"].notna().all(), "a name-date with no realized return must not be labelled"


# --------------------------------------------------------------------------
# The carve-out is keyed on the CIZ delisting ACTION
# --------------------------------------------------------------------------
def test_unpaid_liquidation_is_charged_not_carved_out(embedded_regime):
    """GLI is a liquidation, not an acquisition: an unpaid one is charged.

    This is the empirically load-bearing case. Of the 1,244 vendor events with
    no measured DelRet, 152 are GLI -- and every one of them carries a status
    of NO FINAL PAYMENT. Exempting liquidations alongside mergers would settle
    them at their last close for free.
    """
    panel, days = _crsp_event_panel(action="GLI", del_ret=np.nan)
    fwd = labels_mod.forward_returns(
        panel, pd.DatetimeIndex([pd.Timestamp(days[21]), pd.Timestamp(days[43])]),
        execution_lag_days=1, return_convention="close_to_close",
    ).reset_index()
    got = float(fwd.loc[fwd["permno"] == 2, "fwd_ret"].iloc[0])
    assert got == pytest.approx(-0.30, abs=1e-9)


def test_exchange_move_is_carved_out_like_a_merger(embedded_regime):
    """GEX settles at value (mean measured DelRet +1.1%), so it is not charged."""
    panel, days = _crsp_event_panel(action="GEX", del_ret=np.nan)
    fwd = labels_mod.forward_returns(
        panel, pd.DatetimeIndex([pd.Timestamp(days[21]), pd.Timestamp(days[43])]),
        execution_lag_days=1, return_convention="close_to_close",
    ).reset_index()
    got = float(fwd.loc[fwd["permno"] == 2, "fwd_ret"].iloc[0])
    assert got == pytest.approx(0.0, abs=1e-9)


def test_numeric_compustat_reason_codes_no_longer_carve_anything_out(embedded_regime):
    """The retired DLRSN vocabulary must not be honoured by accident.

    "01" was the old merger code. Against a CIZ panel it is simply an
    unrecognised action, and an unrecognised action is charged.
    """
    panel, days = _crsp_event_panel(action="01", del_ret=np.nan)
    fwd = labels_mod.forward_returns(
        panel, pd.DatetimeIndex([pd.Timestamp(days[21]), pd.Timestamp(days[43])]),
        execution_lag_days=1, return_convention="close_to_close",
    ).reset_index()
    got = float(fwd.loc[fwd["permno"] == 2, "fwd_ret"].iloc[0])
    assert got == pytest.approx(-0.30, abs=1e-9)


def test_policy_splits_merger_from_dropped_on_the_action_field():
    """delisting_policy prices MER at the last close and GDR at the charge."""
    days = _business_days(60)
    rows = [(1, d, 100.0, "") for d in days]
    rows += [(2, d, 100.0, "MER") for d in days[:20]]
    rows += [(3, d, 100.0, "GDR") for d in days[:20]]
    rows += [(4, d, 100.0, "GLI") for d in days[:20]]
    policy = labels_mod.delisting_policy(_panel(rows))
    assert policy.loc[2, "terminal_ret"] == pytest.approx(0.0)
    assert policy.loc[3, "terminal_ret"] == pytest.approx(-0.30)
    assert policy.loc[4, "terminal_ret"] == pytest.approx(-0.30)
    assert "del_action" in policy.columns


# --------------------------------------------------------------------------
# The charge is levied exactly once
# --------------------------------------------------------------------------
def test_unpaid_event_on_a_shared_window_boundary_is_charged_once(embedded_regime):
    """An open-entry convention with a zero lag makes two windows share a date.

    Window k closes at the rebalance that opens window k+1, and both the entry
    and the exit test are inclusive there, so an event landing exactly on that
    date used to be charged in both -- compounding to (0.7)^2 - 1 ~ -51% for a
    single delisting. The first window that admits it owns it.
    """
    panel, days = _crsp_event_panel(action="GDR", del_ret=np.nan, term_idx=20, n_days=60)
    grid = pd.DatetimeIndex([pd.Timestamp(days[10]), pd.Timestamp(days[20]),
                             pd.Timestamp(days[30])])
    fwd = labels_mod.forward_returns(
        panel, grid, execution_lag_days=0, return_convention="open_to_open",
    ).reset_index()
    name2 = fwd[fwd["permno"] == 2].set_index("rebalance_date")["fwd_ret"]

    first = float(name2.loc[pd.Timestamp(days[10])])
    assert first == pytest.approx(-0.30, abs=1e-9), (
        "the window holding the name through the event earns the charge"
    )
    if pd.Timestamp(days[20]) in name2.index:
        second = float(name2.loc[pd.Timestamp(days[20])])
        assert second != pytest.approx(-0.30, abs=1e-9), (
            "the next window must not levy the same delisting a second time"
        )
        assert second == pytest.approx(0.0, abs=1e-9), (
            "a book formed at the event date holds a security that is already gone"
        )

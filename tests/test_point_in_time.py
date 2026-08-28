"""The load-bearing point-in-time invariant for auxiliary (fundamental) data.

Every look-ahead guarantee on the fundamental and analyst blocks reduces to one
inequality:

    usable_date  >  known_date        (strictly, always)

The production as-of merge joins observations onto rebalance dates with
`pd.merge_asof(..., direction="backward")` and does NOT pass
`allow_exact_matches`, so it defaults to True and a row whose `usable_date`
equals tau IS merged into tau. That is safe only because the shift above is
strict: it pushes `usable_date` at least one TRADING day past `known_date`, so a
figure first known on tau cannot be consumed at tau.

Nothing tested this. A future edit passing `allow_exact_matches=True`
explicitly, or relaxing the `max(lag, 1)` floor, would break the guarantee with
no visible signal -- the pipeline would keep running and quietly consume
same-day information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import auxiliary_data as aux


TRADING = pd.DatetimeIndex(pd.bdate_range("2020-01-01", periods=260))


# ---------------------------------------------------------------------------
# The inequality itself
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lag", [1, 2, 5])
def test_usable_date_is_strictly_after_the_known_date(lag):
    known = pd.Series(TRADING[:200])
    got = aux._next_trading_after(known, TRADING, lag)
    assert got.notna().all()
    assert (got.to_numpy() > known.to_numpy()).all(), (
        "a datum must never be usable on the day it becomes known")


def test_the_one_day_floor_cannot_be_configured_away():
    """lag 0 or negative must still push past the known date."""
    known = pd.Series(TRADING[:50])
    for lag in (0, -1, -99):
        got = aux._next_trading_after(known, TRADING, lag)
        assert (got.to_numpy() > known.to_numpy()).all(), (
            f"lag={lag} allowed same-day visibility")


def test_a_known_date_on_a_non_trading_day_lands_on_the_next_session():
    """Weekend and holiday known dates must not resolve backwards."""
    sat = pd.Timestamp("2020-01-04")          # Saturday
    got = aux._next_trading_after(pd.Series([sat]), TRADING, 1).iloc[0]
    assert got > sat
    assert got in set(TRADING)


def test_a_known_date_past_the_calendar_yields_no_usable_date():
    beyond = pd.Series([TRADING[-1] + pd.Timedelta(days=400)])
    assert aux._next_trading_after(beyond, TRADING, 1).isna().all()


def test_missing_known_dates_stay_missing():
    known = pd.Series([pd.NaT, TRADING[10], pd.NaT])
    got = aux._next_trading_after(known, TRADING, 1)
    assert got.isna().tolist() == [True, False, True]


# ---------------------------------------------------------------------------
# Why the exact-match merge is safe -- and would not be without the shift
# ---------------------------------------------------------------------------
def _asof(usable: pd.Timestamp, tau: pd.Timestamp) -> bool:
    """Replicate the production merge and report whether the row reaches tau."""
    # Both keys forced to the same resolution: `_next_trading_after` returns
    # datetime64[ns] while a bare Timestamp column is [us] under pandas 3, and
    # merge_asof refuses to join across resolutions.
    ns = lambda v: pd.Series([v], dtype="datetime64[ns]")
    obs = pd.DataFrame({"panel_id": [1], "usable_date": ns(usable), "x": [1.0]})
    left = pd.DataFrame({"panel_id": [1], "rebalance_date": ns(tau)})
    merged = pd.merge_asof(
        left.sort_values("rebalance_date"),
        obs.sort_values("usable_date"),
        by="panel_id", left_on="rebalance_date", right_on="usable_date",
        direction="backward",
    )
    return bool(merged["x"].notna().iloc[0])


def test_the_merge_does_admit_an_exact_match():
    """Documents the dependency: safety comes from the shift, not the merge."""
    tau = TRADING[100]
    assert _asof(tau, tau) is True


def test_a_figure_known_on_tau_is_not_visible_at_tau():
    """The two properties composed -- this is the guarantee that actually holds."""
    tau = TRADING[100]
    usable = aux._next_trading_after(pd.Series([tau]), TRADING, 1).iloc[0]
    assert usable > tau
    assert _asof(usable, tau) is False, "same-day information reached the model"


def test_a_figure_known_the_day_before_tau_is_visible_at_tau():
    """Sensitivity control: the guard must not block legitimate data."""
    tau = TRADING[100]
    usable = aux._next_trading_after(pd.Series([TRADING[99]]), TRADING, 1).iloc[0]
    assert usable <= tau
    assert _asof(usable, tau) is True


# ---------------------------------------------------------------------------
# The conservative known date
# ---------------------------------------------------------------------------
def _stmt(rdq, datadate="2020-03-31", fqtr=1) -> pd.DataFrame:
    return pd.DataFrame({
        "datadate": [pd.Timestamp(datadate)],
        "rdq": [pd.NaT if rdq is None else pd.Timestamp(rdq)],
        "pdateq": [pd.NaT], "fdateq": [pd.NaT], "fqtr": [fqtr],
    })


def test_an_announcement_date_before_the_period_end_is_rejected():
    """A filing cannot be public before the quarter it reports on has closed."""
    known, _ = aux._conservative_known_date(
        _stmt("2020-02-15"), q4_lag_days=120, fqtr_col="fqtr")
    # Falls through to datadate + 90 calendar days, not the impossible rdq.
    assert known.iloc[0] == pd.Timestamp("2020-03-31") + pd.Timedelta(days=90)


def test_a_plausible_announcement_date_is_trusted():
    known, _ = aux._conservative_known_date(
        _stmt("2020-05-05"), q4_lag_days=120, fqtr_col="fqtr")
    assert known.iloc[0] == pd.Timestamp("2020-05-05")


def test_a_missing_announcement_date_falls_back_to_a_conservative_lag():
    known, _ = aux._conservative_known_date(
        _stmt(None), q4_lag_days=120, fqtr_col="fqtr")
    assert known.iloc[0] == pd.Timestamp("2020-03-31") + pd.Timedelta(days=90)


def test_annual_periods_carry_the_longer_lag():
    known, _ = aux._conservative_known_date(
        _stmt(None, datadate="2020-12-31", fqtr=4), q4_lag_days=120, fqtr_col="fqtr")
    assert known.iloc[0] == pd.Timestamp("2020-12-31") + pd.Timedelta(days=120)


def test_the_fallback_lag_is_never_earlier_than_the_period_end():
    for fqtr in (1, 2, 3, 4):
        known, _ = aux._conservative_known_date(
            _stmt(None, fqtr=fqtr), q4_lag_days=120, fqtr_col="fqtr")
        assert known.iloc[0] > pd.Timestamp("2020-03-31")

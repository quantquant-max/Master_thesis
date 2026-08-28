"""Year-to-date de-cumulation of Compustat cash-flow items.

`CAPXY` / `OANCFY` are cumulated from the start of the fiscal year, so a single
quarter is recovered by differencing against the previous quarter within the
same `(gvkey, fyearq)` group. That difference is only meaningful when the row is
Q1 (already one quarter) or the preceding row is the immediately preceding
quarter.

The audit measured what happens without those checks: 0.64% of statement rows
begin their fiscal-year group at Q2, Q3 or Q4, and the raw year-to-date total
was booked as one quarter -- overstated two- to fourfold -- while a further
0.17% carried a non-consecutive step. Both feed `fund_capex_to_assets` and
`fund_stmt_accruals`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.auxiliary_data import _quarterly_from_ytd


def _frame(rows: list[tuple]) -> pd.DataFrame:
    """rows of (gvkey, fyearq, fqtr, ytd_value)."""
    return pd.DataFrame(rows, columns=["gvkey", "fyearq", "fqtr", "ytd"])


def _run(df: pd.DataFrame) -> pd.Series:
    return _quarterly_from_ytd(df["ytd"], [df["gvkey"], df["fyearq"]], df["fqtr"])


def test_a_complete_year_decumulates_to_its_quarterly_flows():
    df = _frame([(1, 2020, 1, 10.0), (1, 2020, 2, 25.0),
                 (1, 2020, 3, 45.0), (1, 2020, 4, 80.0)])
    assert _run(df).tolist() == [10.0, 15.0, 20.0, 35.0]


def test_q1_is_passed_through_because_it_is_already_one_quarter():
    df = _frame([(1, 2020, 1, 12.5)])
    assert _run(df).tolist() == [12.5]


def test_each_fiscal_year_restarts_the_cumulation():
    """Q1 of the next year must not be differenced against Q4 of the last."""
    df = _frame([(1, 2020, 4, 80.0), (1, 2021, 1, 9.0), (1, 2021, 2, 21.0)])
    got = _run(df)
    assert np.isnan(got.iloc[0])          # Q4 with no Q3 in its group
    assert got.iloc[1] == 9.0             # Q1 passes through, not 9 - 80
    assert got.iloc[2] == 12.0


def test_a_group_starting_after_q1_is_missing_not_overstated():
    """THE defect: a Q3-first group used to book a 3-quarter total as one."""
    df = _frame([(1, 2020, 3, 45.0), (1, 2020, 4, 80.0)])
    got = _run(df)
    assert np.isnan(got.iloc[0]), "a mid-year first row cannot be a quarterly flow"
    assert got.iloc[1] == 35.0, "the following consecutive quarter is still usable"


@pytest.mark.parametrize("first_q, ytd", [(2, 25.0), (3, 45.0), (4, 80.0)])
def test_no_mid_year_first_row_survives_as_a_quarterly_flow(first_q, ytd):
    df = _frame([(1, 2020, first_q, ytd)])
    assert np.isnan(_run(df).iloc[0])


def test_a_skipped_quarter_yields_missing_rather_than_a_double_period():
    df = _frame([(1, 2020, 1, 10.0), (1, 2020, 3, 45.0)])
    got = _run(df)
    assert got.iloc[0] == 10.0
    assert np.isnan(got.iloc[1]), "Q3 minus Q1 spans two quarters, not one"


def test_a_repeated_quarter_yields_missing_rather_than_zero():
    df = _frame([(1, 2020, 2, 25.0), (1, 2020, 2, 25.0)])
    assert _run(df).isna().all(), "a duplicated quarter must not difference to 0"


def test_a_backwards_step_yields_missing():
    """Fiscal-year-end changes can step the quarter number backwards."""
    df = _frame([(1, 2020, 3, 45.0), (1, 2020, 2, 25.0)])
    assert _run(df).isna().all()


def test_groups_do_not_bleed_across_firms():
    df = _frame([(1, 2020, 1, 10.0), (1, 2020, 2, 25.0),
                 (2, 2020, 2, 99.0), (2, 2020, 3, 120.0)])
    got = _run(df)
    assert got.tolist()[:2] == [10.0, 15.0]
    assert np.isnan(got.iloc[2]), "firm 2 starts at Q2 and has no usable base"
    assert got.iloc[3] == 21.0


def test_missing_source_values_stay_missing():
    df = _frame([(1, 2020, 1, np.nan), (1, 2020, 2, 25.0)])
    got = _run(df)
    assert np.isnan(got.iloc[0])
    assert np.isnan(got.iloc[1]), "no base to difference against"


def test_without_fqtr_the_old_unguarded_behaviour_is_preserved():
    """The guard needs the quarter number; absent it, nothing is invented."""
    df = _frame([(1, 2020, 3, 45.0), (1, 2020, 4, 80.0)])
    got = _quarterly_from_ytd(df["ytd"], [df["gvkey"], df["fyearq"]])
    assert got.iloc[0] == 45.0      # the old, overstated pass-through
    assert got.iloc[1] == 35.0

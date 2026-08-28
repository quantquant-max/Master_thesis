"""Economic sanity checks on the artifacts a completed run leaves behind.

Unit tests answer "does the code work". These answer "did it produce something
that could plausibly be a portfolio" -- the class of failure that runs for ten
hours, exits zero, and writes nonsense into the manuscript tables.

Every test skips when no run directory is present, so the suite stays green on a
clean checkout and turns into a post-run gate the moment a sweep completes. Run
them immediately after the sweep and before the reporting chain.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "reports" / "runs"

# The first evaluated rebalance is a methodological pin: it follows from the
# 60-month burn-in and does not move when the panel is extended. The COUNT is
# deliberately not hardcoded -- it legitimately grows as the panel grows, and it
# moved from 264 to 272 the day the final walk-forward block began to be scored.
# What is pinned instead is that the index is an unbroken run of business
# month-ends starting there, which catches truncation and holes without going
# stale every time the data is refreshed.
FIRST_EVALUATED = pd.Timestamp("2003-04-30")
MIN_REBALANCES = 240


def _series_files() -> list[Path]:
    if not RUNS.exists():
        return []
    return sorted(RUNS.glob("*/evaluation_series.parquet"))


def _cells():
    files = _series_files()
    if not files:
        pytest.skip("no completed run directories; run the sweep first")
    return [(p.parent.name, pd.read_parquet(p)) for p in files]


def _ann_sharpe(r: pd.Series) -> float:
    r = r.dropna()
    sd = r.std(ddof=1)
    return float("nan") if not sd else float(r.mean() / sd * np.sqrt(12))


# ---------------------------------------------------------------------------
# Shape and index
# ---------------------------------------------------------------------------
def test_every_cell_starts_at_the_first_evaluated_rebalance():
    for name, df in _cells():
        first = pd.Timestamp(df.index.min())
        assert first == FIRST_EVALUATED, (
            f"{name}: first evaluated rebalance is {first.date()}, expected "
            f"{FIRST_EVALUATED.date()}; the burn-in has moved")


def test_every_cell_covers_a_plausible_sample_length():
    for name, df in _cells():
        assert len(df) >= MIN_REBALANCES, (
            f"{name}: only {len(df)} rebalances; the sample has been truncated")


def test_the_evaluated_index_is_an_unbroken_run_of_month_ends():
    """Catches a hole in the middle of the sample, which a length check alone
    would miss whenever a truncation and an extension happen to cancel."""
    for name, df in _cells():
        idx = pd.DatetimeIndex(df.index)
        expected = pd.date_range(idx.min(), idx.max(), freq="BME")
        # Rebalances are the last TRADING day on or before each month end, so
        # compare on (year, month) rather than on the exact timestamp.
        got_months = {(d.year, d.month) for d in idx}
        want_months = {(d.year, d.month) for d in expected}
        missing = sorted(want_months - got_months)
        assert not missing, f"{name}: {len(missing)} month(s) absent, first {missing[0]}"
        assert len(idx) == len(want_months), (
            f"{name}: {len(idx)} rows against {len(want_months)} distinct months")


def test_the_date_index_is_sorted_and_unique():
    for name, df in _cells():
        idx = pd.DatetimeIndex(df.index)
        assert idx.is_monotonic_increasing, f"{name}: dates out of order"
        assert idx.is_unique, f"{name}: duplicate rebalance dates"


def test_gross_and_net_cover_the_same_dates():
    """The `emit_dates` regression: net was built on a subset of the grid and
    silently lost its final observation, so the gross-to-net bridge differenced
    two means computed on different samples."""
    for name, df in _cells():
        if not {"pnl_gross", "pnl_net"} <= set(df.columns):
            continue
        n_g = int(df["pnl_gross"].notna().sum())
        n_n = int(df["pnl_net"].notna().sum())
        assert n_g == n_n, f"{name}: {n_g} gross observations against {n_n} net"


def test_no_return_series_carries_a_hole():
    for name, df in _cells():
        for col in [c for c in df.columns if c.startswith("pnl") or "|" in c]:
            n_missing = int(df[col].isna().sum())
            assert n_missing == 0, f"{name}: {col} has {n_missing} missing month(s)"


# ---------------------------------------------------------------------------
# Economics
# ---------------------------------------------------------------------------
def test_returns_are_finite_and_of_a_plausible_monthly_size():
    for name, df in _cells():
        for col in [c for c in df.columns if c.startswith("pnl")]:
            s = df[col].dropna()
            assert np.isfinite(s).all(), f"{name}: {col} carries a non-finite value"
            assert s.abs().max() < 1.0, (
                f"{name}: {col} has a {s.abs().max():.2f} monthly return; a "
                "dollar-neutral book at this gross cannot move that far")


def test_costs_only_ever_reduce_the_return():
    """The charged stack is non-negative every month, in every cell.

    Net is NOT gross minus costs. Between the two sits the executable entry
    convention, which enters at the next open rather than at the close the score
    was formed on. That is a timing difference and not a charge: it is
    mean-negative but signed, and in a high-turnover book it is large. For the
    momentum benchmark it has a monthly standard deviation of 88 basis points
    and beats the whole cost stack in 37 of 272 months, so `gross >= net` month
    by month is simply not an invariant of this design -- asserting it flags the
    convention working as specified. The invariant that does hold, and the one
    that would actually catch a sign error in the cost model, is that the
    charged stack itself (entry minus net) never pays the book.
    """
    for name, df in _cells():
        charged = [c for c in df.columns if c.endswith("|net")]
        if not charged:
            continue
        for net_col in charged:
            entry_col = net_col[: -len("|net")] + "|entry"
            if entry_col not in df.columns:
                continue
            stack = (df[entry_col] - df[net_col]).dropna()
            assert (stack >= -1e-12).all(), (
                f"{name}/{net_col}: the charged stack is negative in "
                f"{(stack < 0).sum()} month(s); costs are paying the book")


HEADLINE = "inverse_vol|0.1000"


def test_the_entry_convention_is_a_drag_at_the_headline_configuration():
    """Entering at the next open must cost, not pay, in every cell.

    Entering at the next open rather than at the forming close gives up the
    overnight move on a book selected on that close, so the effect is
    mean-negative -- but only where the book is wide enough for that mean to be
    estimable. It is asserted at the headline configuration alone, and it holds
    there in all 26 cells at a mean of about -43 bps a year.

    It is deliberately NOT asserted across the width grid. At the 1% width the
    book holds twenty names a side and the overnight term is dominated by
    name-level noise: over the 272 months it comes out positive in a third of
    the 1% configurations, reaching +321 bps a year on the elastic-net anchor at
    t=2.1. That is the concentration stress test behaving as
    \\Cref{sec:con-widths} says it does, not a cost-model defect, and a test that
    failed on it would be measuring sampling error.
    """
    checked = 0
    for name, df in _cells():
        entry_col, gross_col = f"{HEADLINE}|entry", f"{HEADLINE}|gross"
        if entry_col not in df.columns or gross_col not in df.columns:
            continue
        effect = (df[entry_col] - df[gross_col]).dropna()
        checked += 1
        assert effect.mean() < 0, (
            f"{name}: at {HEADLINE} the next-open entry convention adds "
            f"{effect.mean()*12*1e4:.0f} bps a year rather than costing")
    assert checked, f"no cell carries a {HEADLINE} entry series"


def test_the_entry_convention_is_a_drag_pooled_over_the_design():
    """Averaged over every cell and configuration the convention must still cost."""
    means = []
    for _, df in _cells():
        for entry_col in [c for c in df.columns if c.endswith("|entry")]:
            gross_col = entry_col[: -len("|entry")] + "|gross"
            if gross_col in df.columns:
                means.append((df[entry_col] - df[gross_col]).dropna().mean())
    if not means:
        pytest.skip("no entry series in the run artifacts")
    pooled = float(np.mean(means)) * 12 * 1e4
    assert pooled < 0, (
        f"pooled over {len(means)} configurations the entry convention adds "
        f"{pooled:.0f} bps a year rather than costing")


def test_the_net_sharpe_never_exceeds_the_gross_sharpe():
    for name, df in _cells():
        if not {"pnl_gross", "pnl_net"} <= set(df.columns):
            continue
        g, n = _ann_sharpe(df["pnl_gross"]), _ann_sharpe(df["pnl_net"])
        assert n <= g + 1e-9, f"{name}: net Sharpe {n:.3f} above gross {g:.3f}"


def test_sharpe_ratios_are_finite_and_not_absurd():
    for name, df in _cells():
        if "pnl_gross" not in df.columns:
            continue
        sr = _ann_sharpe(df["pnl_gross"])
        assert np.isfinite(sr), f"{name}: gross Sharpe is not finite"
        assert abs(sr) < 6.0, (
            f"{name}: gross Sharpe {sr:.2f}; a monthly long-short book at this "
            "scale reaching that level indicates leakage, not skill")


def test_rank_ic_is_a_correlation():
    for name, df in _cells():
        if "rank_ic" not in df.columns:
            continue
        ic = df["rank_ic"].dropna()
        assert not ic.empty, f"{name}: rank_ic is entirely missing"
        assert ic.between(-1.0, 1.0).all(), f"{name}: rank_ic outside [-1, 1]"
        assert abs(ic.mean()) < 0.25, (
            f"{name}: mean rank IC {ic.mean():+.3f} is implausibly large for a "
            "monthly cross-sectional equity signal")


# ---------------------------------------------------------------------------
# Summary artifacts
# ---------------------------------------------------------------------------
def test_turnover_sits_in_a_plausible_band():
    import json
    files = sorted(RUNS.glob("*/summary.json")) if RUNS.exists() else []
    if not files:
        pytest.skip("no summary.json artifacts")
    for p in files:
        s = json.loads(p.read_text(encoding="utf-8"))
        tov = s.get("turnover_avg_one_side_net")
        if tov is None:
            continue
        assert 0.0 < tov < 4.0, (
            f"{p.parent.name}: one-side turnover {tov:.3f} per rebalance is "
            "outside anything a monthly decile book produces")


def test_every_cell_reports_the_same_sample_length():
    """Two cells covering different months cannot be paired in a contrast."""
    cells = _cells()
    lengths = {name: len(df) for name, df in cells}
    assert len(set(lengths.values())) == 1, f"cells disagree on length: {lengths}"

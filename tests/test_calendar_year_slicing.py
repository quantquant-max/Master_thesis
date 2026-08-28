"""Per-year buckets slice on the month the return was EARNED, not on the stamp.

Every per-date series in this project is stamped at the rebalance `tau` that
formed the book, while the return is earned over `(tau, next_tau]`. Slicing a
calendar year on the stamp therefore yields an ELEVEN-month window running
February to December and labels it a year. `metrics.earned_month` exists to
forbid that and says so:

    "Any calendar slicing -- regime windows, per-year buckets, drawdown episode
     dates -- must therefore be done on this re-stamped index, or every boundary
     lands one month late."

Chapter 5 quotes ten calendar-2025 returns and Chapter 8 quotes their range. They
were computed outside the repository, on the stamp, and every one of them was a
month out. `build_chapter_tables.episode_macros` now produces them, and this
pins both the count and the convention.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "thesis" / "master_thesis" / "tables"
RUNS = ROOT / "outputs" / "reports" / "runs"
MACROS = TABLES / "episode_macros.tex"
CELL = "inverse_vol|0.1000|gross"


def _bct():
    spec = importlib.util.spec_from_file_location(
        "bct", ROOT / "scripts" / "build_chapter_tables.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _macro_values() -> dict[str, float]:
    if not MACROS.exists():
        pytest.skip("episode_macros.tex not built")
    out = {}
    for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{([-+]?[\d.]+)\\%\}",
                         MACROS.read_text(encoding="utf-8")):
        out[m.group(1)] = float(m.group(2))
    return out


def test_a_calendar_year_has_twelve_earned_months_not_eleven():
    """The defect, stated as arithmetic on the index alone."""
    from src.metrics import earned_month
    # Twelve rebalances, December 2024 through November 2025. They earn their
    # returns in January through December 2025 -- a full calendar year -- while
    # only eleven of the STAMPS fall in 2025.
    stamps = pd.date_range("2024-12-31", periods=12, freq="ME")
    earned = earned_month(pd.DatetimeIndex(stamps))
    assert (earned.year == 2025).sum() == 12, "earned-month slicing lost a month"
    assert (pd.DatetimeIndex(stamps).year == 2025).sum() == 11, (
        "stamp slicing should give eleven; if it does not, the fixture drifted")


def test_every_cell_has_a_macro():
    vals = _macro_values()
    m = _bct()
    for name in m.EP_MACRO.values():
        assert name in vals, f"{name} missing from episode_macros.tex"
    assert "EpWorst" in vals and "EpBest" in vals


def test_the_macros_are_struck_on_the_earned_month():
    """Recompute both conventions and assert the shipped value is the right one."""
    from src.metrics import on_earned_month
    from src.config import BACKTEST
    vals = _macro_values()
    m = _bct()
    checked = 0
    for (obj, arm), name in m.EP_MACRO.items():
        p = RUNS / m.cell(obj, arm) / "evaluation_series.parquet"
        if not p.exists():
            continue
        s = pd.read_parquet(p)[CELL].dropna()
        scaled = s * (float(BACKTEST.vol_target) / (float(s.std(ddof=1)) * np.sqrt(12)))
        earned = on_earned_month(scaled)
        by_earned = float((1 + earned[earned.index.year == 2025]).prod() - 1) * 100
        stamped = scaled[pd.DatetimeIndex(scaled.index).year == 2025]
        by_stamp = float((1 + stamped).prod() - 1) * 100
        assert vals[name] == pytest.approx(by_earned, abs=5e-3), (
            f"{name} prints {vals[name]:+.2f}% but the earned-month figure is "
            f"{by_earned:+.2f}%")
        if abs(by_earned - by_stamp) > 0.05:
            assert vals[name] != pytest.approx(by_stamp, abs=5e-3), (
                f"{name} matches the STAMP-sliced figure {by_stamp:+.2f}%; the year "
                "is being sliced one month late")
        checked += 1
    if checked == 0:
        pytest.skip("no replayed series available")


def test_the_range_macros_bracket_the_cells():
    vals = _macro_values()
    m = _bct()
    cells = [vals[n] for n in m.EP_MACRO.values() if n in vals]
    if not cells:
        pytest.skip("no cell macros")
    assert vals["EpWorst"] == pytest.approx(min(cells), abs=1e-9)
    assert vals["EpBest"] == pytest.approx(max(cells), abs=1e-9)


def test_the_prose_no_longer_hardcodes_the_figures():
    """The sentence must read the macros, or it can drift again."""
    ch5 = (ROOT / "thesis/master_thesis/chapters/ch5_representation.tex").read_text(
        encoding="utf-8")
    i = ch5.index("loses less over calendar")
    sentence = ch5[i:i + 700]
    for stale in ("-27.45", "-32.89", "-24.81", "-33.77", "-31.60",
                  "-35.48", "-29.00", "-24.71", "-34.60", "-26.66"):
        assert stale not in sentence, (
            f"ch5 still hardcodes {stale}\\%; it must read the generated macro")
    assert r"\EpRankNetInt" in sentence

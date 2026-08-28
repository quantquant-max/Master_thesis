"""Calendar slicing happens on the month the return was earned, everywhere.

A rebalance stamped tau labels the return earned from tau to the next rebalance,
so a series indexed by tau is offset one period from the calendar it appears to
describe. Slicing it by `index.year` silently attributes each month's return to
the month the book was struck rather than the month it paid, and the error is
invisible: the figures stay plausible and the sum over the sample is unchanged.
`metrics.earned_month` is the single correction, and the table generators apply
it. Five passages in the prose predated that and were sliced on the raw stamp.

The identity these guards rest on is worth stating, because it is what makes
the additive leg series recoverable at all. `_vol_scaled_weights` normalises
each side of a two-sided book to half the gross cap and gives a one-sided book
the full cap, over the same names at the same relative weights. So the additive
long leg -- the joint book's return restricted to positive weights -- is exactly
the standalone long leg halved. `evaluation._additive_legs` keeps only the
annualised mean, and the per-date series is discarded, so the halved standalone
series is the only per-date form of the additive decomposition that survives
into the artefacts. `build_figures` already relies on this; the first test
below pins it so the reliance is checked rather than assumed.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "outputs" / "reports"
RUNS = REPORTS / "runs"
CHAPTERS = ROOT / "thesis" / "master_thesis" / "chapters"

NEURAL = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine")
# The ten neural cells, which is the pool the ch8 leg passages are struck on.
NEURAL_10 = tuple(f"repr_mlp_{o}__x_{a}" for o in NEURAL for a in ("pct", "int"))
BOOK = "inverse_vol|0.1000|gross"


def _pd():
    return pytest.importorskip("pandas")


def _series(cell: str, col: str, additive: bool = False):
    pd = _pd()
    p = RUNS / cell / "evaluation_series.parquet"
    if not p.exists():
        pytest.skip(f"{cell} not built")
    s = pd.read_parquet(p)[col].dropna()
    s.index = pd.to_datetime(s.index)
    return s / 2.0 if additive else s


def _earned(s):
    import sys
    sys.path.insert(0, str(ROOT))
    from src.metrics import on_earned_month
    return on_earned_month(s)


def _compound(s, year: int) -> float:
    x = s[s.index.year == year]
    return float((1.0 + x).prod() - 1.0)


def _pooled(col: str, additive: bool = False):
    pd = _pd()
    return pd.concat([_series(c, col, additive) for c in NEURAL_10],
                     axis=1).mean(axis=1)


def _prose(chapter: str) -> str:
    p = CHAPTERS / chapter
    if not p.exists():
        pytest.skip(f"{chapter} not present")
    return p.read_text(encoding="utf-8")


def _stated(chapter: str, pattern: str) -> list[float]:
    m = re.search(pattern, _prose(chapter), re.S)
    assert m, f"{chapter} no longer states {pattern!r}"
    return [float(g) for g in m.groups()]


def test_additive_leg_is_exactly_the_standalone_leg_halved():
    """The identity every guard below reconstructs through, and the one
    `build_figures` divides by two on. Exact, not approximate: same names, same
    relative weights, half the side budget."""
    pd = _pd()
    t = REPORTS / "table_legs.parquet"
    if not t.exists():
        pytest.skip("table_legs.parquet not built")
    legs = pd.read_parquet(t)
    legs = legs[legs.regime == "gross"]
    assert len(legs), "no gross rows in table_legs.parquet"
    for _, r in legs.iterrows():
        cell = (f"repr_xgb_ranknet__x_{r.arm}" if r.objective == "xgb"
                else f"repr_mlp_{r.objective}__x_{r.arm}")
        halved = float(_series(cell, "leg_long|gross", additive=True).mean() * 12)
        assert halved == pytest.approx(float(r.additive_long), rel=1e-9), (
            f"{cell}: additive long {r.additive_long:.6f} is not the standalone "
            f"leg halved ({halved:.6f}); the leg figures cannot be reconstructed")


def test_ch6_episode_legs_are_stamped_on_the_earned_month():
    book, lng, shrt = _stated(
        "ch6_construction.tex",
        r"RankNet book lost \$([\d.]+)\\%\$ at the headline width,\s*\n?gross,.*?"
        r"long leg contributed \$\+([\d.]+)\\%\$ and\s*\n?the short leg \$-([\d.]+)\\%\$")
    c = "repr_mlp_ranknet__x_int"
    assert round(-_compound(_earned(_series(c, BOOK)), 2025) * 100, 1) == book
    assert round(_compound(_earned(_series(c, "leg_long|gross", True)), 2025) * 100, 1) == lng
    assert round(-_compound(_earned(_series(c, "leg_short|gross", True)), 2025) * 100, 1) == shrt


def test_ch8_terminal_episode_legs_are_stamped_on_the_earned_month():
    shrt, lng = _stated(
        "ch8_robustness.tex",
        r"pooled short leg gave up \$([\d.]+)\\%\$ of contribution while the long leg gained\s*\n?"
        r"\$([\d.]+)\\%\$")
    assert round(-_compound(_earned(_pooled("leg_short|gross", True)), 2025) * 100, 1) == shrt
    assert round(_compound(_earned(_pooled("leg_long|gross", True)), 2025) * 100, 1) == lng


def test_ch8_crisis_window_legs_are_stamped_on_the_earned_month():
    lng, shrt = _stated(
        "ch8_robustness.tex",
        r"the long leg giving up \$([\d.]+)\\%\$ while the\s*\n?short leg earns \$([\d.]+)\\%\$")
    w = slice("2008-01", "2009-12")
    L = _earned(_pooled("leg_long|gross", True))[w]
    S = _earned(_pooled("leg_short|gross", True))[w]
    assert round(-((1 + L).prod() - 1) * 100, 1) == lng
    assert round(((1 + S).prod() - 1) * 100, 1) == shrt


def test_ch8_trough_months_are_stamped_on_the_earned_month():
    """Every sweep cell troughs in 2025; the prose states the span. On the raw
    rebalance stamp it reads June--September, one month early, and contradicts
    the 2025-08 family trough `drawdown_episode.json` reports."""
    import numpy as np
    months = {"January": 1, "February": 2, "March": 3, "April": 4, "May": 5,
              "June": 6, "July": 7, "August": 8, "September": 9,
              "October": 10, "November": 11, "December": 12}
    m = re.search(r"with troughs falling between (\w+)\s*\n?and (\w+)", _prose("ch8_robustness.tex"))
    assert m, "ch8 no longer states the trough span"
    lo, hi = months[m.group(1)], months[m.group(2)]

    cells = list(NEURAL_10) + ["repr_xgb_ranknet__x_pct", "repr_xgb_ranknet__x_int"]
    troughs = []
    for c in cells:
        s = _series(c, BOOK)
        s = s * (0.15 / (s.std(ddof=1) * np.sqrt(12)))   # the volatility-scaled book
        eq = (1 + _earned(s)).cumprod()
        troughs.append((eq / eq.cummax() - 1).idxmin())
    assert min(t.month for t in troughs) == lo
    assert max(t.month for t in troughs) == hi
    assert all(t.year == 2025 for t in troughs), "not every cell troughs in 2025"


def test_the_stamping_correction_actually_moves_the_index():
    """A guard on the guards: if `earned_month` became the identity, every test
    above would pass while measuring nothing."""
    s = _series("repr_mlp_ranknet__x_int", BOOK)
    assert not _earned(s).index.equals(s.index), (
        "on_earned_month left the index unchanged, so the convention is inert")

"""The long-only comparison is quoted on one basis, and only one.

`sec:con-legs` compares the long leg against the combined book at matched
volatility, which means the leg struck at a gross exposure of one: every cost
term but financing is linear in traded notional and leaves a Sharpe ratio
unchanged, while financing is kinked at a gross of one and vanishes below it.

The failure this file exists to prevent already happened once. The generator
built its forward returns and its risk cache under the default config, whose
`apply_tx_costs` is False, so the leg was entered on the contemporaneous
close-to-close convention with no lag and its cache carried neither a quoted
half-spread nor an ADV panel: it paid a flat two-basis-point commission and
nothing else, against a combined book charged the full stack on the next-open
convention. The prose meanwhile quoted the cost terms at the leg's own gross
ceiling of four while claiming the financing exemption that only holds at one.
Neither error touches the build, and both invert the comparison's headline.

So the guards are of three kinds: the artefact must carry both exposures, its
levels must be consistent with a fully charged book rather than a bare
commission, and every figure `sec:con-legs` prints must be the one the artefact
holds at the matched-volatility exposure.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "outputs" / "reports" / "longonly_compare.parquet"
CHAPTER = ROOT / "thesis" / "master_thesis" / "chapters" / "ch6_construction.tex"

# The matched-volatility exposure. `long_only_comparison.py` also reports the
# book's own ceiling; the manuscript quotes this one.
TAG = "g1"


def _table():
    pytest.importorskip("pandas")
    import pandas as pd
    if not ARTIFACT.exists():
        pytest.skip("longonly_compare.parquet not built; run scripts/long_only_comparison.py")
    return pd.read_parquet(ARTIFACT)


def _prose() -> str:
    if not CHAPTER.exists():
        pytest.skip("ch6 not present")
    return CHAPTER.read_text(encoding="utf-8")


def test_artifact_reports_both_exposures():
    """The leverage sensitivity is measured, not argued."""
    R = _table()
    for tag in ("g1", "g4"):
        for stem in ("net_sr", "gross_sr", "cost_bps", "vol"):
            col = f"lo_{tag}_{stem}"
            assert col in R.columns, (
                f"{col} missing: the comparison cannot state which exposure it is "
                "struck at, which is the whole of the financing question")


def test_the_long_leg_is_charged_the_full_stack_not_a_commission_floor():
    """The regression guard: a gross cache leaves half_spread and adv None, and
    the leg then pays `tx_cost_bps` alone. At the matched exposure the charged
    stack ran 104-111 bp; the commission floor alone would be a small fraction
    of that, and the entry convention would be identically zero."""
    R = _table()
    assert R[f"lo_{TAG}_cost_bps"].min() > 50.0, (
        "charged stack implausibly small: the risk cache was probably built "
        "under a config with apply_tx_costs False, so no quoted spread or ADV "
        "panel was assembled")
    assert (R[f"lo_{TAG}_entry_bps"] > 50.0).all(), (
        "entry-convention term vanished: the leg is being entered on the gross "
        "close-to-close convention while the book it is compared against runs "
        "next-open with a one-day lag")


def test_matched_volatility_is_actually_matched():
    R = _table()
    ratio = R[f"lo_{TAG}_vol"].mean() / R.ls_vol.mean()
    assert 0.9 < ratio < 1.3, (
        f"leg/book volatility ratio {ratio:.2f}: the leg is not struck at the "
        "exposure the comparison claims")


def test_no_financing_is_owed_at_the_matched_exposure():
    """Financing is charged on max(0, long market value - 1). The whole basis
    of the prose's exemption is that this is zero at a gross of one."""
    pytest.importorskip("pandas")
    from dataclasses import replace
    import sys
    sys.path.insert(0, str(ROOT))
    from src.config import BACKTEST
    from src import evaluation as ev_mod
    cfg = replace(BACKTEST, **ev_mod.REALISTIC, gross_leverage_cap=1.0)
    assert max(0.0, cfg.gross_leverage_cap - 1.0) == 0.0
    assert cfg.financing_spread_bps_yr > 0, (
        "financing is switched off entirely, so the exemption the prose claims "
        "at a gross of one is vacuous rather than earned")


def _stated(pattern: str) -> list[float]:
    m = re.search(pattern, _prose())
    assert m, f"sec:con-legs no longer states {pattern!r}"
    return [float(g) for g in m.groups()]


def test_prose_net_sharpe_range_matches_the_artifact():
    R = _table()
    lo, hi = _stated(r"net Sharpe ratio runs between \$\+([\d.]+)\$ and\s*\n?\$\+([\d.]+)\$")
    assert round(R[f"lo_{TAG}_net_sr"].min(), 3) == lo
    assert round(R[f"lo_{TAG}_net_sr"].max(), 3) == hi


def test_prose_book_net_sharpe_range_matches_the_artifact():
    R = _table()
    lo, hi = _stated(r"against between \$\+([\d.]+)\$ and \$\+([\d.]+)\$ for the")
    assert round(R.ls_net_sr.min(), 3) == lo
    assert round(R.ls_net_sr.max(), 3) == hi


def test_prose_cost_levels_match_the_artifact():
    R = _table()
    lo_total = (R[f"lo_{TAG}_cost_bps"] + R[f"lo_{TAG}_entry_bps"]).mean()
    stated_lo, stated_ls = _stated(r"pays about \$(\d+)\$ basis points a year against roughly \$(\d+)\$")
    assert round(lo_total) == stated_lo, (
        f"prose says {stated_lo} bp, artefact gives {lo_total:.1f}")
    assert round(R.ls_cost_bps.mean()) == stated_ls


def test_prose_entry_decomposition_matches_the_artifact():
    R = _table()
    total, entry, book_entry = _stated(
        r"Of the long leg's\s*\n?\$(\d+)\$, \$(\d+)\$ is the entry convention, which costs "
        r"the combined book only \$(\d+)\$")
    assert round((R[f"lo_{TAG}_cost_bps"] + R[f"lo_{TAG}_entry_bps"]).mean()) == total
    assert round(R[f"lo_{TAG}_entry_bps"].mean()) == entry
    assert round(R.ls_entry_bps.mean()) == book_entry
    assert entry < total, "the entry term cannot exceed the total it is part of"


def test_prose_pooled_gap_matches_the_artifact():
    R = _table()
    (stated,) = _stated(r"the combined book ahead by \$([\d.]+)\$ on average")
    assert round(R[f"net_gap_{TAG}"].mean(), 3) == stated


def test_prose_split_is_exactly_the_representation_axis():
    """The load-bearing claim: seven of twelve, and the five the long leg wins
    are exactly the five percentile cells."""
    R = _table()
    wins = R[R[f"net_gap_{TAG}"] > 0]
    losses = R[R[f"net_gap_{TAG}"] < 0]
    assert len(wins) == 7, f"combined book wins {len(wins)} of 12, prose says seven"
    assert set(losses.arm) == {"pct"}, (
        "the long leg wins a cell outside the percentile arm, so the split is no "
        "longer a statement about the representation")
    assert len(losses) == 5 and (losses.objective != "xgb").all()
    assert (R[f"gross_gap_{TAG}"] > 0).all(), "gross, the combined book must win everywhere"


def test_prose_win_ranges_match_the_artifact():
    R = _table()
    lo, hi = _stated(r"in all five inverse-normal cells, by\s*\n?between \$\+([\d.]+)\$ and \$\+([\d.]+)\$")
    neural_int = R[(R.arm == "int") & (R.objective != "xgb")][f"net_gap_{TAG}"]
    assert round(neural_int.min(), 3) == lo and round(neural_int.max(), 3) == hi
    lo, hi = _stated(r"five percentile cells, by between \$([\d.]+)\$ and \$([\d.]+)\$")
    # The tree control also sits in the percentile arm, and the combined book
    # wins it; "the five percentile cells" are the five neural ones.
    pct = -R[(R.arm == "pct") & (R.objective != "xgb")][f"net_gap_{TAG}"]
    assert round(pct.min(), 3) == lo and round(pct.max(), 3) == hi


def test_prose_market_betas_match_the_artifact():
    R = _table()
    assert 0.95 < R[f"lo_{TAG}_mkt_beta"].mean() < 1.05, (
        "the leg's market beta is no longer 'essentially one'")
    assert round(R.ls_mkt_beta.mean(), 1) == 0.1, (
        "the book's market beta is no longer the 0.1 the prose states")

"""A dissociation is a claim about a difference, so it must be tested as one.

`tab:rep-dissociation` tests each step of the decomposition against zero and
used to read a double dissociation off which of those rows carried stars. That
is a comparison of significances: two nearly equal estimates land on opposite
sides of a threshold whenever their standard errors differ, which is exactly
the situation on the return column, where the steps are +1.68% and +1.95%.

The table now carries a fourth row testing the difference between the two steps
directly. These guards keep it honest: it must exist, it must carry a p-value in
every column, and it must agree with the rows above on the arithmetic it claims
to summarise.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "outputs" / "reports" / "pooling_inference.json"
TABLE = ROOT / "thesis" / "master_thesis" / "tables" / "rep_dissociation.tex"
COLUMNS = ("ic_mean", "ic_var", "ret", "vol")


def _dis():
    if not ARTIFACT.exists():
        pytest.skip("pooling_inference.json not built; run scripts/build_pooling_tables.py")
    d = json.loads(ARTIFACT.read_text(encoding="utf-8"))["dissociation"]
    if "gap" not in d:
        pytest.fail("dissociation block carries no 'gap': the difference between the "
                    "two steps is untested, so the table supports no dissociation")
    return d


def test_every_column_of_the_contrast_row_carries_a_p_value():
    gap = _dis()["gap"]
    for c in COLUMNS:
        assert c in gap, f"contrast row missing column {c}"
        p = gap[c].get("p")
        assert p is not None and 0.0 <= p <= 1.0, f"{c}: p-value absent or out of range"
        assert gap[c].get("se", 0.0) > 0.0, f"{c}: non-positive standard error"


def test_level_contrasts_reconcile_with_the_rows_above():
    """shape - scale, as printed, must be the difference of the two step rows.

    Tolerance is loose because the contrast is estimated on the intersection of
    all three arms while each step uses its own pairwise intersection, so the
    samples need not be identical.
    """
    d = _dis()
    gap = d["gap"]
    assert gap["ret"]["d"] * 100 == pytest.approx(
        (d["shape"]["ret"]["d_ann"] - d["scale"]["ret"]["d_ann"]) * 100, abs=5e-3), (
        "return contrast contradicts the two step rows it summarises")
    assert gap["ic_mean"]["d"] == pytest.approx(
        d["shape"]["ic_mean"]["d"] - d["scale"]["ic_mean"]["d"], abs=5e-5), (
        "mean-IC contrast contradicts the two step rows it summarises")


def test_dispersion_contrasts_reconcile_with_the_rows_above():
    d = _dis()
    gap = d["gap"]
    for gap_key, step_key in (("ic_var", "ic_var"), ("vol", "vol")):
        implied = d["shape"][step_key]["log_ratio"] - d["scale"][step_key]["log_ratio"]
        assert gap[gap_key]["log_ratio"] == pytest.approx(implied, abs=5e-3), (
            f"{gap_key} contrast contradicts the two step rows it summarises")


def test_the_table_prints_the_contrast_row():
    """The row has to reach the manuscript, not just the artefact."""
    if not TABLE.exists():
        pytest.skip("rep_dissociation.tex not built")
    body = TABLE.read_text(encoding="utf-8")
    assert "Shape $-$ scale" in body, (
        "rep_dissociation.tex has no contrast row; the table would again invite a "
        "dissociation to be read off the pattern of stars")


def test_the_return_channel_contrast_is_not_silently_significant():
    """Guard on the substantive claim the prose now makes.

    The manuscript states that the two steps are separated on dispersion and not
    on the means. If a future re-run resolved the return gap, the prose would be
    wrong in the other direction and would need rewriting rather than keeping.
    """
    gap = _dis()["gap"]
    if gap["ret"]["p"] < 0.05:
        pytest.fail(
            f"the return-channel gap now clears 5% (p={gap['ret']['p']:.3f}); "
            "ch5 sec:rep-channels, the abstract and ch9 all state that it does not")

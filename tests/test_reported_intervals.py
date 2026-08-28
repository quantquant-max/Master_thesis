"""One number must not carry two intervals, and no table may roll its own estimator.

`tab:weight-contrast` used to compute its own confidence interval inside
`build_chapter_tables.weight_contrast_table`: a NON-circular moving-block
bootstrap returning a raw percentile, both of which `sec:data-inference` names
as the wrong choice, at 2000 replications with the block length hardcoded to
six. Because the traded decile under inverse-volatility sizing IS the primary
endpoint's own series, the table then printed a second and different 95%
interval for the headline contrast, under a caption asserting the row
reproduces `tab:rep-delta`.

Two guards follow. The first is arithmetic: the two tables must now agree to the
digit on the row they share. The second is structural: the shipped table sources
must not contain a private percentile-interval construction again, which is the
defect rather than its symptom.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "thesis" / "master_thesis" / "tables"
INFERENCE = ROOT / "outputs" / "reports" / "results_inference.json"

# The row tab:weight-contrast shares with the primary endpoint.
HEADLINE_WIDTH = "10"


def _weight_contrast_rows():
    p = TABLES / "weight_contrast.tex"
    if not p.exists():
        pytest.skip("weight_contrast.tex not built")
    rows = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if "\\\\" not in line or "textbf" in line or "%" not in line.split("&")[0]:
            continue
        f = [c.strip() for c in line.replace("\\\\", "").split("&")]
        if len(f) == 5:
            rows[f[0].replace("\\%", "").strip()] = f
    return rows


def _interval(cell: str) -> tuple[float, float]:
    lo, hi = re.findall(r"[-+]?\d*\.\d+", cell)[:2]
    return float(lo), float(hi)


def test_weight_contrast_decile_reproduces_the_primary_endpoint():
    """The caption claims exact reproduction; this is that claim as a test."""
    if not INFERENCE.exists():
        pytest.skip("results_inference.json not built")
    rows = _weight_contrast_rows()
    assert HEADLINE_WIDTH in rows, f"no {HEADLINE_WIDTH}% row in weight_contrast.tex"
    row = rows[HEADLINE_WIDTH]
    delta = float(re.findall(r"[-+]?\d*\.\d+", row[3])[0])   # inverse-vol column
    lo, hi = _interval(row[4])

    pri = (json.loads(INFERENCE.read_text(encoding="utf-8"))
           ["representation"]["gross"]["primary"]["pooled_shape"])
    # Both tables print to three decimals, so agreement is asserted there.
    assert delta == pytest.approx(pri["delta_sharpe"], abs=5e-4), (
        "weight-contrast decile disagrees with tab:rep-delta on the point estimate")
    assert (lo, hi) == (pytest.approx(pri["ci_low"], abs=5e-4),
                        pytest.approx(pri["ci_high"], abs=5e-4)), (
        f"tab:weight-contrast prints [{lo}, {hi}] for the headline contrast while "
        f"tab:rep-delta prints [{pri['ci_low']:.3f}, {pri['ci_high']:.3f}]; one "
        "number must not carry two intervals")


def test_no_table_builder_constructs_its_own_percentile_interval():
    """Raw percentile endpoints are what sec:data-inference rejects by name.

    `src.inference` owns the two legitimate uses (the studentised pivot's own
    quantile, and the circular-block log-variance ratio), so the check is scoped
    to the shipped table builders.
    """
    offenders = []
    for p in sorted((ROOT / "scripts").glob("build_*.py")):
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"np\.percentile\([^)]*(2\.5|97\.5|\[\s*2\.5)", line):
                offenders.append(f"{p.name}:{i}: {line.strip()}")
    assert not offenders, (
        "table builder computes its own percentile interval; route it through "
        "src.inference instead:\n  " + "\n  ".join(offenders))


def test_reported_interval_endpoints_are_ordered():
    """Cheap guard against a sign or ordering slip in any interval the table prints."""
    for width, row in _weight_contrast_rows().items():
        for col in (2, 4):
            lo, hi = _interval(row[col])
            assert lo < hi, f"{width}% column {col}: interval endpoints out of order"

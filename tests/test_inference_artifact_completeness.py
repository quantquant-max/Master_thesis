"""Every pooled contrast the study reports must ship its uncertainty with it.

This gate exists because of a specific defect. The convergence-matched rows of
`tab:controls` were pooled by averaging the per-objective point estimates and
were written out with no standard error, no interval and no p-value, while the
caption above them advertised Ledoit-Wolf standard errors and studentised
intervals. They were the only pooled contrasts in the study without them, and a
panel that reports three bare numbers invites a no-difference reading it cannot
support.

The check is structural rather than numeric: it walks the shipped inference
artefact and asserts that anything recording a pooled `delta_sharpe` also
records the four fields that make it readable. It therefore fails on a NEW
pooled quantity added without inference, not merely on the one that prompted it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "outputs" / "reports" / "results_inference.json"

REQUIRED = ("se", "ci_low", "ci_high", "p_studentised")


def _load():
    if not ARTIFACT.exists():
        pytest.skip("results_inference.json not built; run scripts/build_result_tables.py")
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def _pooled_records(node, path=""):
    """Yield (path, dict) for every pooled contrast in the artefact."""
    if isinstance(node, dict):
        is_pooled = path.split("/")[-1] == "pooled" or "/pooled/" in path
        if is_pooled and "delta_sharpe" in node:
            yield path, node
        for k, v in node.items():
            yield from _pooled_records(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _pooled_records(v, f"{path}[{i}]")


def test_every_pooled_contrast_carries_its_uncertainty():
    found = list(_pooled_records(_load()))
    assert found, "no pooled contrasts found; the artefact layout changed"
    missing = {
        p: [f for f in REQUIRED if node.get(f) is None]
        for p, node in found
        if any(node.get(f) is None for f in REQUIRED)
    }
    assert not missing, f"pooled rows without inference: {missing}"


def test_pooled_intervals_are_ordered_and_bracket_nothing_impossible():
    for path, node in _pooled_records(_load()):
        lo, hi = node["ci_low"], node["ci_high"]
        assert np.isfinite(lo) and np.isfinite(hi), f"{path}: non-finite interval"
        assert lo < hi, f"{path}: interval endpoints out of order"
        assert 0.0 <= node["p_studentised"] <= 1.0, f"{path}: p outside [0, 1]"
        assert node["se"] > 0.0, f"{path}: non-positive standard error"


def test_convergence_matched_panel_is_reported_in_both_regimes():
    """tab:controls Panel B was gross-only while the study leads on net."""
    cm = _load().get("controls", {}).get("convergence_matched", {})
    if "skipped" in cm:
        pytest.skip("convergence-matched cells not run")
    pooled = cm.get("pooled", {})
    for regime in ("gross", "net"):
        assert regime in pooled, f"convergence-matched panel missing {regime}"
        for step in ("repr", "scale", "shape"):
            assert step in pooled[regime], f"{regime} panel missing {step}"


def test_split_shift_is_present_and_consistent_with_the_two_steps():
    """The shift must equal the change in (shape - scale) implied by the panel.

    This is the arithmetic identity the row is built on, so it is the cheapest
    guard against the shift being estimated on a different sample or a different
    sign convention from the steps beside it.
    """
    cm = _load().get("controls", {}).get("convergence_matched", {})
    if "skipped" in cm:
        pytest.skip("convergence-matched cells not run")
    shift, pooled = cm.get("split_shift", {}), cm.get("pooled", {})
    assert shift, "split_shift missing from the convergence-matched block"
    for regime in ("gross", "net"):
        rec = shift[regime]
        step = pooled[regime]
        gap_cm = step["shape"]["delta_sharpe"] - step["scale"]["delta_sharpe"]
        gap_fx = (step["shape"]["delta_sharpe_fixed_budget"]
                  - step["scale"]["delta_sharpe_fixed_budget"])
        # Tolerance is loose: the shift is estimated on the intersection of the
        # two schedules' dates, which need not equal either panel's own sample.
        assert rec["shift"] == pytest.approx(gap_cm - gap_fx, abs=5e-3), (
            f"{regime}: shift {rec['shift']:+.4f} contradicts the panel's own "
            f"steps ({gap_cm - gap_fx:+.4f})")
        assert rec["se"] > 0.0 and rec["ci_low"] < rec["ci_high"]

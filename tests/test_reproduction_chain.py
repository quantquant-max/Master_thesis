"""Every shipped table and figure must be produced by the reproduction chain.

`scripts/run_thesis.py` is the one command an external reader runs. If a table
the manuscript `\\input`s is written by a script that is not in that chain, the
reproduction silently omits it and whatever is already on disk survives -- which
is exactly how `tab:endpoint-sensitivity` came to print figures from an earlier
run while every other net table had been rebuilt. Four artefacts were in that
state: `app_activation`, `endpoint_sensitivity`, `fig_encodings` and
`fig_wfcv_schedule`, all written by scripts outside the plan.

The check is structural rather than behavioural on purpose: it costs a
millisecond and it fails at the moment a new builder is added without being
wired in, which is the moment the mistake is cheap to fix.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "thesis" / "master_thesis"
PLAN = ROOT / "scripts" / "run_thesis.py"


def _manuscript_sources() -> list[Path]:
    return [TEX / "main.tex"] + sorted((TEX / "chapters").glob("*.tex"))


def _required() -> tuple[set[str], set[str]]:
    """(table stems, figure stems) the manuscript actually pulls in."""
    tables: set[str] = set()
    figures: set[str] = set()
    for p in _manuscript_sources():
        s = p.read_text(encoding="utf-8", errors="replace")
        tables |= set(re.findall(r"\{tables/([A-Za-z0-9_]+)\}", s))
        tables |= set(re.findall(r"tables/([A-Za-z0-9_]+)\.tex", s))
        figures |= set(re.findall(r"figures/([A-Za-z0-9_]+)", s))
    return tables, figures


def _chain_scripts() -> list[str]:
    plan = PLAN.read_text(encoding="utf-8")
    return sorted(set(re.findall(r'"(scripts/[A-Za-z0-9_]+\.py)"', plan)))


def _chain_source() -> str:
    out = []
    for rel in _chain_scripts():
        p = ROOT / rel
        if p.exists():
            out.append(p.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(out)


@pytest.fixture(scope="module")
def chain() -> str:
    return _chain_source()


def test_every_script_named_in_the_chain_exists():
    missing = [s for s in _chain_scripts() if not (ROOT / s).exists()]
    assert not missing, f"run_thesis.py names scripts that are not on disk: {missing}"


def test_every_input_table_has_a_producer_in_the_chain(chain):
    tables, _ = _required()
    assert tables, "parsed no tables out of the manuscript; the regex has drifted"
    orphans = sorted(t for t in tables if t not in chain)
    assert not orphans, (
        "the manuscript inputs these tables but no script in run_thesis.py writes "
        f"them, so a clean reproduction leaves whatever is on disk in place: {orphans}"
    )


def test_every_included_figure_has_a_producer_in_the_chain(chain):
    _, figures = _required()
    assert figures, "parsed no figures out of the manuscript; the regex has drifted"
    orphans = sorted(f for f in figures if f not in chain)
    assert not orphans, (
        "the manuscript includes these figures but no script in run_thesis.py "
        f"writes them: {orphans}"
    )


def test_no_shipped_table_is_unreferenced():
    """The converse: a table on disk that nothing inputs is dead weight, and is
    usually the residue of a section that was cut."""
    tables, _ = _required()
    on_disk = {p.stem for p in (TEX / "tables").glob("*.tex")}
    unreferenced = sorted(on_disk - tables)
    assert not unreferenced, (
        f"tables/ carries files the manuscript never inputs: {unreferenced}"
    )


def test_no_shipped_figure_is_unreferenced():
    _, figures = _required()
    on_disk = {p.stem for p in (TEX / "figures").glob("*.pdf")}
    unreferenced = sorted(on_disk - figures)
    assert not unreferenced, (
        f"figures/ carries files the manuscript never includes: {unreferenced}"
    )

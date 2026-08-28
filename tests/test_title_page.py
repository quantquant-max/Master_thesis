"""The title page carries the elements the faculty expects, and no placeholder.

The repository URL is defined once as `\\repourl` and printed twice: on the
title page under the disclaimer, and in `sec:meth-repro`. A placeholder that
survives to submission would appear on page one of the document and resolve to
nothing, which is worse than omitting the link entirely -- so it fails here
rather than shipping quietly.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "thesis" / "master_thesis" / "main.tex"
CH4 = ROOT / "thesis" / "master_thesis" / "chapters" / "ch4_methodology.tex"


def _main() -> str:
    if not MAIN.exists():
        pytest.skip("main.tex not present")
    return MAIN.read_text(encoding="utf-8")


def test_repository_url_is_not_a_placeholder():
    m = re.search(r"\\urldef\{\\repourl\}\\url\{([^}]*)\}", _main())
    assert m, "\\repourl is no longer defined in main.tex"
    url = m.group(1)
    assert "CHANGE-ME" not in url, (
        f"the title page still prints the placeholder repository URL ({url}); "
        "set \\repourl in main.tex to the published repository")
    assert url.startswith("https://"), f"repository URL is not https: {url}"
    assert " " not in url, f"repository URL contains a space: {url}"


def test_title_page_carries_the_expected_elements():
    """Programme, both examiners, the submission date and the disclaimer."""
    t = _main()
    for needle, what in (
        (r"MSc in Finance, Asset \& Risk Management", "the programme"),
        (r"Supervisor: Marc-Aur\`ele Divernois", "the supervisor"),
        (r"Expert: Flavio Simoes da Silva", "the expert"),
        (r"23.08.2026", "the submission date"),
        (r"\textbf{Disclaimer:}", "the institutional disclaimer"),
        (r"\repourl}}", "the repository link"),
    ):
        assert needle in t, f"the title page no longer carries {what}"


def test_the_repository_is_also_cited_where_reproducibility_is_described():
    if not CH4.exists():
        pytest.skip("ch4 not present")
    assert r"at \repourl." in CH4.read_text(encoding="utf-8"), (
        "sec:meth-repro no longer points at the repository, so the link exists "
        "only on the title page")


def test_the_date_is_fixed_rather_than_todays():
    """`\\today` on a submitted thesis silently re-dates itself on every
    recompile, including on the examiner's machine."""
    t = _main()
    date_block = t[t.find(r"\date{"):t.find(r"\begin{document}")]
    assert r"\today" not in date_block, (
        "the title page still uses \\today; the submission date must be fixed")

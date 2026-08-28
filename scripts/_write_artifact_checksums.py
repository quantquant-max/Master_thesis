"""Write deterministic SHA-256 checksums for the code, configs, shipped artifacts, and thesis assets.

Run after a full reproduction, or to re-freeze after a deliberate edit. The
manifest covers everything that determines or constitutes the reported
results: the runtime code, every config, the test suite, the bridge
provenance record, the shipped reporting tier under outputs/reports, and the
manuscript source with its generated tables and figures.
`scripts/_validate_repository.py` re-verifies the manifest against the tree,
so a clone can prove it holds exactly the cited artifacts.

The untracked bridge parquet is deliberately absent from the ledger: its
exact-reproduction check is `scripts/build_ibes_bridge.py` against the
tracked .meta.json counts, and parquet bytes vary with the writer version,
so a byte hash would false-fail a faithful rebuild.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts" / "SHA256SUMS.txt"
PROVENANCE = ROOT / "artifacts" / "CODE_PROVENANCE.txt"

REPORTS = ROOT / "outputs" / "reports"
# Transient run-state files at the top of outputs/reports that never ship.
_TRANSIENT = {
    ".sweep.lock", ".sweep.lock.info", ".thesis_run.pid",
    "_launch_thesis.cmd", "_monitor_thesis.ps1",
    "latest_run.json", "sweep_progress.json",
}


def _shipped_reports() -> list[Path]:
    """The frozen reporting tier: everything under outputs/reports except the
    per-seed score bulk and fold checkpoints (regenerated only by retraining),
    logs other than the cited sweep's training console, and transient
    lock/progress state. These exclusions must stay in lockstep with the
    outputs block of .gitignore: the ledger freezes exactly what ships.
    """
    keep: list[Path] = []
    for path in REPORTS.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(REPORTS)
        if "_checkpoint" in rel.parts:
            continue
        if rel.name == "per_seed_scores.parquet":
            continue
        if rel.suffix == ".log" and rel.as_posix() != "sweep_console.log":
            continue
        if len(rel.parts) == 1 and rel.name in _TRANSIENT:
            continue
        keep.append(path)
    return keep


def _digest(path: Path) -> str:
    """SHA-256; text is hashed over LF-normalised bytes.

    The ledger must survive the CRLF/LF differences between a Windows
    working tree, git's blob normalisation, and the exported archive. Text
    (no NUL in the first 8000 bytes -- git's own heuristic) is therefore
    normalised to LF before hashing; on the LF trees that actually ship the
    normalisation is the identity, so a plain sha256sum of an archive file
    still matches the ledger. Binary formats are hashed raw.
    """
    payload = path.read_bytes()
    if b"\0" not in payload[:8000]:
        payload = payload.replace(b"\r\n", b"\n")
    return hashlib.sha256(payload).hexdigest()


def _code_provenance() -> str:
    """Whether each stored cell was produced by the code that ships beside it.

    A cell records the code digest it ran under. When the code has moved since,
    the numbers in that cell were computed by a program the reader does not
    have, and the package should say so rather than leave it to be discovered.
    Cells written before the digest existed are reported as such: their byte
    hashes cannot be compared against an AST digest, so no claim is made.
    """
    import json
    sys.path.insert(0, str(ROOT))
    import run_backtest as rb

    current = rb._code_hashes()
    runs = ROOT / "outputs" / "reports" / "runs"
    matched, drifted, undated, detail = [], [], [], {}
    for meta_path in sorted(runs.glob("*/metadata.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        stored = meta.get("code_hashes")
        name = meta_path.parent.name
        if not stored:
            undated.append(name)
            continue
        moved = sorted(k for k in set(stored) | set(current)
                       if stored.get(k) != current.get(k))
        (drifted if moved else matched).append(name)
        if moved:
            detail[name] = moved

    out = ["# Code provenance of the stored cells",
           "#",
           "# Each cell records the digest of the pipeline modules it ran under.",
           "# This file states, for the code shipping in this package, whether that",
           "# digest still matches. Comments and docstrings are excluded from the",
           "# digest, so only a change of program is reported.",
           "#",
           f"cells_matching_shipped_code {len(matched)}",
           f"cells_predating_shipped_code {len(drifted)}",
           f"cells_without_a_code_digest {len(undated)}",
           ""]
    for name in drifted:
        out.append(f"drifted {name} {' '.join(detail[name])}")
    for name in undated:
        out.append(f"no-digest {name}")
    return "\n".join(out) + "\n"


def main() -> None:
    PROVENANCE.parent.mkdir(parents=True, exist_ok=True)
    PROVENANCE.write_text(_code_provenance(), encoding="ascii")
    print(f"wrote code provenance to {PROVENANCE}")

    paths = _shipped_reports()
    paths.extend((ROOT / "configs").glob("**/*.yaml"))
    paths.extend((ROOT / "src").glob("**/*.py"))
    paths.extend((ROOT / "scripts").glob("*.py"))
    paths.extend((ROOT / "tests").glob("*.py"))
    paths.append(ROOT / "data" / "ibes_ticker_bridge.meta.json")
    # The manuscript root also holds ignored working documents (maincheck.tex
    # scans the same chapters under a throwaway jobname); freezing one would
    # fail the validator on a clone that rightly lacks it.
    paths.extend(
        p
        for p in (ROOT / "thesis" / "master_thesis").glob("*.tex")
        if p.name == "main.tex"
    )
    paths.extend((ROOT / "thesis" / "master_thesis").glob("*.bib"))
    paths.extend((ROOT / "thesis" / "master_thesis" / "chapters").glob("*.tex"))
    paths.extend((ROOT / "thesis" / "master_thesis" / "tables").glob("*.tex"))
    paths.extend((ROOT / "thesis" / "master_thesis" / "figures").glob("*.pdf"))
    paths.extend(
        [
            ROOT / "README.md",
            ROOT / "MANIFEST.md",
            ROOT / "LICENSE",
            ROOT / "data" / "README.md",
            ROOT / "pytest.ini",
            ROOT / "requirements.txt",
            ROOT / "run_backtest.py",
            PROVENANCE,
            ROOT / "thesis" / "master_thesis" / "main.pdf",
        ]
    )
    files = sorted(set(path for path in paths if path.is_file()))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{_digest(path)}  {path.relative_to(ROOT).as_posix()}" for path in files]
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"wrote {len(lines)} checksums to {OUTPUT}")


if __name__ == "__main__":
    main()

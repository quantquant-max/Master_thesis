"""Rebuild the reporting layer after a change to the traded-width grid.

Adding a width does not require retraining anything. `scores.parquet` is the
model output and the whole width x scheme x regime surface below it is a
deterministic replay of that vector, so a new fraction costs one replay pass and
the reporting steps that consume it. `scripts/run_thesis.py` does the same work
as part of the full reproduction; this script is the subset, for use when the
runs on disk are already the ones the manuscript cites.

Steps, in order:

  replay_evaluation    recompute every run's grid at the current DEFAULT_WIDTHS
                       and rewrite summary.json and evaluation_series.parquet
  aggregate_sweep      cross-run aggregation
  build_result_tables  tidy tables + the three inference tiers, including the
                       width family, which gains one contrast per objective
  build_chapter_tables the width table and everything else in chapters 5 to 8
  build_capacity       capacity is width-indexed
  build_figures        the width panels

The ordering-quality and pooling tables are not rebuilt: both are computed at
the headline fraction only and no width enters them.

Usage:  python scripts/refresh_width_grid.py [--dry-run]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import DEFAULT_WIDTHS   # noqa: E402

RUNS = ROOT / "outputs" / "reports" / "runs"

STEPS = [
    ("replay evaluation surfaces", ["scripts/replay_evaluation.py"]),
    ("cross-run aggregation", ["scripts/aggregate_sweep.py"]),
    ("result tables + inference", ["scripts/build_result_tables.py"]),
    ("chapter tables", ["scripts/build_chapter_tables.py"]),
    ("capacity analysis", ["scripts/build_capacity.py"]),
    ("figures", ["scripts/build_figures.py"]),
]


def preflight() -> list[str]:
    """Refuse to run in states that would silently produce a stale surface."""
    problems: list[str] = []

    # The replay reads DEFAULT_WIDTHS. Running this before the grid is widened
    # rebuilds exactly what is already on disk and looks like success.
    if 0.20 not in tuple(DEFAULT_WIDTHS):
        problems.append(
            "src/evaluation.py DEFAULT_WIDTHS does not contain 0.20, so the "
            "replay would reproduce the existing four-width surface. Widen the "
            "grid first.")

    # A run still being written has a scores.parquet but no summary.json, and
    # the replay would either skip it or read a partial file.
    incomplete = [d.name for d in sorted(RUNS.glob("*"))
                  if d.is_dir() and (d / "scores.parquet").exists()
                  and not (d / "summary.json").exists()]
    if incomplete:
        problems.append(
            f"{len(incomplete)} run directory(ies) hold scores without a "
            f"summary.json, so training is still in flight: "
            f"{', '.join(incomplete[:4])}. Wait for the sweep to finish.")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan and the preflight result, run nothing")
    args = ap.parse_args()

    print(f"width grid: {tuple(DEFAULT_WIDTHS)}")
    problems = preflight()
    if problems:
        print("\nPREFLIGHT FAILED")
        for p in problems:
            print(f"  - {p}")
        if not args.dry_run:
            return 1

    print(f"\n{len(STEPS)} steps:")
    for i, (label, argv) in enumerate(STEPS, 1):
        print(f"  {i}. {label:32s} {' '.join(argv)}")
    if args.dry_run:
        return 0

    t0 = time.time()
    for i, (label, argv) in enumerate(STEPS, 1):
        print(f"\n=== [{i}/{len(STEPS)}] {label} ===", flush=True)
        t = time.time()
        r = subprocess.run([sys.executable, *argv], cwd=ROOT)
        if r.returncode != 0:
            print(f"\nFAILED at step {i} ({label}) with exit {r.returncode}; "
                  f"nothing after it has run.")
            return r.returncode
        print(f"    done in {time.time() - t:.0f}s", flush=True)
    print(f"\nreporting layer rebuilt in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

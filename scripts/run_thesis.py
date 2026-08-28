"""One-command thesis reproduction.

Reads the mode config (configs/sweep.yaml by default), then runs the whole
chain in order:

  1. CONFIGS    regenerate every cell config from the templates and verify
                the design invariants (generator + verifier fail together).
  2. TRAINING   the 12-cell representation sweep (+5 placebo cells when
                enabled), the linear anchors, and the convergence-matched
                robustness cells. Each family runs through its own
                restartable driver; completed cells are skipped.
  3. REPORTING  cross-run aggregation and inference, replayed evaluation
                surfaces (every width x scheme x regime cell and both legs),
                result and ordering tables, the gross-to-net cost bridge,
                capacity, seed uncertainty, chapter tables, figures, and the
                feature appendix.
  4. FREEZE     (optional) the SHA-256 provenance ledger.

Any step failing stops the chain with a non-zero exit: a partial reproduction
must never look like a complete one.

Run:  python scripts/run_thesis.py [--config configs/sweep.yaml] [--dry-run]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "sweep.yaml"


def load_modes(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    sweep = cfg.get("sweep", {}) or {}
    reporting = cfg.get("reporting", {}) or {}
    known_sweep = {"placebo", "convergence_matched", "linear", "skip_existing", "fast"}
    known_rep = {"enabled", "freeze_checksums"}
    unknown = sorted(set(sweep) - known_sweep) + sorted(set(reporting) - known_rep)
    if unknown:
        raise ValueError(f"unknown keys in {path.name}: {unknown}")
    return {
        "placebo": bool(sweep.get("placebo", True)),
        "convergence_matched": bool(sweep.get("convergence_matched", True)),
        "linear": bool(sweep.get("linear", True)),
        "skip_existing": bool(sweep.get("skip_existing", True)),
        "fast": bool(sweep.get("fast", False)),
        "report": bool(reporting.get("enabled", True)),
        "freeze": bool(reporting.get("freeze_checksums", False)),
    }


def build_plan(modes: dict) -> list[tuple[str, list[str]]]:
    """(label, argv) steps, in execution order."""
    py = sys.executable
    steps: list[tuple[str, list[str]]] = []

    # 1. Configs: regenerate + verify. The generator wipes only its own files;
    # the linear and convergence configs are derived from the freshly written
    # sweep cells, so ordering matters.
    gen = [py, "scripts/generate_representation_sweep.py"]
    if modes["placebo"]:
        gen.append("--placebo")
    steps.append(("configs: representation sweep", gen))
    steps.append(("configs: linear anchors",
                  [py, "scripts/generate_linear_benchmark_configs.py"]))
    cmgen = [py, "scripts/generate_convergence_robustness_configs.py"]
    if modes["placebo"]:
        cmgen.append("--placebo")
    steps.append(("configs: convergence robustness", cmgen))
    steps.append(("configs: verify design invariants",
                  [py, "scripts/verify_representation_sweep.py"]))
    steps.append(("configs: repository boundary",
                  [py, "scripts/_validate_repository.py"]))
    # Data-side invariants, checked before any cell is trained on the panel:
    # panel integrity, the return cross-check, opening-price provenance,
    # universe size and the feature surface. Each exits non-zero on a hard
    # violation, so a corrupted cache stops the chain rather than reaching the
    # tables.
    if not modes["fast"]:
        steps.append(("data: rebuilt-pipeline invariants",
                      [py, "scripts/verify_rebuilt_pipeline.py"]))
        steps.append(("data: delisting policy vs the vendor archive",
                      [py, "scripts/validate_delisting_policy.py"]))
        steps.append(("data: pre-imputation feature quality",
                      [py, "scripts/audit_feature_quality.py"]))

    # 2. Training.
    arms = ["int", "pct"] + (["pct_scaled"] if modes["placebo"] else [])
    sweep_cmd = [py, "scripts/run_sweep.py", "--arms", *arms, "--no-aggregate"]
    if modes["fast"]:
        sweep_cmd.append("--fast")
    steps.append(("train: representation sweep", sweep_cmd))
    if modes["linear"] and not modes["fast"]:
        lin = [py, "scripts/run_linear_benchmark.py"]
        if modes["skip_existing"]:
            lin.append("--skip-existing")
        steps.append(("train: linear anchors", lin))
    if modes["convergence_matched"] and not modes["fast"]:
        cm = [py, "scripts/run_convergence_robustness.py"]
        if modes["skip_existing"]:
            cm.append("--skip-existing")
        steps.append(("train: convergence robustness", cm))

    # 3. Reporting (skipped in fast mode: single-seed numbers are plumbing
    # smoke, not results, and must never populate manuscript tables).
    if modes["report"] and not modes["fast"]:
        # The 12-1 momentum benchmark is an evaluation-only cell: its scores
        # are a fixed rule computed from the panel, and the replay step below
        # carries it through the identical pipeline and seeds its summary.
        steps.append(("report: momentum benchmark scores",
                      [py, "scripts/build_momentum_benchmark.py"]))
        steps.append(("report: cross-run aggregation",
                      [py, "scripts/aggregate_sweep.py"]))
        steps.append(("report: replay evaluation surfaces",
                      [py, "scripts/replay_evaluation.py"]))
        # The two leg-level analyses the manuscript quotes directly: the 2025
        # episode anatomy of ch. 8 (all12_*.parquet) and the delevered
        # long-only comparison of ch. 6/9 (longonly_compare.parquet). They
        # replay the frozen scores like the step above, so they sit with it
        # rather than outside the chain where their artifacts could go missing.
        steps.append(("report: 2025 episode forensics",
                      [py, "scripts/episode_forensics.py"]))
        steps.append(("report: long-only comparison",
                      [py, "scripts/long_only_comparison.py"]))
        steps.append(("report: result tables + inference",
                      [py, "scripts/build_result_tables.py"]))
        steps.append(("report: ordering tables",
                      [py, "scripts/build_ordering_table.py"]))
        steps.append(("report: ordering latex",
                      [py, "scripts/build_ordering_latex.py"]))
        steps.append(("report: chapter tables (incl. cost bridge)",
                      [py, "scripts/build_chapter_tables.py"]))
        # Reads the frozen per-date series and the cost bridge that the step
        # above writes, so it must follow the chapter tables. It was outside
        # the chain until now, which is precisely why `tab:endpoint-sensitivity`
        # went stale while every other net table was rebuilt: a clean
        # reproduction never regenerated it.
        steps.append(("report: endpoint sensitivity sweep",
                      [py, "scripts/build_endpoint_sensitivity.py"]))
        # Quote coverage of the three spread tiers. Measured while the book is
        # formed, because the backtest sums the per-name charge away before any
        # artefact is written.
        steps.append(("report: spread tier coverage",
                      [py, "scripts/build_spread_coverage.py"]))
        # The pooling evidence licenses every pooled figure from chapter 6 onward,
        # so it regenerates with everything else rather than being carried over.
        # It is a no-op when the scale-matched cells were not run.
        steps.append(("report: dissociation + pooling tables",
                      [py, "scripts/build_pooling_tables.py"]))
        steps.append(("report: appendix tables",
                      [py, "scripts/build_appendix_tables.py"]))
        steps.append(("report: capacity analysis",
                      [py, "scripts/build_capacity.py"]))
        steps.append(("report: figures",
                      [py, "scripts/build_figures.py"]))
        # Design figures depend on no sweep output -- they are generated from
        # `src.rank_transforms` and `src.splits` directly -- but they are shipped
        # figures, so a reproduction that does not emit them is incomplete.
        steps.append(("report: design figures",
                      [py, "scripts/build_design_figures.py"]))
        steps.append(("report: seed uncertainty",
                      [py, "scripts/seed_uncertainty.py"]))
        steps.append(("report: feature appendix",
                      [py, "scripts/gen_feature_appendix.py"]))
        # Appendix B quotes this diagnostic's tail-decile gradient shares;
        # synthetic and seeded, it needs no data and writes
        # soft_rank_temperature.json so the numbers have an artifact.
        steps.append(("report: soft-rank temperature diagnostic",
                      [py, "scripts/_diagnose_soft_rank_temperature.py"]))
        # Appendix B's activation table. Like the diagnostic above it is a
        # property of the architecture at initialisation rather than of any fit,
        # so it needs no sweep output -- but it is a shipped table and belongs
        # in the chain that produces every shipped table.
        steps.append(("report: activation diagnostic",
                      [py, "scripts/build_activation_diagnostic.py"]))

    # 4. Provenance freeze.
    if modes["freeze"] and not modes["fast"]:
        steps.append(("freeze: SHA-256 provenance ledger",
                      [py, "scripts/_write_artifact_checksums.py"]))
    return steps


def hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:d}h{(s % 3600) // 60:02d}m{s % 60:02d}s"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG),
                    help="mode config (default: configs/sweep.yaml)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan without executing anything")
    args = ap.parse_args()

    modes = load_modes(Path(args.config))
    steps = build_plan(modes)

    print("=" * 78)
    print(f"THESIS REPRODUCTION  |  modes: "
          f"placebo={modes['placebo']}  cm={modes['convergence_matched']}  "
          f"linear={modes['linear']}  fast={modes['fast']}  "
          f"report={modes['report']}  freeze={modes['freeze']}")
    print("=" * 78)
    for i, (label, argv) in enumerate(steps, 1):
        print(f"  {i:2d}. {label}")
    print("=" * 78)
    if args.dry_run:
        return 0

    t0 = time.time()
    for i, (label, argv) in enumerate(steps, 1):
        print(f"\n[{i}/{len(steps)}] {label}", flush=True)
        code = subprocess.call(argv, cwd=str(ROOT))
        if code != 0:
            print(f"\nFAILED at step {i} ({label}), exit {code}; "
                  f"chain stopped after {hms(time.time() - t0)}. "
                  "Fix the step and re-run: completed training cells are "
                  "skipped, so no work is repeated.", flush=True)
            return code
    print(f"\nDONE: {len(steps)} steps in {hms(time.time() - t0)}.")
    print("Key outputs:")
    print("  outputs/reports/runs/<cell>/          per-run artifacts")
    print("  outputs/reports/sweep_aggregate.json  paired-contrast diagnostics")
    print("  outputs/reports/results_inference.json  primary/controls/exploratory")
    print("  outputs/reports/table_*.parquet       tidy result tables")
    print("  thesis/master_thesis/tables/*.tex     chapter tables (cost bridge, legs, ...)")
    print("  thesis/master_thesis/figures/*.pdf    manuscript figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())

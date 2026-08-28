"""Validate the clean repository boundary without running expensive experiments.

Checks that every file the published pipeline needs exists, that local imports
resolve, that the default config is the headline sweep cell, and — when a
provenance freeze exists — that the recorded checksums still match the tree.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]

LOSSES = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine")
ARMS = ("pct", "int")
LINEAR_STEMS = ("lin_ols", "lin_enet")

SWEEP_DIR = "configs/experiments/representation_sweep"
SWEEP_CONFIGS = tuple(
    f"{SWEEP_DIR}/mlp_{loss}__x_{arm}.yaml" for loss in LOSSES for arm in ARMS
) + tuple(
    f"{SWEEP_DIR}/xgb_ranknet__x_{arm}.yaml" for arm in ARMS
) + tuple(
    f"{SWEEP_DIR}/{stem}__x_{arm}.yaml" for stem in LINEAR_STEMS for arm in ARMS
)

# Convergence-matched robustness spec: every objective on both base arms. The
# scale-control arm is deliberately absent here for the same reason the sweep's
# placebo cells are: it is all-or-nothing and conditional on --placebo, so
# requiring it would fail a legitimate non-placebo reproduction.
CM_CONFIGS = tuple(
    f"configs/experiments/convergence_robustness/cm_mlp_{obj}__x_{arm}.yaml"
    for obj in LOSSES for arm in ARMS
)

REQUIRED = (
    "run_backtest.py",
    "requirements.txt",
    "pytest.ini",
    "README.md",
    "MANIFEST.md",
    "LICENSE",
    "configs/active.yaml",
    "configs/sweep.yaml",
    "configs/templates/mlp_base.yaml",
    "configs/templates/xgb_base.yaml",
    *SWEEP_CONFIGS,
    *CM_CONFIGS,
    # Core pipeline modules.
    "src/config.py",
    "src/data_loader.py",
    "src/auxiliary_data.py",
    "src/features.py",
    "src/labels.py",
    "src/splits.py",
    "src/panel_ops.py",
    "src/ff_factors.py",
    "src/rank_transforms.py",
    "src/backtest.py",
    "src/evaluation.py",
    "src/metrics.py",
    "src/inference.py",
    "src/factor_regression.py",
    "src/model_common.py",
    "src/model_neural_common.py",
    "src/model_mlp.py",
    "src/model_lm.py",
    "src/model_linear.py",
    "src/model_factory.py",
    # Config generation and verification.
    "scripts/generate_representation_sweep.py",
    "scripts/generate_linear_benchmark_configs.py",
    "scripts/generate_convergence_robustness_configs.py",
    "scripts/verify_representation_sweep.py",
    # Drivers.
    "scripts/run_thesis.py",
    "scripts/run_sweep.py",
    "scripts/run_linear_benchmark.py",
    "scripts/run_convergence_robustness.py",
    # Cross-run analysis and reporting.
    "scripts/aggregate_sweep.py",
    "scripts/replay_evaluation.py",
    "scripts/build_momentum_benchmark.py",
    "scripts/seed_uncertainty.py",
    "scripts/build_result_tables.py",
    "scripts/build_ordering_table.py",
    "scripts/build_ordering_latex.py",
    "scripts/build_chapter_tables.py",
    "scripts/build_pooling_tables.py",
    "scripts/build_appendix_tables.py",
    "scripts/refresh_width_grid.py",
    "scripts/build_capacity.py",
    "scripts/build_figures.py",
    "scripts/gen_feature_appendix.py",
    # Data-side tooling.
    "scripts/build_ibes_bridge.py",
    "scripts/rebuild_cache.py",
    "scripts/verify_rebuilt_pipeline.py",
    "scripts/validate_delisting_policy.py",
    # Provenance tooling.
    "scripts/_write_artifact_checksums.py",
    "scripts/_validate_repository.py",
    # Tracked bridge provenance record (see data/README.md). The bridge
    # parquet itself is deliberately NOT required: it carries licensed
    # CUSIPs, is never shipped, and is rebuilt locally by
    # scripts/build_ibes_bridge.py -- the pipeline raises a
    # FileNotFoundError naming that command when it is missing at run time.
    "data/README.md",
    "data/ibes_ticker_bridge.meta.json",
    # Manuscript source.
    "thesis/master_thesis/main.tex",
    "thesis/master_thesis/references.bib",
)



def _validate_local_imports() -> list[str]:
    failures: list[str] = []
    for path in sorted((ROOT / "src").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                target = ROOT / "src" / f"{node.module.split('.')[0]}.py"
                package = ROOT / "src" / node.module.split(".")[0] / "__init__.py"
                if not target.exists() and not package.exists():
                    failures.append(f"{path.relative_to(ROOT)} imports missing {node.module}")
    return failures


def _validate_checksums() -> list[str]:
    """Verify the provenance freeze when one exists.

    The manifest is written by `_write_artifact_checksums.py` after a full
    reproduction; before that point its absence is reported as a note, not a
    failure, so this validator remains usable on a freshly cleaned tree.
    """
    manifest = ROOT / "artifacts" / "SHA256SUMS.txt"
    if not manifest.exists():
        print("note: no artifacts/SHA256SUMS.txt (the repository does not ship a "
              "frozen artifact tree; reproducibility rests on rerunning run_thesis.py)")
        return []

    failures: list[str] = []
    for line in manifest.read_text(encoding="ascii").splitlines():
        expected, relative = line.split("  ", maxsplit=1)
        path = ROOT / relative
        if not path.exists():
            failures.append(f"checksum target missing: {relative}")
            continue
        payload = path.read_bytes()
        # Mirror the freeze's LF normalisation for text (NUL-free) files so
        # the ledger verifies identically on a Windows working tree, a
        # clone, and the exported archive.
        if b"\0" not in payload[:8000]:
            payload = payload.replace(b"\r\n", b"\n")
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected:
            failures.append(f"checksum mismatch: {relative}")
    return failures


def _validate_active_config() -> list[str]:
    """`configs/active.yaml` is the silent default when LMOM_CONFIG is unset.

    It must be byte-identical to the headline sweep cell so an accidental
    default run produces a thesis-consistent result rather than a hybrid
    specification nothing in the manuscript reports.
    """
    failures: list[str] = []
    active_path = ROOT / "configs" / "active.yaml"
    headline_path = ROOT / SWEEP_DIR / "mlp_lambdarankic__x_int.yaml"
    if not active_path.exists() or not headline_path.exists():
        return ["missing configs/active.yaml or the headline sweep cell"]
    if active_path.read_bytes() != headline_path.read_bytes():
        failures.append(
            "configs/active.yaml is not byte-identical to "
            f"{SWEEP_DIR}/mlp_lambdarankic__x_int.yaml; "
            "regenerate it by copying the headline cell"
        )
    active = yaml.safe_load(active_path.read_text(encoding="utf-8"))
    if active["model"]["kind"] != "mlp_lambdarank_ic":
        failures.append("active config is not the thesis MLP model")
    if active["features"]["model_feature_mode"] != "normal_score":
        failures.append("active config is not normal_score")
    if active["model"]["mlp"]["pair_sampling"] != "uniform":
        failures.append("active config does not use uniform pair sampling")
    return failures


def main() -> None:
    failures = [f"missing required file: {path}" for path in REQUIRED if not (ROOT / path).exists()]
    failures.extend(_validate_local_imports())
    failures.extend(_validate_checksums())
    failures.extend(_validate_active_config())

    if failures:
        raise SystemExit("FAIL:\n  " + "\n  ".join(failures))
    print("OK: clean thesis repository boundary")


if __name__ == "__main__":
    main()

"""Verify that only the representation axis varies across the sweep.

Covers the ten MLP cells and two tree controls written by
``generate_representation_sweep.py`` and the four linear-benchmark cells
written by ``generate_linear_benchmark_configs.py``: the linear cells must
differ from their neural template in the model block alone, so every
non-model invariant asserted here binds them too.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "experiments" / "representation_sweep"
LOSSES = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine")
ARMS = ("pct", "int")
# Optional scale-control arm (generator --placebo): all five cells or none.
PLACEBO_ARM = "pct_scaled"
LINEAR_STEMS = ("lin_ols", "lin_enet")
ARM_KEYS = {"model_feature_mode", "output_rank_modes"}

EXPECTED = {
    "pct": ("gaussian", ["gaussian"]),
    "int": ("normal_score", ["normal_score"]),
    PLACEBO_ARM: ("centered_scaled", ["centered_scaled"]),
}


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def strip_arm(config: dict) -> dict:
    out = copy.deepcopy(config)
    for key in ARM_KEYS:
        out["features"].pop(key, None)
    return out


def fail(message: str) -> None:
    print(f"FAIL: {message}")
    sys.exit(1)


# The invariants the generator stamps (see generate_representation_sweep.py).
# Asserted in EVERY cell, including the vendor and the execution keys: a base
# config that omits them must not be able to change either under a
# regeneration, and this verifier must not pass such a cell.
REQUIRED_PATHS = {
    "data_file": "../Data/crsp_daily_delistings_unprocessed.parquet",
    "data_source": "crsp_parquet",
    "ff_factors_daily_file": "../Data/F-F_Research_Data_5_Factors_2x3_daily.csv",
    "ff_momentum_daily_file": "../Data/F-F_Momentum_Factor_daily.csv",
}
REQUIRED_RESIDUAL_FACTORS = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]
REQUIRED_BACKTEST = {
    "gross_execution_lag_days": 0,
    "net_execution_lag_days": 1,
    "gross_return_convention": "close_to_close",
    "net_return_convention": "open_to_close",
    "min_side_names": 10,
    # Inert in training cells but recorded in run metadata; must match the
    # 2 bp commission of tab:costs / evaluation.REALISTIC.
    "tx_cost_bps": 2.0,
}
REQUIRED_ENSEMBLE = "rank"
# The pair budget is part of the fixed surface: identical in every MLP cell, so
# the pairwise objectives are compared at the same sampling variance and no arm
# is estimated on more information than another.
REQUIRED_PAIR_BUDGET = 32768
# Fixed-budget training is the primary protocol: every MLP cell trains exactly
# this many epochs, final weights, constant learning rate. The probe-era knobs
# (epochs / patience / refit_min_epochs / plateau scheduler) must be absent so
# metadata cannot imply a selection apparatus shaped the run.
REQUIRED_TRAINING_SCHEDULE = "fixed"
REQUIRED_FIXED_EPOCHS = 10
FORBIDDEN_MLP_KNOBS = ("epochs", "patience", "refit_min_epochs",
                       "lr_scheduler_factor", "lr_scheduler_min_lr",
                       "lr_scheduler_patience",
                       # removed research machinery; see generate_representation_sweep
                       "tail_pct", "listwise_sublist_mode", "listwise_sublist_pct",
                       "use_query_feature_gate", "feature_gate_temperature",
                       "block_style")


def check_thesis_invariants(name: str, config: dict) -> None:
    paths = config.get("paths", {})
    for key, want in REQUIRED_PATHS.items():
        if paths.get(key) != want:
            fail(f"{name}: paths.{key} = {paths.get(key)!r}, expected {want!r} "
                 "(regeneration reverted the CRSP vendor swap?)")
    if "ff3_daily_file" in paths:
        fail(f"{name}: paths.ff3_daily_file was retired with the FF5+MOM swap")
    features = config.get("features", {})
    got_factors = features.get("residual_factors")
    if list(got_factors or []) != REQUIRED_RESIDUAL_FACTORS:
        fail(f"{name}: features.residual_factors = {got_factors!r}, "
             f"expected {REQUIRED_RESIDUAL_FACTORS!r}")
    # `mom` in the residual set strips the momentum premium, so the total-return
    # leg must be carried alongside the residual one or the feature set loses
    # pure momentum entirely.
    if "mom" in list(got_factors or []) and features.get("momentum_feature_type") != "residual_plus_raw":
        fail(f"{name}: residual_factors includes 'mom' but momentum_feature_type = "
             f"{features.get('momentum_feature_type')!r}; expected 'residual_plus_raw'")
    backtest = config.get("backtest", {})
    for key, want in REQUIRED_BACKTEST.items():
        if backtest.get(key) != want:
            fail(f"{name}: backtest.{key} = {backtest.get(key)!r}, expected {want!r}")
    model = config.get("model", {})
    if model.get("kind") == "linear":
        # Deterministic single-seed estimator: ensemble aggregation is a no-op,
        # so the rank-average requirement is not meaningful here.
        if list(model.get("seeds") or []) != [0]:
            fail(f"{name}: linear cells must run the single seed [0]")
    else:
        if model.get("ensemble_method") != REQUIRED_ENSEMBLE:
            fail(f"{name}: model.ensemble_method must be {REQUIRED_ENSEMBLE!r}")
    mlp = model.get("mlp")
    if isinstance(mlp, dict):
        if mlp.get("max_pairs_per_query") != REQUIRED_PAIR_BUDGET:
            fail(f"{name}: model.mlp.max_pairs_per_query = "
                 f"{mlp.get('max_pairs_per_query')!r}, expected {REQUIRED_PAIR_BUDGET!r}")
        if mlp.get("training_schedule") != REQUIRED_TRAINING_SCHEDULE:
            fail(f"{name}: model.mlp.training_schedule = "
                 f"{mlp.get('training_schedule')!r}, expected {REQUIRED_TRAINING_SCHEDULE!r}")
        if mlp.get("fixed_epochs") != REQUIRED_FIXED_EPOCHS:
            fail(f"{name}: model.mlp.fixed_epochs = "
                 f"{mlp.get('fixed_epochs')!r}, expected {REQUIRED_FIXED_EPOCHS!r}")
        if mlp.get("lr_scheduler") != "none":
            fail(f"{name}: model.mlp.lr_scheduler must be 'none' under the fixed schedule")
        present = [k for k in FORBIDDEN_MLP_KNOBS if k in mlp]
        if present:
            fail(f"{name}: retired probe-era knobs present: {present}")


def main() -> None:
    files = sorted(CONFIG_DIR.glob("*.yaml"))
    got = [p.name for p in files]
    placebo_files = sorted(n for n in got if n.endswith(f"__x_{PLACEBO_ARM}.yaml"))
    expected_placebo = sorted(f"mlp_{loss}__x_{PLACEBO_ARM}.yaml" for loss in LOSSES)
    if placebo_files and placebo_files != expected_placebo:
        fail(f"placebo cells are all-or-nothing; found {placebo_files}, "
             f"expected {expected_placebo} (or none)")
    has_placebo = bool(placebo_files)
    mlp_arms = ARMS + ((PLACEBO_ARM,) if has_placebo else ())

    expected = sorted(
        [f"mlp_{loss}__x_{arm}.yaml" for loss in LOSSES for arm in mlp_arms]
        + [f"xgb_ranknet__x_{arm}.yaml" for arm in ARMS]
        + [f"{stem}__x_{arm}.yaml" for stem in LINEAR_STEMS for arm in ARMS]
    )
    if got != expected:
        unexpected = sorted(set(got) - set(expected))
        missing = sorted(set(expected) - set(got))
        fail(f"config set mismatch; unexpected={unexpected}, missing={missing}")

    for path in files:
        check_thesis_invariants(path.stem, load(path))

    for loss in LOSSES:
        stripped = []
        for arm in mlp_arms:
            config = load(CONFIG_DIR / f"mlp_{loss}__x_{arm}.yaml")
            features = config["features"]
            mode, modes = EXPECTED[arm]
            if features["model_feature_mode"] != mode or features["output_rank_modes"] != modes:
                fail(f"{loss}/{arm}: wrong feature mode")
            if float(features["winsor_lo"]) != 0.0 or float(features["winsor_hi"]) != 1.0:
                fail(f"{loss}/{arm}: pre-rank winsorisation must be disabled in every arm")
            if config["model"]["mlp"]["target_rank_mode"] != "gaussian":
                fail(f"{loss}/{arm}: target encoding is not held fixed")
            if float(config["model"]["mlp"]["grad_clip"]) != 0.0:
                fail(f"{loss}/{arm}: gradient clipping must be disabled uniformly")
            stripped.append(strip_arm(config))
        first = stripped[0]
        for other in stripped[1:]:
            if first != other:
                fail(f"{loss}: arms differ beyond the representation axis")

    # Across losses, only model.mlp.loss may differ.
    references = []
    for loss in LOSSES:
        config = strip_arm(load(CONFIG_DIR / f"mlp_{loss}__x_pct.yaml"))
        config["model"]["mlp"].pop("loss")
        references.append(config)
    for other in references[1:]:
        if references[0] != other:
            fail("MLP cells differ beyond model.mlp.loss and the representation axis")

    xgb = [strip_arm(load(CONFIG_DIR / f"xgb_ranknet__x_{arm}.yaml")) for arm in ARMS]
    if xgb[0]["model"]["params"].get("objective") != "rank:pairwise":
        fail("XGBoost control is not rank:pairwise")
    for other in xgb[1:]:
        if xgb[0] != other:
            fail("XGBoost arms differ beyond the representation axis")

    # Linear benchmark cells: identical to their neural template outside the
    # model block, so the anchor differs in functional form alone.
    for stem in LINEAR_STEMS:
        for arm in ARMS:
            template = load(CONFIG_DIR / f"mlp_ranknet__x_{arm}.yaml")
            config = load(CONFIG_DIR / f"{stem}__x_{arm}.yaml")
            differing = {k for k in set(template) | set(config)
                         if template.get(k) != config.get(k)}
            if differing != {"model"}:
                fail(f"{stem}__x_{arm}: differs from mlp_ranknet__x_{arm} in "
                     f"{sorted(differing)}; expected the model block alone")
            if config["model"].get("kind") != "linear":
                fail(f"{stem}__x_{arm}: model.kind must be 'linear'")

    placebo_note = f" and {len(LOSSES)} scale-placebo cells" if has_placebo else ""
    print(f"OK: {len(LOSSES)} losses x {len(ARMS)} representation arms, "
          f"plus {len(ARMS)} tree controls and {len(LINEAR_STEMS) * len(ARMS)} "
          f"linear benchmarks{placebo_note}")
    print("    fixed 10-epoch schedule; pre-rank winsorisation disabled everywhere; "
          "target fixed; grad clip uniform")
    # Resolved encoding semantics, stated so a reader of this output is not
    # misled by the config mode names (see rank_transforms.py).
    print("    encodings: pct arm mode 'gaussian' = CENTRED PERCENTILE (legacy "
          "name); int arm 'normal_score' = inverse-normal; pct_scaled "
          "'centered_scaled' = sqrt(12) x centred; target 'gaussian' = centred "
          "percentile in every arm")


if __name__ == "__main__":
    main()

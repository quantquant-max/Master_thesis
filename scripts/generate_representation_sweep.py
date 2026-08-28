"""Generate the two-level feature-representation sweep.

The representation axis has two levels and every other element of the pipeline
is held fixed:

  pct      centred percentile ranks
  int      inverse-normal ranks

With ``--placebo``, a third set of MLP cells is written for the scale-control
arm:

  pct_scaled   centred percentile ranks multiplied by the analytic constant
               sqrt(12), i.e. the SHAPE of pct at the SCALE of int. Its shape
               effect is zero by construction, so it isolates whether the
               pct-to-int contrast is carried by the tail spacing (shape) or
               by the 3.46x input magnitude (scale) interacting with the fixed
               training budget. No tree control is generated for it: trees are
               invariant to monotone transforms, so the placebo cell would be
               identical to the pct cell.

Regenerating WITHOUT ``--placebo`` removes any placebo cells present: the
default design is the 16-cell sweep, and the placebo set is all-or-nothing.

Pre-rank winsorisation is disabled in every arm. Ranks are invariant to monotone
transformations of the raw characteristic, so clipping before ranking only creates
ties and destroys resolution in the tails, which is exactly the region the
inverse-normal transform is meant to separate.

The training target is the centred percentile encoding in every cell, so the
contrast runs through the feature channel alone.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "configs" / "experiments" / "representation_sweep"
# Self-contained templates carrying every field the stamps below do not touch
# (architecture, optimiser, universe, labels, splits). The sweep depends on no
# config outside this directory pair.
MLP_BASE = ROOT / "configs" / "templates" / "mlp_base.yaml"
XGB_BASE = ROOT / "configs" / "templates" / "xgb_base.yaml"

MLP_LOSSES = {
    "ranknet": "ranknet_pairwise",
    "lambdarankic": "lambdarank_ic",
    "margin": "margin_ranking",
    "soft_spearman": "soft_spearman",
    "rankcosine": "rankcosine",
}

ARMS = ("pct", "int")
PLACEBO_ARM = "pct_scaled"

# Fixed-budget training schedule (the primary protocol), stated directly rather
# than as a selection rule: every MLP cell trains exactly FIXED_EPOCHS epochs,
# final weights, constant learning rate. Nothing is selected, so no cell can be
# advantaged by a stopping decision. The convergence-matched robustness spec
# (scripts/generate_convergence_robustness_configs.py) is the counterpart
# that trains each cell to its own validation optimum under a one-SE rule.
TRAINING_SCHEDULE = "fixed"
FIXED_EPOCHS = 10

# Empty by design. The near-degenerate families (the *_age_days freshness
# columns and the SUE beat/miss block, e.g. 8 distinct values per date for
# analyst_sue_beats_4q) are excluded at the source in `auxiliary_data`, on the
# rationale the thesis data chapter gives, so nothing needs removing here. The
# mechanism stays for future exclusions.
DROP_FEATURES = ()

# Soft-rank temperature. The intuition that a sharper sigmoid gives a more
# faithful rank is misleading here. The soft rank is monotone in the score for any
# temperature, so the ordering is preserved exactly in every case, and
# `scripts/_diagnose_soft_rank_temperature.py` shows the surrogate tracks the true
# Spearman deficit essentially perfectly from 0.02 to 2.0. What does change is
# where the gradient goes: a sharp sigmoid saturates for distant pairs, so only
# locally adjacent names contribute, and the extreme names, which have neighbours
# on one side only, are starved. Measured shares of total gradient in the top and
# bottom deciles are 4.5% and 3.2% at tau = 0.02 against 6.8% and 7.0% at
# tau = 1.0. Since the traded book is formed from those deciles, the flatter
# profile is preferable and the inherited value of 1.0 is retained.
SOFT_RANK_TEMPERATURE = 1.0

# Pairs drawn uniformly per query for the three pairwise objectives. The
# cross-section carries n(n-1)/2 ~ 500k ordered pairs at n = 1000, so any
# feasible budget is a sample; 32768 covers roughly 6.6% of them against 3.3%
# at the inherited 16384. Doubling is a variance reduction, not a change of
# estimand: the RankNet and margin objectives average over the sample, and the
# LambdaRankIC sum is rescaled by N/|P| (see eq. lric), so all three are
# unbiased for the full-pair objective at any budget. It is applied uniformly
# to every MLP cell, which keeps the fixed-surface rule intact; the two
# listwise objectives read the entire cross-section and never consume it.
PAIR_BUDGET = 32768

# Gradient clipping is disabled uniformly. Adam is invariant to a constant
# rescaling of the loss, so clipping is the only channel through which the
# magnitude of an objective matters. The faithful LambdaRankIC sums over pairs
# and is therefore orders of magnitude larger than the averaged objectives; a
# shared clip norm would bind almost always for that cell and almost never for
# the others, confounding a comparison across losses.
GRAD_CLIP = 0.0


# Invariants stamped into every cell regardless of what the base config says.
# The stamp is what pins the CRSP panel and the execution-convention keys: a
# base config that omits them must not be able to change the vendor or the
# conventions under a regeneration. The verifier asserts every one of these, so
# generator and verifier fail together or not at all.
THESIS_PATHS = {
    "data_file": "../Data/crsp_daily_delistings_unprocessed.parquet",
    "data_source": "crsp_parquet",
    # Residualisation factor inputs: the five-factor daily file joined with the
    # daily momentum file. Both are raw Ken French downloads of the same 202606
    # vintage; they are joined at load time rather than pre-merged so the two
    # files remain the stamped provenance.
    "ff_factors_daily_file": "../Data/F-F_Research_Data_5_Factors_2x3_daily.csv",
    "ff_momentum_daily_file": "../Data/F-F_Momentum_Factor_daily.csv",
}
# Factors removed before the momentum and mean-reversion blocks are formed.
RESIDUAL_FACTORS = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]
# Because `mom` is in that set, the residual leg is idiosyncratic momentum with
# the momentum premium removed. The total-return leg is therefore carried
# alongside it, so the feature set holds both the pure momentum signal
# (cumulative log returns at 3, 6 and 12 months) and its idiosyncratic residual.
MOMENTUM_FEATURE_TYPE = "residual_plus_raw"
MOMENTUM_LOG_RETURNS = True
THESIS_EXECUTION = {
    # Gross: enter at the feature close(t), exit close(t+21).
    # Net: enter open(t+1) (overnight for inference/staging), exit close(t+21).
    "gross_execution_lag_days": 0,
    "net_execution_lag_days": 1,
    "gross_return_convention": "close_to_close",
    "net_return_convention": "open_to_close",
    # Commission floor, 2 bp per side -- the calibration of tab:costs and of
    # `evaluation.REALISTIC`. The value is INERT in every training cell
    # (apply_tx_costs is false and the replay overrides costs wholesale), but
    # it is recorded in summary.json / metadata.json, where a value disagreeing
    # with the manuscript table would read as a contradiction to anyone diffing
    # the two.
    "tx_cost_bps": 2.0,
}
# 10, not 20: on a 1000-name universe a floor of 20 would make the 1% width an
# effective 2% book, defeating the concentration stress test.
MIN_SIDE_NAMES = 10
# Rank-average ensembling: for the scale-free objectives each seed's raw output
# scale is arbitrary, so score-averaging would implicitly weight seeds by
# magnitude.
ENSEMBLE_METHOD = "rank"
# Knobs no code reads; recording them in run metadata implies they shaped the
# run when nothing consumes them.
DEAD_MLP_KNOBS = ("delta_normalize", "short_weight", "predict_batch_size")


def apply_thesis_invariants(config: dict) -> None:
    paths = config.setdefault("paths", {})
    paths.pop("ff3_daily_file", None)          # retired with the FF5+MOM swap
    paths.update(THESIS_PATHS)
    features = config.setdefault("features", {})
    features["residual_factors"] = list(RESIDUAL_FACTORS)
    features["momentum_feature_type"] = MOMENTUM_FEATURE_TYPE
    features["momentum_log_returns"] = MOMENTUM_LOG_RETURNS
    backtest = config.setdefault("backtest", {})
    backtest.update(THESIS_EXECUTION)
    backtest["min_side_names"] = MIN_SIDE_NAMES
    config.setdefault("model", {})["ensemble_method"] = ENSEMBLE_METHOD
    mlp = config.get("model", {}).get("mlp")
    if isinstance(mlp, dict):
        for knob in DEAD_MLP_KNOBS:
            mlp.pop(knob, None)


def apply_arm(config: dict, arm: str) -> None:
    features = config["features"]
    features["drop_features"] = list(DROP_FEATURES)
    # Pre-rank winsorisation is off in every arm.
    features["winsor_lo"] = 0.0
    features["winsor_hi"] = 1.0
    if arm == "pct":
        features["model_feature_mode"] = "gaussian"
        features["output_rank_modes"] = ["gaussian"]
    elif arm == "int":
        features["model_feature_mode"] = "normal_score"
        features["output_rank_modes"] = ["normal_score"]
    elif arm == PLACEBO_ARM:
        # Scale placebo: pct shape at int scale (x sqrt(12), an analytic
        # constant -- no estimation, no look-ahead).
        features["model_feature_mode"] = "centered_scaled"
        features["output_rank_modes"] = ["centered_scaled"]
    else:
        raise ValueError(f"unknown arm: {arm}")


def apply_mlp_training(mlp: dict) -> None:
    """Stamp the fixed-budget schedule and strip the retired probe knobs."""
    mlp["training_schedule"] = TRAINING_SCHEDULE
    mlp["fixed_epochs"] = FIXED_EPOCHS
    # Under the fixed schedule the epoch ceiling, patience, refit floor and
    # plateau scheduler select nothing. They are dropped rather than recorded,
    # since metadata carrying them would imply they shaped the run.
    for knob in ("epochs", "patience", "refit_min_epochs",
                 "lr_scheduler_factor", "lr_scheduler_min_lr", "lr_scheduler_patience",
                 # Research-workspace machinery removed from the code entirely
                 # (tail-weighted training, query feature gate, gated-residual
                 # blocks); the knobs must never reappear in a cell config.
                 "tail_pct", "listwise_sublist_mode", "listwise_sublist_pct",
                 "use_query_feature_gate", "feature_gate_temperature", "block_style"):
        mlp.pop(knob, None)
    mlp["lr_scheduler"] = "none"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--placebo", action="store_true",
                        help="also write the pct_scaled scale-control cells (MLP only)")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Delete only the files this generator owns. The lin_* configs in the same
    # directory are written by generate_linear_benchmark_configs.py; a blanket
    # *.yaml wipe here would silently destroy them.
    for pattern in ("mlp_*.yaml", "xgb_*.yaml"):
        for path in OUT_DIR.glob(pattern):
            path.unlink()

    mlp_arms = ARMS + ((PLACEBO_ARM,) if args.placebo else ())
    mlp_base = yaml.safe_load(MLP_BASE.read_text(encoding="utf-8"))
    for loss_name, loss in MLP_LOSSES.items():
        for arm in mlp_arms:
            config = copy.deepcopy(mlp_base)
            apply_thesis_invariants(config)
            apply_arm(config, arm)
            mlp = config["model"]["mlp"]
            mlp["loss"] = loss
            mlp["target_rank_mode"] = "gaussian"
            mlp["grad_clip"] = GRAD_CLIP
            mlp["soft_rank_temperature"] = SOFT_RANK_TEMPERATURE
            mlp["max_pairs_per_query"] = PAIR_BUDGET
            apply_mlp_training(mlp)
            (OUT_DIR / f"mlp_{loss_name}__x_{arm}.yaml").write_text(
                yaml.safe_dump(config, sort_keys=True), encoding="utf-8"
            )

    xgb_base = yaml.safe_load(XGB_BASE.read_text(encoding="utf-8"))
    for arm in ARMS:
        config = copy.deepcopy(xgb_base)
        apply_thesis_invariants(config)
        apply_arm(config, arm)
        config["model"]["params"]["objective"] = "rank:pairwise"
        (OUT_DIR / f"xgb_ranknet__x_{arm}.yaml").write_text(
            yaml.safe_dump(config, sort_keys=True), encoding="utf-8"
        )

    written = sorted(p.name for p in OUT_DIR.glob("*.yaml"))
    print(f"wrote {len(written)} configs to {OUT_DIR}")
    for name in written:
        print("  -", name)


if __name__ == "__main__":
    main()

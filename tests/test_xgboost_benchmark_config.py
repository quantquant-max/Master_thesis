from __future__ import annotations

import copy
from pathlib import Path

import yaml

from src import model_factory


ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "configs" / "experiments" / "representation_sweep"
NORMAL_CFG = SWEEP / "xgb_ranknet__x_int.yaml"
GAUSSIAN_CFG = SWEEP / "xgb_ranknet__x_pct.yaml"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_benchmark_model_block_is_rank_pairwise() -> None:
    for path in (NORMAL_CFG, GAUSSIAN_CFG):
        cfg = _load(path)
        model = cfg["model"]
        assert model["kind"] == "xgboost"
        assert model["params"]["objective"] == "rank:pairwise"
        assert model["params"]["validation_metric"] == "rankic"
        assert model["seeds"] == [0, 1, 2, 3, 4]


def test_benchmark_configs_differ_only_in_representation() -> None:
    normal = _load(NORMAL_CFG)
    gaussian = _load(GAUSSIAN_CFG)
    assert normal["features"]["model_feature_mode"] == "normal_score"
    assert normal["features"]["output_rank_modes"] == ["normal_score"]
    assert gaussian["features"]["model_feature_mode"] == "gaussian"
    assert gaussian["features"]["output_rank_modes"] == ["gaussian"]

    a = copy.deepcopy(normal)
    b = copy.deepcopy(gaussian)
    for cfg in (a, b):
        cfg["features"].pop("model_feature_mode")
        cfg["features"].pop("output_rank_modes")
    assert a == b


def test_factory_supports_only_thesis_model_kinds() -> None:
    # The guard is the closed set, not the count: every kind admitted here is a
    # model family the thesis reports. `linear` is the same-information anchor of
    # src/model_linear.py. Anything outside this tuple must still be rejected.
    assert model_factory.THESIS_MODEL_KINDS == (
        "mlp_lambdarank_ic", "xgboost", "linear",
    )

    import pytest

    from dataclasses import replace
    from src import config as cfg_mod

    original = cfg_mod.MODEL
    try:
        cfg_mod.MODEL = replace(original, kind="unsupported_kind")
        model_factory.MODEL = cfg_mod.MODEL
        with pytest.raises(ValueError):
            model_factory.build_ranker()
    finally:
        cfg_mod.MODEL = original
        model_factory.MODEL = original


def test_split_wrapper_train_options_rejects_legacy_objectives() -> None:
    from src.model_lm import split_wrapper_train_options

    import pytest

    with pytest.raises(ValueError):
        split_wrapper_train_options({"objective": "rank:ndcg"})
    params, options = split_wrapper_train_options(
        {"objective": "rank:pairwise", "validation_metric": "rankic", "eta": 0.03}
    )
    assert "validation_metric" not in params
    assert options["validation_metric"] == "rankic"

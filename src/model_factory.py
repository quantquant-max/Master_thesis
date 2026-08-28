"""Factory for the model families treated in the thesis.

The thesis trains six neural ranking objectives on one fixed MLP surface
(``mlp_lambdarank_ic``), one tree benchmark (``xgboost`` with the native
``rank:pairwise`` objective), and one linear benchmark (``linear``, either
ordinary least squares or an elastic net). The linear family is the
same-information, same-protocol anchor described in :mod:`src.model_linear`;
it differs from the neural cells in functional form alone. No other model
family is part of the study and any other ``model.kind`` is rejected.
"""
from __future__ import annotations

from typing import Sequence

from .config import MODEL


THESIS_MLP_KIND = "mlp_lambdarank_ic"
THESIS_XGB_KIND = "xgboost"
THESIS_LINEAR_KIND = "linear"
THESIS_MODEL_KINDS = (THESIS_MLP_KIND, THESIS_XGB_KIND, THESIS_LINEAR_KIND)


def model_kind() -> str:
    return str(getattr(MODEL, "kind", THESIS_MLP_KIND) or THESIS_MLP_KIND).strip().lower()


def _require_thesis_model() -> str:
    kind = model_kind()
    if kind not in THESIS_MODEL_KINDS:
        raise ValueError(
            f"This repository supports only model.kind in {THESIS_MODEL_KINDS}; "
            f"received {kind!r}."
        )
    return kind


def training_target_kind() -> str:
    kind = _require_thesis_model()
    if kind == THESIS_XGB_KIND:
        # The native rank:pairwise objective consumes graded (binned) labels.
        return "labels"
    # The linear benchmark encodes raw forward returns with the same within-date
    # transform the neural cells use, so the target channel is held fixed.
    return "forward_returns"


def training_schedule() -> str:
    """How the MLP training length is determined.

    ``fixed``               train every cell for exactly ``fixed_epochs``
                            epochs, final weights, no probe. The primary
                            protocol: the budget is the rule, stated plainly.
    ``convergence_matched`` probe on validation, select the longest epoch
                            within one standard error of the validation
                            optimum, rescale to the combined block, no floor.
                            The robustness protocol: each cell at its own
                            operating point.

    Non-MLP families keep their historical probe/refit mechanics and return
    ``probe`` (XGBoost round selection is scale-invariant, so the fixed-budget
    identification concern does not arise there; the linear family has no
    iteration budget at all).
    """
    if model_kind() != THESIS_MLP_KIND:
        return "probe"
    value = str(default_params().get("training_schedule", "fixed") or "fixed").strip().lower()
    if value not in {"fixed", "convergence_matched"}:
        raise ValueError(
            "model.mlp.training_schedule must be 'fixed' or 'convergence_matched', "
            f"got {value!r}"
        )
    return value


def fixed_training_rounds() -> int:
    """Epoch budget of the fixed schedule."""
    rounds = int(default_params().get("fixed_epochs", 10))
    if rounds < 1:
        raise ValueError(f"model.mlp.fixed_epochs must be >= 1, got {rounds}")
    return rounds


def default_params() -> dict:
    kind = _require_thesis_model()
    if kind == THESIS_XGB_KIND:
        return dict(getattr(MODEL, "params", {}) or {})
    if kind == THESIS_LINEAR_KIND:
        return dict(getattr(MODEL, "linear", {}) or {})
    return dict(getattr(MODEL, "mlp", {}) or {})


def default_training_rounds() -> int:
    kind = model_kind()
    if kind == THESIS_XGB_KIND:
        return int(MODEL.num_boost_round)
    if kind == THESIS_LINEAR_KIND:
        # OLS and the elastic net are single closed-form / coordinate-descent
        # solves. There is no round budget to spend, so the probe and the refit
        # differ only in the data they see, which is the intended contrast.
        return 1
    return int(default_params().get("epochs", 40))


def default_early_stopping_rounds() -> int:
    kind = model_kind()
    if kind == THESIS_XGB_KIND:
        return int(MODEL.early_stopping_rounds)
    if kind == THESIS_LINEAR_KIND:
        return 0
    return int(default_params().get("patience", 8))


def refit_floor() -> int:
    kind = model_kind()
    if kind == THESIS_XGB_KIND:
        return int(MODEL.refit_min_trees)
    if kind == THESIS_LINEAR_KIND:
        return 1
    return int(default_params().get("refit_min_epochs", 10))


def build_ranker(
    params: dict | None = None,
    num_rounds: int | None = None,
    early_stopping_rounds: int | None = None,
    seeds: Sequence[int] | None = None,
    ensemble_method: str | None = None,
):
    kind = _require_thesis_model()
    seeds = MODEL.seeds if seeds is None else seeds
    ensemble_method = (
        MODEL.ensemble_method if ensemble_method is None else ensemble_method
    )

    if kind == THESIS_LINEAR_KIND:
        from .model_linear import LinearRanker

        config = default_params()
        if params is not None:
            config.update(params)
        return LinearRanker(
            params=config,
            seeds=tuple(seeds),
            ensemble_method=ensemble_method,
        )

    if kind == THESIS_XGB_KIND:
        try:
            from .model_lm import LambdaMARTRanker
        except ImportError as exc:
            raise ImportError(
                "The XGBoost benchmark requires the xgboost package. "
                "Install dependencies from requirements.txt."
            ) from exc
        return LambdaMARTRanker(
            params=dict(MODEL.params if params is None else params),
            num_boost_round=int(
                MODEL.num_boost_round if num_rounds is None else num_rounds
            ),
            early_stopping_rounds=int(
                MODEL.early_stopping_rounds
                if early_stopping_rounds is None
                else early_stopping_rounds
            ),
            seeds=seeds,
            ensemble_method=ensemble_method,
        )

    try:
        from .model_mlp import LambdaRankICMLPRanker
    except ImportError as exc:
        raise ImportError(
            "The thesis MLP ranker requires PyTorch. Install dependencies from requirements.txt."
        ) from exc

    config = default_params()
    if params is not None:
        config.update(params)

    return LambdaRankICMLPRanker(
        config=config,
        max_epochs=int(default_training_rounds() if num_rounds is None else num_rounds),
        early_stopping_rounds=int(
            default_early_stopping_rounds()
            if early_stopping_rounds is None
            else early_stopping_rounds
        ),
        seeds=seeds,
        ensemble_method=ensemble_method,
    )

"""XGBoost ``rank:pairwise`` benchmark ranker with a seed ensemble.

This is the tree benchmark used alongside the six neural ranking objectives.
It deliberately supports only the native ``rank:pairwise`` objective with
early stopping on the same validation Rank IC criterion used by the neural
cells, so that the model-class comparison shares the selection protocol of
the thesis design. Custom boosting objectives, Sharpe-regularized round
selection, and other exploratory variants from the research repository are
intentionally not part of this thesis repository.

Implementation notes preserved from the research code:
- ``ensemble_method='rank'`` averages per-date ranks across seeds rather than
  raw scores; the frozen benchmark runs use ``'score'``.
- ``predict`` respects each booster's ``best_iteration`` when early stopping
  fired, instead of using all trees including the post-best patience trees.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np
import pandas as pd
import xgboost as xgb

from .config import MODEL, GPU
from .model_common import aggregate_seed_predictions, group_sizes, to_float32

import logging as _logging

_GPU_ACTIVE = GPU.is_active()
_logging.getLogger("model_lm").info(
    "xgboost device=%s", "cuda" if _GPU_ACTIVE else "cpu"
)

#: The only boosting objective admitted by the thesis benchmark.
SUPPORTED_OBJECTIVES = ("rank:pairwise",)


def _normalized_xgb_objective_name(value: str | None) -> str:
    return str(value or "").strip().lower().replace("_", "-")


def split_wrapper_train_options(params: dict) -> tuple[dict, dict]:
    """Separate native XGBoost params from wrapper-only selection options.

    Only the native objective is accepted, so a reviewer cannot silently run
    an untreated variant.
    """
    xgb_params = dict(params)
    objective_name = _normalized_xgb_objective_name(xgb_params.get("objective"))
    if objective_name not in SUPPORTED_OBJECTIVES:
        raise ValueError(
            "This thesis repository supports only the native XGBoost objective "
            f"{SUPPORTED_OBJECTIVES}; received {xgb_params.get('objective')!r}."
        )
    selector: dict[str, object] = {
        "validation_metric": str(xgb_params.pop("validation_metric", "") or "").strip().lower(),
    }
    return xgb_params, selector


def _stable_desc_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(values, dtype=np.float32), kind="stable")
    ranks = np.empty(len(order), dtype=np.int32)
    ranks[order] = np.arange(1, len(order) + 1, dtype=np.int32)
    return ranks


def _average_desc_ranks(values: np.ndarray) -> np.ndarray:
    """Descending ranks with tied values sharing their mean rank.

    Spearman is Pearson on ranks, and that identity only holds when ties are
    averaged. `_stable_desc_ranks` breaks ties by ROW POSITION, which invents
    an ordering the data does not contain -- fatal here, because both sides of
    this correlation are heavily tied: the labels are ten decile grades over a
    thousand names, and an early boosting round emits at most 2^max_depth
    distinct scores.
    """
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    order = np.argsort(-v, kind="stable")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    ordered = v[order]
    # Boundaries of runs of equal values; each run takes the mean of its ranks.
    new_run = np.empty(n, dtype=bool)
    new_run[0] = True
    np.not_equal(ordered[1:], ordered[:-1], out=new_run[1:])
    starts = np.flatnonzero(new_run)
    stops = np.r_[starts[1:], n]
    for lo, hi in zip(starts, stops):
        if hi - lo > 1:
            ranks[order[lo:hi]] = 0.5 * (lo + hi + 1)
    return ranks


def _prepare_rankic_group_cache(
    labels: np.ndarray,
    group_ptr: np.ndarray,
) -> list[dict]:
    out: list[dict] = []
    for start, stop in zip(group_ptr[:-1], group_ptr[1:]):
        start_i = int(start)
        stop_i = int(stop)
        if stop_i - start_i < 2:
            continue

        group_labels = np.asarray(labels[start_i:stop_i], dtype=np.float32)
        finite_mask = np.isfinite(group_labels)
        if int(finite_mask.sum()) < 2:
            continue

        local_idx = np.flatnonzero(finite_mask).astype(np.int32)
        valid_labels = group_labels[local_idx]
        true_rank = _average_desc_ranks(valid_labels)
        # Centred once here rather than every boosting round: the labels are
        # fixed for the DMatrix's lifetime, only the predictions move.
        true_centred = true_rank - true_rank.mean()
        true_norm = float(np.sqrt(np.dot(true_centred, true_centred)))
        if true_norm <= 0.0:
            # Every label in this date is the same grade: no ordering to predict.
            continue
        out.append(
            {
                "start": start_i,
                "stop": stop_i,
                "local_idx": local_idx,
                "true_centred": true_centred,
                "true_norm": true_norm,
            }
        )
    return out


def rankic_eval_metric(
    predt: np.ndarray,
    dmatrix: "xgb.DMatrix | xgb.QuantileDMatrix",
) -> tuple[str, float]:
    """Mean per-date Spearman correlation between scores and labels.

    Used as the early-stopping criterion so that boosting-round selection
    runs off the same validation Rank IC statistic as the neural cells.
    """
    labels = dmatrix.get_label().astype(np.float32, copy=False)
    group_ptr = dmatrix.get_uint_info("group_ptr").astype(np.int64, copy=False)
    group_cache = _prepare_rankic_group_cache(labels, group_ptr)
    values: list[float] = []

    for cache in group_cache:
        start = int(cache["start"])
        stop = int(cache["stop"])
        local_idx = cache["local_idx"]
        local_pred = np.asarray(predt[start:stop], dtype=np.float32)[local_idx]
        true_centred = cache["true_centred"]
        if len(true_centred) < 2:
            continue
        pred_rank = _average_desc_ranks(local_pred)
        pred_centred = pred_rank - pred_rank.mean()
        pred_norm = float(np.sqrt(np.dot(pred_centred, pred_centred)))
        if pred_norm <= 0.0:
            # Every prediction identical: the model has expressed no ordering,
            # so the rank correlation is zero. Returning it explicitly matters
            # because the closed-form Spearman coefficient assumes no ties and
            # would score this case at about +0.10, making the earliest boosting
            # rounds look informative.
            values.append(0.0)
            continue
        values.append(float(np.dot(pred_centred, true_centred)) / (pred_norm * cache["true_norm"]))

    return "rankic", float(np.mean(values)) if values else 0.0


def _resolve_runtime_params(params: dict) -> dict:
    """Inject device + nthread from the GPU config. Pure functional."""
    p = dict(params)
    if _GPU_ACTIVE:
        p["device"] = f"cuda:{GPU.device_id}"
        p["tree_method"] = "hist"
        # On CUDA, nthread controls only the host-side prep; keep modest.
        p.setdefault("nthread", max(2, (GPU.cpu_threads if GPU.cpu_threads > 0 else 4)))
    else:
        p["device"] = "cpu"
        p["tree_method"] = "hist"
        p["nthread"] = GPU.cpu_threads if GPU.cpu_threads != 0 else -1
    return p


def _make_dmatrix(
    X: pd.DataFrame,
    y: pd.Series,
    ref: "xgb.DMatrix | xgb.QuantileDMatrix | None" = None,
) -> "xgb.DMatrix | xgb.QuantileDMatrix":
    """Build a (Quantile)DMatrix with per-date query groups.

    On GPU we use ``QuantileDMatrix`` which is the fastest path for ``hist``
    on CUDA. The validation matrix must reference the training matrix to
    share quantile boundaries.
    """
    arr = to_float32(X)
    label = y.values.astype(np.float32, copy=False)
    groups = group_sizes(X.index.get_level_values("rebalance_date"))
    dm: xgb.DMatrix | xgb.QuantileDMatrix
    if _GPU_ACTIVE and GPU.use_quantile_dmatrix:
        dm = xgb.QuantileDMatrix(arr, label=label, group=groups, ref=ref)
    else:
        dm = xgb.DMatrix(arr, label=label)
        dm.set_group(groups)
    return dm


@dataclass
class LambdaMARTRanker:
    params: dict
    num_boost_round: int = MODEL.num_boost_round
    early_stopping_rounds: int = MODEL.early_stopping_rounds
    seeds: Sequence[int] = MODEL.seeds
    ensemble_method: str = MODEL.ensemble_method  # "rank" or "score"
    boosters_: List[xgb.Booster] = field(default_factory=list)
    best_iters_: List[int] = field(default_factory=list)
    selection_diagnostics_: List[dict] = field(default_factory=list)

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        X_tr: pd.DataFrame, y_tr: pd.Series,
        X_val: pd.DataFrame | None = None, y_val: pd.Series | None = None,
        val_fwd: pd.DataFrame | None = None,
        val_panel: pd.DataFrame | None = None,
        val_risk_cache=None,
    ) -> "LambdaMARTRanker":
        # val_fwd/val_panel/val_risk_cache are accepted for interface parity
        # with the generic runner; the thesis benchmark selects rounds purely
        # on the validation Rank IC metric.
        dtr = _make_dmatrix(X_tr, y_tr)
        evals = []
        if X_val is not None and y_val is not None and len(X_val) > 0:
            dval = _make_dmatrix(X_val, y_val, ref=dtr)
            evals = [(dval, "val")]

        xgb_params, selector = split_wrapper_train_options(self.params)
        custom_metric = None
        maximize = None
        if selector.get("validation_metric") == "rankic":
            xgb_params = dict(xgb_params)
            xgb_params.pop("eval_metric", None)
            custom_metric = rankic_eval_metric
            maximize = True

        self.boosters_ = []
        self.best_iters_ = []
        self.selection_diagnostics_ = []
        for seed in self.seeds:
            params = _resolve_runtime_params(xgb_params)
            params["seed"] = int(seed)
            kwargs: dict[str, object] = {}
            evals_result: dict = {}
            if evals and self.early_stopping_rounds:
                kwargs["early_stopping_rounds"] = self.early_stopping_rounds
            if custom_metric is not None:
                kwargs["custom_metric"] = custom_metric
            if maximize is not None:
                kwargs["maximize"] = bool(maximize)
            bst = xgb.train(
                params, dtr,
                num_boost_round=self.num_boost_round,
                evals=evals,
                evals_result=evals_result,
                verbose_eval=False,
                **kwargs,
            )
            self.boosters_.append(bst)
            # `best_iteration` only set when early stopping fired; otherwise
            # use the full trained range.
            try:
                bi = int(bst.best_iteration)
            except Exception:
                bi = self.num_boost_round - 1

            diag: dict[str, object] = {
                "seed": int(seed),
                "selected_round": int(bi + 1),
                "metric_best_round": int(bi + 1),
            }
            self.selection_diagnostics_.append(diag)
            self.best_iters_.append(bi)
        return self

    @property
    def best_iteration(self) -> int:
        """Average of per-seed best iterations (use to size refits)."""
        if not self.best_iters_:
            return self.num_boost_round - 1
        return int(round(float(np.mean(self.best_iters_))))

    # -------------------------------------------------------------- predict
    def _predict_per_seed(self, X: pd.DataFrame) -> np.ndarray:
        """Returns shape (n_seeds, n_rows). Respects each booster's best_iteration."""
        if not self.boosters_:
            raise RuntimeError("Model not fit yet.")
        dm = xgb.DMatrix(to_float32(X))
        rows = []
        for b, bi in zip(self.boosters_, self.best_iters_):
            rows.append(b.predict(dm, iteration_range=(0, bi + 1)))
        return np.asarray(rows)

    def predict_per_seed(self, X: pd.DataFrame) -> np.ndarray:
        return self._predict_per_seed(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Aggregate per-seed predictions.

        - 'score': mean of raw scores (used by the frozen benchmark runs).
        - 'rank': per-date rank each seed's scores then average ranks.
        """
        per = self._predict_per_seed(X)  # (S, N)
        return aggregate_seed_predictions(per, X.index, self.ensemble_method)

"""MLP ranker trained with a LambdaRankIC-style pairwise objective.

This model keeps the same fit/predict/best_iteration contract as the current
XGBoost ranker so the rest of the pipeline can switch models via config.
"""
from __future__ import annotations

import logging

import copy
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn

from .model_common import aggregate_seed_predictions, descending_rank, query_slices, to_float32
from .model_neural_common import (
    activation as _activation,
    corrcoef as _corrcoef,
    device as _device,
    encode_targets_for_loss as _encode_targets_for_loss,
    hard_rank_desc as _hard_rank_desc,
    hard_rank_ic_loss as _hard_rank_ic_loss,
    lambdarank_ic_loss as _lambdarank_ic_loss,
    margin_ranking_loss as _margin_ranking_loss,
    query_dataset as _shared_query_dataset,
    rankcosine_loss as _rankcosine_loss,
    ranknet_pairwise_loss as _ranknet_pairwise_loss,
    sample_pairs as _sample_pairs,
    seed_everything as _seed_everything,
    soft_spearman_loss as _soft_spearman_loss,
)


class _MLPScorer(nn.Module):
    class _PlainBlock(nn.Module):
        def __init__(
            self,
            input_dim: int,
            hidden_dim: int,
            dropout: float,
            activation: str,
            use_layer_norm: bool,
        ) -> None:
            super().__init__()
            self.fc = nn.Linear(input_dim, hidden_dim)
            self.activation = _activation(activation)
            self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
            self.norm = nn.LayerNorm(hidden_dim) if use_layer_norm else nn.Identity()

        def forward(self, X: torch.Tensor) -> torch.Tensor:
            hidden = self.fc(X)
            hidden = self.activation(hidden)
            hidden = self.dropout(hidden)
            return self.norm(hidden)

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        dropout: float,
        activation: str,
        use_layer_norm: bool,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        width = input_dim
        for hidden in hidden_dims:
            hidden = int(hidden)
            if hidden <= 0:
                continue
            blocks.append(
                _MLPScorer._PlainBlock(
                    input_dim=width,
                    hidden_dim=hidden,
                    dropout=dropout,
                    activation=activation,
                    use_layer_norm=use_layer_norm,
                )
            )
            width = hidden
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Linear(width, 1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        hidden = X
        for block in self.blocks:
            hidden = block(hidden)
        return self.head(hidden).squeeze(-1)


def one_se_epoch(means: Sequence[float], ses: Sequence[float]) -> int:
    """Longest epoch whose validation loss is within one SE of the minimum.

    A raw argmin over a 12-date validation window is a noisy statistic: a third
    of all probe fits "peak" at epoch 1 or 2, which mostly reflects the curve
    wiggling rather than the signal being absorbed. Selecting the LARGEST epoch
    whose mean loss lies within one standard error of the best epoch's mean
    trains as long as the evidence cannot distinguish from optimal, which
    guards against deploying near-untrained, initialization-dominated models on
    the say-so of a noise fluctuation. Means are losses (lower is better).
    """
    if len(means) == 0:
        return 0
    means_arr = np.asarray(means, dtype=float)
    ses_arr = np.asarray(ses, dtype=float)
    best = int(np.nanargmin(means_arr))
    band = means_arr[best] + (ses_arr[best] if np.isfinite(ses_arr[best]) else 0.0)
    eligible = np.flatnonzero(means_arr <= band)
    return int(eligible.max()) if eligible.size else best


@dataclass
class LambdaRankICMLPRanker:
    config: dict
    max_epochs: int = 40
    early_stopping_rounds: int = 8
    seeds: Sequence[int] = (0,)
    ensemble_method: str = "rank"
    models_: list[_MLPScorer] = field(default_factory=list)
    best_iters_: list[int] = field(default_factory=list)
    best_iters_one_se_: list[int] = field(default_factory=list)
    device_: str = "cpu"

    # Every key any code path reads from `config`. Unknown keys are warned
    # about loudly rather than silently ignored: a typo'd hyperparameter that
    # reverts to its default while metadata records the typo'd value is a
    # reproducibility hazard. Warning, not raising, because the
    # merged dict legitimately carries runner-level knobs.
    _ALLOWED_CONFIG_KEYS = frozenset({
        "activation", "batch_queries", "dropout",
        "grad_clip", "hidden_dims", "input_encoder",
        "lambda_reduction", "learning_rate",
        "loss", "lr_scheduler", "margin",
        "max_pairs_per_query", "pair_sampling", "sigma", "soft_rank_temperature",
        "target_rank_mode", "temperature", "use_layer_norm",
        "weight_decay", "weight_l1",
        # consumed upstream by model_factory / the runner but carried in the dict
        "epochs", "patience",
        "training_schedule", "fixed_epochs",
    })

    def __post_init__(self) -> None:
        unknown = sorted(set(self.config) - self._ALLOWED_CONFIG_KEYS)
        if unknown:
            logging.getLogger("model_mlp").warning(
                "model.mlp config contains keys no code reads (typo? removed knob?): %s",
                ", ".join(unknown),
            )

    def _loss_name(self) -> str:
        name = str(self.config.get("loss", "lambdarank_ic") or "lambdarank_ic").strip().lower().replace("-", "_")
        aliases = {
            "lambda_rank_ic": "lambdarank_ic",
            "ranknet": "ranknet_pairwise",
            "pairwise": "ranknet_pairwise",
            "pairwise_bce": "ranknet_pairwise",
            "ranknet_bce": "ranknet_pairwise",
            "hinge": "margin_ranking",
            "margin": "margin_ranking",
            "margin_rank": "margin_ranking",
            "hinge_margin": "margin_ranking",
            "margin_ranking_loss": "margin_ranking",
            "spearman": "soft_spearman",
            "softspearman": "soft_spearman",
            "spearman_ic": "soft_spearman",
            "rank_cosine": "rankcosine",
        }
        name = aliases.get(name, name)
        allowed = {
            "lambdarank_ic", "ranknet_pairwise", "margin_ranking",
            "soft_spearman", "rankcosine",
        }
        if name not in allowed:
            raise ValueError(f"model.mlp.loss must be one of {sorted(allowed)}")
        return name

    def _query_dataset(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ):
        return _shared_query_dataset(X, y, target_mode=str(self.config.get("target_rank_mode", "gaussian")))

    @staticmethod
    def _unpack_query(query):
        query_t = tuple(query)
        if len(query_t) == 2:
            x_np, target_np = query_t
            return x_np, target_np, None, None
        if len(query_t) == 4:
            x_np, target_np, raw_np, extras = query_t
            return x_np, target_np, raw_np, extras
        raise ValueError("unexpected query payload")

    def _build_model(self, input_dim: int) -> _MLPScorer:
        hidden_dims = tuple(int(v) for v in self.config.get("hidden_dims", (128, 64)))
        return _MLPScorer(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            dropout=float(self.config.get("dropout", 0.1)),
            activation=str(self.config.get("activation", "gelu")),
            use_layer_norm=bool(self.config.get("use_layer_norm", False)),
        )

    def _check_scheduler_config(self) -> None:
        # The thesis trains at a constant learning rate; the generator forces
        # ``lr_scheduler: none`` into every cell and the verifier asserts it.
        # Only "none" is accepted, so a config asking for a schedule fails here
        # rather than training a cell no other cell can be compared against.
        name = str(self.config.get("lr_scheduler", "none") or "none").strip().lower()
        if name != "none":
            raise ValueError(
                "model.mlp.lr_scheduler was retired: the thesis uses a constant "
                f"learning rate and only 'none' is accepted (got {name!r})."
            )

    def _weight_l1_penalty(self, model: _MLPScorer) -> torch.Tensor:
        weight_l1 = float(self.config.get("weight_l1", 0.0))
        if weight_l1 <= 0:
            return next(model.parameters()).new_tensor(0.0)
        penalties = [
            param.abs().mean()
            for name, param in model.named_parameters()
            if param.requires_grad and param.ndim >= 2 and "bias" not in name
        ]
        if not penalties:
            return next(model.parameters()).new_tensor(0.0)
        return float(weight_l1) * torch.stack(penalties).mean()

    def _run_epoch(
        self,
        model: _MLPScorer,
        queries,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        rng: np.random.Generator,
    ) -> float:
        model.train()
        batch_queries = max(int(self.config.get("batch_queries", 4)), 1)
        order = np.arange(len(queries))
        loss_name = self._loss_name()
        rng.shuffle(order)
        losses: list[float] = []
        prev_long: torch.Tensor | None = None
        prev_short: torch.Tensor | None = None
        for start in range(0, len(order), batch_queries):
            batch = order[start:start + batch_queries]
            optimizer.zero_grad(set_to_none=True)
            batch_losses: list[torch.Tensor] = []
            for idx in batch:
                x_np, target_np, raw_np, extras = self._unpack_query(queries[int(idx)])
                x = torch.as_tensor(x_np, device=device)
                target = torch.as_tensor(target_np, device=device)
                scores = model(x)
                temperature = float(self.config.get("temperature", 1.0))
                if loss_name == "ranknet_pairwise":
                    loss = _ranknet_pairwise_loss(
                        scores,
                        target,
                        rng=rng,
                        max_pairs=int(self.config.get("max_pairs_per_query", 4096)),
                        temperature=temperature,
                        pair_sampling=str(self.config.get("pair_sampling", "uniform")),
                    )
                elif loss_name == "margin_ranking":
                    loss = _margin_ranking_loss(
                        scores,
                        target,
                        rng=rng,
                        max_pairs=int(self.config.get("max_pairs_per_query", 4096)),
                        margin=float(self.config.get("margin", 1.0)),
                        pair_sampling=str(self.config.get("pair_sampling", "uniform")),
                    )
                elif loss_name == "soft_spearman":
                    loss = _soft_spearman_loss(
                        scores,
                        target,
                        temperature=float(self.config.get("soft_rank_temperature", temperature)),
                    )
                elif loss_name == "rankcosine":
                    loss = _rankcosine_loss(scores, target)
                else:
                    loss = _lambdarank_ic_loss(
                        scores,
                        target,
                        rng=rng,
                        max_pairs=int(self.config.get("max_pairs_per_query", 4096)),
                        sigma=float(self.config.get("sigma", 1.0)),
                        pair_sampling=str(self.config.get("pair_sampling", "uniform")),
                        reduction=str(self.config.get("lambda_reduction", "sum")),
                    )
                batch_losses.append(loss)
            if not batch_losses:
                continue
            batch_loss = torch.stack(batch_losses).mean()
            batch_loss = batch_loss + self._weight_l1_penalty(model)
            batch_loss.backward()
            grad_clip = float(self.config.get("grad_clip", 1.0))
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            losses.extend(float(loss.detach().cpu()) for loss in batch_losses)
        return float(np.mean(losses)) if losses else float("inf")

    def _evaluate(
        self,
        model: _MLPScorer,
        queries,
        device: torch.device,
    ) -> float:
        model.eval()
        vals: list[float] = []
        with torch.no_grad():
            for query in queries:
                x_np, target_np, raw_np, extras = self._unpack_query(query)
                x = torch.as_tensor(x_np, device=device)
                target = torch.as_tensor(target_np, device=device)
                scores = model(x)
                # Model selection / early stopping uses a common validation Rank IC
                # criterion for EVERY ranking loss (via hard_rank_ic_loss below), so
                # no objective is selected on its own training metric.
                loss = _hard_rank_ic_loss(scores, target)
                vals.append(float(loss.detach().cpu()))
        return float(np.mean(vals)) if vals else float("inf")

    def _evaluate_stats(
        self,
        model: _MLPScorer,
        queries,
        device: torch.device,
    ) -> tuple[float, float]:
        """(mean, standard error of the mean) of the per-query validation loss.

        The SE feeds the one-SE stopping rule: with ~12 validation dates the
        argmin epoch is noise-dominated, so the selection needs to know how
        precisely each epoch's mean is measured.
        """
        model.eval()
        vals: list[float] = []
        with torch.no_grad():
            for query in queries:
                x_np, target_np, raw_np, extras = self._unpack_query(query)
                x = torch.as_tensor(x_np, device=device)
                target = torch.as_tensor(target_np, device=device)
                loss = _hard_rank_ic_loss(model(x), target)
                vals.append(float(loss.detach().cpu()))
        if not vals:
            return float("inf"), float("nan")
        arr = np.asarray(vals, dtype=float)
        se = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else float("nan")
        return float(arr.mean()), se

    def fit(
        self,
        X_tr: pd.DataFrame,
        y_tr: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> "LambdaRankICMLPRanker":
        input_encoder = str(self.config.get("input_encoder", "none") or "none").strip().lower()
        if input_encoder != "none":
            raise ValueError("model.mlp.input_encoder must be 'none' in the thesis-only repository")
        X_tr = X_tr.sort_index()
        X_val = X_val.sort_index() if X_val is not None and len(X_val) > 0 else None

        train_queries = self._query_dataset(X_tr, y_tr)
        val_queries = self._query_dataset(X_val, y_val) if X_val is not None and y_val is not None and len(X_val) > 0 else []
        if not train_queries:
            raise ValueError("MLP ranker requires at least one non-empty query")

        device = _device()
        self.device_ = str(device)
        self.models_ = []
        self.best_iters_ = []
        self.best_iters_one_se_ = []
        input_dim = int(X_tr.shape[1])

        for seed in self.seeds:
            _seed_everything(int(seed))
            rng = np.random.default_rng(int(seed))
            model = self._build_model(input_dim).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=float(self.config.get("learning_rate", 1e-3)),
                weight_decay=float(self.config.get("weight_decay", 1e-4)),
            )

            if not val_queries:
                # Fixed-budget fit: train for exactly `max_epochs` epochs and
                # keep the FINAL weights. No per-epoch evaluation, no scheduler
                # keyed to a training metric, no checkpoint reversion -- the
                # previous behaviour silently selected the epoch with the best
                # TRAINING rank IC and stepped the plateau scheduler on that
                # same training metric, a selection rule the manuscript never
                # stated. The number of epochs IS the rule.
                n_epochs = max(int(self.max_epochs), 1)
                for _ in range(n_epochs):
                    self._run_epoch(model, train_queries, optimizer, device, rng)
                model.eval()
                self.models_.append(model)
                self.best_iters_.append(int(n_epochs - 1))
                self.best_iters_one_se_.append(int(n_epochs - 1))
                continue

            # Probe fit: early stopping on the common validation Rank IC with
            # the configured patience. Records the full (mean, SE) validation
            # curve so the caller can apply the one-SE rule.
            self._check_scheduler_config()
            best_state = copy.deepcopy(model.state_dict())
            best_loss = float("inf")
            best_epoch = max(int(self.max_epochs) - 1, 0)
            stale_epochs = 0
            val_means: list[float] = []
            val_ses: list[float] = []

            for epoch in range(max(int(self.max_epochs), 1)):
                self._run_epoch(model, train_queries, optimizer, device, rng)
                metric, metric_se = self._evaluate_stats(model, val_queries, device)
                val_means.append(metric)
                val_ses.append(metric_se)
                if metric + 1e-6 < best_loss:
                    best_loss = metric
                    best_epoch = epoch
                    best_state = copy.deepcopy(model.state_dict())
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                if self.early_stopping_rounds and stale_epochs >= int(self.early_stopping_rounds):
                    break

            model.load_state_dict(best_state)
            model.eval()
            self.models_.append(model)
            self.best_iters_.append(int(best_epoch))
            self.best_iters_one_se_.append(one_se_epoch(val_means, val_ses))
        return self

    @property
    def best_iteration(self) -> int:
        if not self.best_iters_:
            return max(int(self.max_epochs) - 1, 0)
        return int(round(float(np.mean(self.best_iters_))))

    @property
    def best_iteration_one_se(self) -> int:
        """Longest epoch statistically indistinguishable from the validation
        optimum (see `one_se_epoch`). Falls back to `best_iteration` when no
        validation curve was recorded."""
        if not self.best_iters_one_se_:
            return self.best_iteration
        return int(round(float(np.mean(self.best_iters_one_se_))))

    def _predict_per_seed(self, X: pd.DataFrame) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("Model not fit yet.")
        X_sorted = X.sort_index()
        arr = to_float32(X_sorted)
        slices = query_slices(X_sorted.index.get_level_values("rebalance_date"))
        out: list[np.ndarray] = []
        device = torch.device(self.device_)
        with torch.no_grad():
            for model in self.models_:
                pieces: list[np.ndarray] = []
                for sl in slices:
                    xb = torch.as_tensor(np.array(arr[sl], copy=True), device=device)
                    pieces.append(model(xb).detach().cpu().numpy())
                out.append(np.concatenate(pieces) if pieces else np.asarray([], dtype=np.float32))
        return np.asarray(out)

    def predict_per_seed(self, X: pd.DataFrame) -> np.ndarray:
        X_sorted = X.sort_index()
        per_sorted = self._predict_per_seed(X_sorted)
        if X_sorted.index.equals(X.index):
            return per_sorted
        order = X_sorted.index.get_indexer(X.index)
        if (order < 0).any():
            raise ValueError("predict_per_seed requires X to have a unique, alignable index")
        return per_sorted[:, order]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_sorted = X.sort_index()
        pred_sorted = aggregate_seed_predictions(self._predict_per_seed(X_sorted), X_sorted.index, self.ensemble_method)
        return (pd.Series(pred_sorted, index=X_sorted.index)
                  .reindex(X.index)
                  .to_numpy(dtype=np.float32, copy=False))


SoftRankICMLPRanker = LambdaRankICMLPRanker
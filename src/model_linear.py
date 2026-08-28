"""Linear ranking benchmarks: ordinary least squares and elastic net.

Role in the thesis
------------------
The 12--1 momentum rule of :mod:`sec:meth-benchmark` differs from the fitted
models on three axes at once: the information set (one feature against 144), the
functional form (a fixed rule against a fitted map), and the estimation protocol
(none against walk-forward training). A gap measured against it therefore cannot
be decomposed -- it is uninterpretable as a statement about what the machinery
contributes. This module supplies the missing rung: a model that sees the same
144 characteristics through the same walk-forward protocol, the same folds, the
same target encoding and the same portfolio rules, and differs from the neural
cells only in functional form.

It serves a second purpose that the tree control cannot. The representation
mechanism proposed in the thesis is optimisation geometry: the spacing of the
inputs sets the local curvature of the loss surface and the relative magnitude
of the gradients different regions of the cross-section generate. Ordinary least
squares has a closed-form solution and no optimiser at all. Yet OLS on
``Phi^{-1}(u)`` is not the same fit as OLS on ``u``, because a linear function of
the normal score is a non-linear function of the uniform rank. A representation
effect that survives here is therefore a functional-form effect and not an
optimisation effect, which separates two channels the threshold-invariance
argument of ``sec:meth-tree`` leaves entangled.

Orientation contract
--------------------
This is the one place a sign error would silently invert the strategy rather
than crash, so the convention is stated rather than inferred.

``encode_targets_for_loss`` returns a SMALLER-IS-BETTER target, because the
neural ranking losses require it: ``_orient_pairs`` treats the smaller encoded
value as the better item, and the pairwise losses then push that item's score
UP. The portfolio layer takes the resulting orientation literally --
``_select_long_short`` sorts scores descending and sends the highest to the long
leg. So model output is larger-is-better even though the training target is
smaller-is-better.

This module sidesteps the double negative entirely by fitting on
``transform_by_date(y, mode)``, which is larger-is-better by construction.
Predictions therefore carry the
orientation the backtester expects with no sign flip anywhere. ``test_orientation``
in ``tests/test_model_linear.py`` pins this down against a synthetic panel.

Why features are standardised
-----------------------------
The three representation arms put the features on different scales: the centred
percentile spans +/-0.5, the normal score about +/-3.1, and the scale-matched
encoding +/-1.73. An elastic-net penalty is not scale-free, so fitting the
raw arms would confound the representation contrast with a difference in
effective penalty strength -- the percentile arm would be penalised roughly six
times more heavily per unit of signal. Features are therefore centred and scaled
using training-fold moments only, which makes the penalty comparable across arms
and leaves the contrast carrying only the shape of the mapping. For OLS the
standardisation is an affine reparameterisation and does not change fitted
values; it is applied anyway for numerical conditioning, since 144 rank
characteristics are heavily collinear.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from .rank_transforms import transform_by_date

log = logging.getLogger("model_linear")

#: Estimators this benchmark admits. Anything else is a configuration error.
SUPPORTED_ESTIMATORS = ("ols", "elastic_net")

#: Default penalty path for the elastic net, selected on validation Rank IC.
DEFAULT_ALPHAS = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


def _rank_ic(pred: np.ndarray, actual: np.ndarray, dates: np.ndarray) -> float:
    """Mean per-date Spearman correlation between prediction and realised return.

    This is the selection criterion the XGBoost benchmark already uses
    (``validation_metric: rankic``), reused here so the two benchmarks share a
    selection protocol and neither is tuned on a criterion of its own.
    """
    frame = pd.DataFrame({"p": pred, "a": actual, "d": dates}).replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    if frame.empty:
        return float("nan")

    def _corr(g: pd.DataFrame) -> float:
        # At the top of the penalty path every coefficient can be zero, making
        # the prediction constant within a date. Spearman is undefined there and
        # scipy warns; the date simply carries no information, so drop it rather
        # than let a warning storm obscure the run log.
        if len(g) < 3 or g["p"].nunique() < 2 or g["a"].nunique() < 2:
            return float("nan")
        return float(g["p"].corr(g["a"], method="spearman"))

    per_date = frame.groupby("d", sort=False).apply(_corr, include_groups=False)
    per_date = per_date.replace([np.inf, -np.inf], np.nan).dropna()
    return float(per_date.mean()) if len(per_date) else float("nan")


@dataclass
class LinearRanker:
    """OLS / elastic-net scorer with the interface the walk-forward runner expects.

    The model is deterministic, so the seed ensemble that the neural and tree
    cells rely on collapses to a single fit. ``predict_per_seed`` returns one
    row rather than pretending to a dispersion the estimator does not have;
    ``aggregate_seed_predictions`` and ``percentile_rank_dispersion`` both handle
    a single-seed array, the latter returning exact zeros. That is the honest
    representation and it is also informative: it removes the seed-dispersion
    channel that ``sec:rep-mechanism`` advances as a candidate mechanism.
    """

    params: dict = field(default_factory=dict)
    seeds: Sequence[int] = (0,)
    ensemble_method: str = "score"

    coef_: np.ndarray | None = None
    intercept_: float = 0.0
    feature_names_: list[str] = field(default_factory=list)
    center_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    selected_alpha_: float | None = None
    selection_path_: list[dict] = field(default_factory=list)
    selection_source_: str = ""
    n_train_rows_: int = 0

    # ------------------------------------------------------------------ setup
    def _estimator(self) -> str:
        name = str(self.params.get("estimator", "ols") or "ols").strip().lower()
        name = {"linear": "ols", "lstsq": "ols", "enet": "elastic_net",
                "elasticnet": "elastic_net"}.get(name, name)
        if name not in SUPPORTED_ESTIMATORS:
            raise ValueError(
                f"model.linear.estimator must be one of {SUPPORTED_ESTIMATORS}; "
                f"received {name!r}"
            )
        return name

    def _target_mode(self) -> str:
        return str(self.params.get("target_rank_mode", "gaussian") or "gaussian")

    def _encode_target(self, y: pd.Series, index: pd.MultiIndex) -> np.ndarray:
        """Within-date target encoding, larger-is-better (see module docstring)."""
        series = pd.Series(
            pd.to_numeric(y, errors="coerce").to_numpy(dtype=np.float64, copy=False),
            index=index,
        )
        return transform_by_date(series, self._target_mode()).to_numpy(
            dtype=np.float64, copy=False
        )

    def _design(self, X: pd.DataFrame, fit: bool) -> np.ndarray:
        if fit:
            self.feature_names_ = list(X.columns)
        elif list(X.columns) != self.feature_names_:
            X = X.reindex(columns=self.feature_names_)
        arr = X.to_numpy(dtype=np.float64, copy=True)

        if fit:
            n_bad = int((~np.isfinite(arr)).sum())
            if n_bad:
                log.warning(
                    "linear ranker: %d non-finite feature cells in the training "
                    "fold; imputing to the training-column mean", n_bad
                )
            arr = np.where(np.isfinite(arr), arr, np.nan)
            self.center_ = np.nanmean(arr, axis=0)
            self.center_ = np.where(np.isfinite(self.center_), self.center_, 0.0)
            arr = np.where(np.isfinite(arr), arr, self.center_)
            scale = arr.std(axis=0, ddof=0)
            # A constant column carries no information; leaving its scale at 0
            # would divide by zero, and setting it to 1 leaves it at its mean of
            # exactly 0 after centring, so it drops out of the fit harmlessly.
            self.scale_ = np.where(scale > 1e-12, scale, 1.0)
        else:
            if self.center_ is None or self.scale_ is None:
                raise RuntimeError("Model not fit yet.")
            arr = np.where(np.isfinite(arr), arr, self.center_)

        return (arr - self.center_) / self.scale_

    # -------------------------------------------------------------------- fit
    def fit(
        self,
        X_tr: pd.DataFrame,
        y_tr: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        **_ignored,
    ) -> "LinearRanker":
        # Extra keyword arguments (val_fwd, val_panel, val_risk_cache) are
        # accepted for interface parity with the generic runner and unused: this
        # benchmark selects on validation Rank IC alone, as the tree does.
        if len(self.seeds) > 1:
            log.info(
                "linear ranker is deterministic; %d configured seeds collapse to "
                "one fit and per-seed dispersion is exactly zero", len(self.seeds)
            )

        target = self._encode_target(y_tr.reindex(X_tr.index), X_tr.index)
        keep = np.isfinite(target)
        if keep.sum() < 2:
            raise ValueError("linear ranker requires at least two finite targets")

        A = self._design(X_tr, fit=True)[keep]
        t = target[keep]
        dates = X_tr.index.get_level_values("rebalance_date").to_numpy()[keep]
        self.n_train_rows_ = int(keep.sum())

        estimator = self._estimator()
        if estimator == "ols":
            self._fit_ols(A, t)
        else:
            self._fit_elastic_net(A, t, dates, X_val, y_val)
        return self

    def _fit_ols(self, A: np.ndarray, t: np.ndarray) -> None:
        # `lstsq` returns the minimum-norm solution through the SVD, so a
        # rank-deficient design -- which 144 collinear rank characteristics can
        # easily produce -- yields a stable answer instead of the blow-up the
        # normal equations would give.
        centred_t = t - t.mean()
        coef, _residuals, rank, _sv = np.linalg.lstsq(A, centred_t, rcond=None)
        if rank < A.shape[1]:
            log.info(
                "linear ranker: design matrix rank %d < %d columns; using the "
                "minimum-norm least-squares solution", int(rank), A.shape[1]
            )
        self.coef_ = np.asarray(coef, dtype=np.float64)
        self.intercept_ = float(t.mean())
        self.selected_alpha_ = None

    def _enet_path(self, A: np.ndarray, t: np.ndarray, alphas: Sequence[float]):
        """Coefficients for every penalty in ``alphas``, shape (n_features, n_alphas).

        Two structural choices make this affordable, and on this data they are
        the difference between minutes and milliseconds. The design has far more
        rows than columns (of order 200,000 against 144), so the 144x144 Gram
        matrix is formed once and coordinate descent iterates against it instead
        of re-touching the full panel on every sweep. And a descending penalty
        path warm-starts each solve from the previous solution rather than from
        zero.

        The first version fitted each penalty independently and took roughly
        eight minutes per fold. That was not the row count -- it was
        conditioning. 144 rank characteristics are heavily collinear (a Gram
        condition number of order 1e4 on representative data), and coordinate
        descent on a badly conditioned design runs to its iteration cap. The
        Gram form makes each iteration cost O(p^2) rather than O(n*p), so the
        same iteration count becomes cheap: the full eight-penalty path measures
        about 0.4 seconds where the independent fits did not finish eight
        penalties in 110 seconds. ``precompute`` must be the matrix itself here;
        scikit-learn's ``enet_path`` rejects ``precompute=True``.

        ``A`` is already column-centred by ``_design`` and ``t`` is centred here,
        so no intercept is fitted inside the path; it is restored as the target
        mean by the caller. A within-date rank correlation is invariant to an
        additive constant anyway, so the intercept never affects selection.
        """
        from sklearn.linear_model import enet_path

        A = np.ascontiguousarray(A, dtype=np.float64)
        t = np.ascontiguousarray(t, dtype=np.float64)
        gram = A.T @ A
        _alphas, coefs, _gaps = enet_path(
            A, t,
            l1_ratio=float(self.params.get("l1_ratio", 0.5)),
            alphas=np.asarray(alphas, dtype=np.float64),
            precompute=gram,
            max_iter=int(self.params.get("max_iter", 5000)),
            tol=float(self.params.get("tol", 1e-3)),
        )
        return coefs

    def _fit_elastic_net(
        self,
        A: np.ndarray,
        t: np.ndarray,
        dates: np.ndarray,
        X_val: pd.DataFrame | None,
        y_val: pd.Series | None,
    ) -> None:
        """Select the penalty on validation Rank IC, then refit on everything.

        The walk-forward runner calls ``fit`` twice per fold: once with a
        validation block (the probe) and once without it (the refit on train
        plus validation). It carries the probe's answer across only through
        ``best_iteration``, which is a round budget -- there is no channel for a
        penalty. Falling back to a fixed alpha on the refit would therefore
        discard the selection on every fold and quietly turn this arm into
        "smallest penalty in the grid", so when no external validation block is
        supplied the model carves its own from the tail of the training window.
        That holdout is strictly earlier than the test fold, so the protocol's
        causal ordering is preserved, and the final coefficients are always fit
        on the full data the runner handed over.
        """
        try:
            from sklearn.linear_model import enet_path  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The elastic-net benchmark requires scikit-learn. Install "
                "dependencies from requirements.txt."
            ) from exc

        # Descending, so each solve warm-starts from the previous one.
        alphas = sorted((float(a) for a in self.params.get("alphas", DEFAULT_ALPHAS)),
                        reverse=True)

        if X_val is not None and y_val is not None and len(X_val) > 0:
            A_sel, t_sel = A, t
            A_val = self._design(X_val, fit=False)
            val_actual = pd.to_numeric(
                y_val.reindex(X_val.index), errors="coerce"
            ).to_numpy(dtype=np.float64, copy=False)
            val_dates = X_val.index.get_level_values("rebalance_date").to_numpy()
            self.selection_source_ = "external"
        else:
            uniq = pd.unique(dates)
            frac = float(self.params.get("internal_val_fraction", 0.2))
            n_hold = int(max(1, round(len(uniq) * frac)))
            if len(uniq) - n_hold < 2:
                raise ValueError(
                    "elastic net needs at least two training dates outside the "
                    f"internal holdout; got {len(uniq)} dates"
                )
            hold = set(uniq[-n_hold:])
            mask = np.array([d in hold for d in dates])
            A_sel, t_sel = A[~mask], t[~mask]
            A_val, val_dates = A[mask], dates[mask]
            # Rank IC against the encoded target is a monotone relabelling of
            # Rank IC against the raw return within each date, so the criterion
            # is the same one the external branch uses.
            val_actual = t[mask]
            self.selection_source_ = "internal-holdout"

        t_sel_c = t_sel - t_sel.mean()
        coefs = self._enet_path(A_sel, t_sel_c, alphas)

        self.selection_path_ = []
        best = (-np.inf, None)
        for k, alpha in enumerate(alphas):
            beta = coefs[:, k]
            score = _rank_ic(A_val @ beta, val_actual, val_dates)
            self.selection_path_.append({
                "alpha": alpha, "val_rank_ic": score,
                "n_nonzero": int((np.abs(beta) > 0).sum()),
            })
            criterion = score if np.isfinite(score) else -np.inf
            if criterion > best[0]:
                best = (criterion, alpha)

        if best[1] is None:  # pragma: no cover -- every alpha degenerate
            raise RuntimeError("elastic net: no penalty produced a finite Rank IC")

        self.selected_alpha_ = float(best[1])
        # Final coefficients on everything the runner handed over. When selection
        # used an external block, A_sel is already the full design and the path
        # column could be reused; refitting unconditionally keeps the two branches
        # on one code path at the cost of a single extra solve.
        final = self._enet_path(A, t - t.mean(), [self.selected_alpha_])[:, 0]
        self.coef_ = np.asarray(final, dtype=np.float64)
        self.intercept_ = float(t.mean())
        log.info(
            "linear ranker: alpha=%g selected on %s (val Rank IC %.4f); "
            "%d/%d non-zero coefficients",
            self.selected_alpha_, self.selection_source_, best[0],
            int((np.abs(self.coef_) > 0).sum()), len(self.coef_),
        )

    # ---------------------------------------------------------------- predict
    @property
    def best_iteration(self) -> int:
        """No boosting rounds or epochs exist here; the refit is a single solve."""
        return 0

    def _raw_predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model not fit yet.")
        return self._design(X, fit=False) @ self.coef_ + self.intercept_

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Score with larger-is-better orientation, aligned to ``X.index``.

        The estimator is row-independent, so no sorting or realignment is
        needed: row ``i`` of the output corresponds to row ``i`` of ``X``.
        """
        return self._raw_predict(X).astype(np.float32, copy=False)

    def predict_per_seed(self, X: pd.DataFrame) -> np.ndarray:
        """Shape ``(1, n_rows)``: the model is deterministic, so there is one row."""
        return self._raw_predict(X).astype(np.float32, copy=False)[None, :]

    def coefficient_table(self) -> pd.DataFrame:
        """Standardised coefficients, largest absolute weight first."""
        if self.coef_ is None:
            raise RuntimeError("Model not fit yet.")
        return (pd.DataFrame({"feature": self.feature_names_, "coef": self.coef_})
                  .assign(abs_coef=lambda d: d["coef"].abs())
                  .sort_values("abs_coef", ascending=False)
                  .drop(columns="abs_coef")
                  .reset_index(drop=True))

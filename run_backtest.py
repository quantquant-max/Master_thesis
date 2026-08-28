"""End-to-end runner.

Usage (from project root):
    python run_backtest.py                          # frozen params from YAML
    python run_backtest.py --refresh-cache          # rebuild data/feature caches

Outputs (all under the run's own directory, outputs/reports/runs/<name>/):
    scores.parquet, per_seed_scores.parquet, summary.json, pnl.parquet,
    evaluation_series.parquet, metadata.json
outputs/reports/latest_run.json points at the most recent run; no shared-name
copies are written, so sequential sweep cells can never clobber each other.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata as importlib_metadata
import json
import logging
import platform
import sys
import traceback
from datetime import date, datetime, timezone
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src import data_loader, features as feats_mod, labels as labels_mod
from src import model_factory, splits as splits_mod
from src import backtest as bt_mod, metrics as metrics_mod
from src import evaluation as eval_mod
from src import factor_regression as fac_mod
from src.model_common import aggregate_seed_predictions, percentile_rank_dispersion, rank_percentiles
from src.config import (
    BACKTEST, CACHE_DIR, DATA_FILE, DATA_SOURCE, FEATURES,
    LABELS, MODEL, REPORTS_DIR, SPLITS, UNIVERSE, CONFIG_FILE,
    GPU, STATS,
    AUX_RATIOS_FILE, AUX_FUNDAMENTALS_FILE, AUX_RECOMMENDATIONS_FILE, AUX_SUE_FILE,
    effective_execution_lag_days, effective_return_convention,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("backtest")


def _attach_run_loggers(run_dir: Path, *, append_run_log: bool = False) -> list[logging.Handler]:
    root_logger = logging.getLogger()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    handlers: list[logging.Handler] = []
    for path, mode in (
        (REPORTS_DIR / "last_run.log", "w"),
        (run_dir / "run.log", "a" if append_run_log else "w"),
    ):
        handler = logging.FileHandler(path, mode=mode, encoding="utf-8")
        handler.setLevel(logging.INFO)
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
        handlers.append(handler)
    return handlers


def _detach_run_loggers(handlers: list[logging.Handler]) -> None:
    root_logger = logging.getLogger()
    for handler in handlers:
        root_logger.removeHandler(handler)
        handler.close()


def _to_jsonable(value):
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if value is pd.NA:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, pd.Timedelta):
        return str(value)
    if isinstance(value, pd.Index):
        return [_to_jsonable(v) for v in value.tolist()]
    if isinstance(value, pd.Series):
        return [_to_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.ndarray):
        return [_to_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _json_dumps(value) -> str:
    return json.dumps(_to_jsonable(value), indent=2, sort_keys=False)


def _save_xgboost_diagnostics(
    run_dir: Path,
    ranker,
    feature_names: list[str],
    *,
    model_stem: str = "xgboost",
) -> dict[str, Path] | None:
    """Persist fitted XGBoost boosters and their endogenous importances.

    These artifacts are taken from the *actual fitted run* (not a notebook-side
    reconstruction) so downstream diagnostics can analyze feature importance
    without retraining a probe model.
    """
    boosters = getattr(ranker, "boosters_", None)
    if not boosters:
        return None

    out_dir = run_dir / "xgboost_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_list = list(feature_names)
    records: list[dict] = []
    aggregated: dict[str, pd.Series] = {}
    for imp_type in ("gain", "weight", "cover"):
        cols: list[pd.Series] = []
        for seed_pos, booster in enumerate(boosters):
            raw = booster.get_score(importance_type=imp_type)
            mapped: dict[str, float] = {}
            for key, value in raw.items():
                if key in feature_list:
                    mapped[key] = float(value)
                elif key.startswith("f") and key[1:].isdigit():
                    idx = int(key[1:])
                    if 0 <= idx < len(feature_list):
                        mapped[feature_list[idx]] = float(value)
                else:
                    mapped[key] = float(value)
            s = pd.Series(mapped, dtype=float).rename(f"seed_{seed_pos}")
            cols.append(s)
            for feat, val in s.items():
                records.append(
                    {
                        "seed": int(seed_pos),
                        "importance_type": imp_type,
                        "feature": str(feat),
                        "value": float(val),
                    }
                )
        if cols:
            mat = pd.concat(cols, axis=1).fillna(0.0)
            aggregated[imp_type] = mat.mean(axis=1).rename(imp_type)
        else:
            aggregated[imp_type] = pd.Series(dtype=float, name=imp_type)

    per_seed_df = pd.DataFrame.from_records(records)
    per_seed_path = out_dir / f"{model_stem}_feature_importance_per_seed.parquet"
    per_seed_df.to_parquet(per_seed_path, index=False)

    agg_df = pd.concat(aggregated, axis=1).fillna(0.0)
    agg_df.index.name = "feature"
    agg_df = agg_df.sort_values("gain", ascending=False)
    agg_path = out_dir / f"{model_stem}_feature_importance.parquet"
    agg_df.to_parquet(agg_path)

    model_dir = out_dir / "boosters"
    model_dir.mkdir(parents=True, exist_ok=True)
    booster_paths: list[str] = []
    for seed_pos, booster in enumerate(boosters):
        path = model_dir / f"{model_stem}_seed{seed_pos}.json"
        booster.save_model(path)
        booster_paths.append(str(path))

    manifest = {
        "feature_names": feature_list,
        "importance_types": ["gain", "weight", "cover"],
        "n_boosters": int(len(boosters)),
        "booster_paths": booster_paths,
        "aggregate_importance": str(agg_path),
        "per_seed_importance": str(per_seed_path),
    }
    manifest_path = out_dir / f"{model_stem}_diagnostics_manifest.json"
    manifest_path.write_text(_json_dumps(manifest), encoding="utf-8")
    return {
        "manifest": manifest_path,
        "aggregate": agg_path,
        "per_seed": per_seed_path,
        "booster_dir": model_dir,
    }


def _xgboost_importance_frames(ranker, feature_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Return aggregate and per-seed XGBoost importance frames from fitted boosters."""
    boosters = getattr(ranker, "boosters_", None)
    if not boosters:
        return None

    feature_list = list(feature_names)
    per_seed_records: list[dict] = []
    aggregated: dict[str, pd.Series] = {}
    for imp_type in ("gain", "weight", "cover"):
        cols: list[pd.Series] = []
        for seed_pos, booster in enumerate(boosters):
            raw = booster.get_score(importance_type=imp_type)
            mapped: dict[str, float] = {}
            for key, value in raw.items():
                if key in feature_list:
                    mapped[key] = float(value)
                elif key.startswith("f") and key[1:].isdigit():
                    idx = int(key[1:])
                    if 0 <= idx < len(feature_list):
                        mapped[feature_list[idx]] = float(value)
                else:
                    mapped[key] = float(value)
            s = pd.Series(mapped, dtype=float).rename(f"seed_{seed_pos}")
            cols.append(s)
            for feat, val in s.items():
                per_seed_records.append(
                    {
                        "seed": int(seed_pos),
                        "importance_type": imp_type,
                        "feature": str(feat),
                        "value": float(val),
                    }
                )
        aggregated[imp_type] = pd.concat(cols, axis=1).fillna(0.0).mean(axis=1).rename(imp_type) if cols else pd.Series(dtype=float, name=imp_type)

    agg_df = pd.concat(aggregated, axis=1).fillna(0.0)
    agg_df.index.name = "feature"
    agg_df = agg_df.sort_values("gain", ascending=False)
    per_seed_df = pd.DataFrame.from_records(per_seed_records)
    return agg_df, per_seed_df


def _file_stamp(path) -> dict | None:
    """Content stamp (size + mtime) so an in-place file refresh under the same
    name invalidates the caches; a bare path cannot detect that."""
    if path is None:
        return None
    try:
        stat = Path(path).stat()
        return {"path": str(path), "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}
    except OSError:
        return {"path": str(path), "size": None, "mtime_ns": None}


def _cache_signature() -> dict:
    """Config fields that determine feature/fwd/label cache contents."""
    from src.config import FF_FACTORS_DAILY_FILE, FF_MOMENTUM_DAILY_FILE
    return _to_jsonable({
        # v7: the residualisation moved from FF3 to the five-factor set plus
        # momentum, so the factor inputs are two files rather than one.
        "cache_schema_version": 7,
        "data_file": _file_stamp(DATA_FILE),
        "data_source": DATA_SOURCE,
        "auxiliary_files": {
            "ratios": _file_stamp(AUX_RATIOS_FILE),
            "fundamentals": _file_stamp(AUX_FUNDAMENTALS_FILE),
            "recommendations": _file_stamp(AUX_RECOMMENDATIONS_FILE),
            "sue": _file_stamp(AUX_SUE_FILE),
        },
        # The daily factor files feed the residual-momentum and mean-reversion
        # blocks; they were absent from the signature, so replacing one silently
        # reused stale features (audit C5).
        "ff_factors_daily_file": _file_stamp(FF_FACTORS_DAILY_FILE),
        "ff_momentum_daily_file": _file_stamp(FF_MOMENTUM_DAILY_FILE),
        "universe": asdict(UNIVERSE),
        "features": asdict(FEATURES),
        "labels": asdict(LABELS),
        "cache_builder_sources": _cache_builder_source_hashes(),
        "effective_execution_lag_days": effective_execution_lag_days(BACKTEST),
        "effective_return_convention": effective_return_convention(BACKTEST, LABELS.return_convention),
    })


def _json_hash(value: dict) -> str:
    payload = json.dumps(_to_jsonable(value), sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _git_commit() -> str | None:
    try:
        import subprocess
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.stdout.strip()
    except Exception:
        return None


def _file_sha256(path: Path, chunk_size: int = 1 << 20) -> str | None:
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(chunk_size), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except Exception:
        return None


def _cache_builder_source_hashes() -> dict[str, str | None]:
    root = Path(__file__).resolve().parent
    files = [
        root / "src" / "data_loader.py",
        root / "src" / "features.py",
        root / "src" / "labels.py",
        root / "src" / "auxiliary_data.py",
        # rank_transforms implements the centred-percentile / normal-score
        # transforms that ARE the thesis treatment; editing it must invalidate
        # every feature cache (audit C5).
        root / "src" / "rank_transforms.py",
        # The factor loader defines the residualisation inputs for the momentum
        # and mean-reversion blocks; a change in its parsing changes features.
        root / "src" / "ff_factors.py",
        # dense_pivot reshapes every panel column the feature build consumes.
        root / "src" / "panel_ops.py",
    ]
    out: dict[str, str | None] = {}
    for path in files:
        if path.exists() and path.is_file():
            out[str(path.relative_to(root))] = _file_sha256(path.resolve())
    return out


def _pipeline_modules() -> list:
    """The `src` modules a cell's own output can depend on.

    Derived from the import graph rather than listed by hand, so a new import
    joins the set automatically. `src.inference` is reached only by the
    reporting scripts, so a change there cannot move a score and must not mark a
    finished cell stale.
    """
    import ast as _ast
    root = Path(__file__).resolve().parent
    src = root / "src"
    known = {p.stem for p in src.glob("*.py") if p.stem != "__init__"}

    def imports_of(path: Path) -> set:
        try:
            tree = _ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            return set()
        out = set()
        for node in _ast.walk(tree):
            if isinstance(node, _ast.ImportFrom):
                mod = node.module or ""
                if mod.startswith("src."):
                    out.add(mod.split(".")[1])
                elif node.level and mod:                 # from .backtest import x
                    out.add(mod.split(".")[0])
                elif node.level and not mod:             # from . import backtest
                    out |= {a.name for a in node.names}
                elif mod == "src":
                    out |= {a.name for a in node.names}
            elif isinstance(node, _ast.Import):
                for a in node.names:
                    if a.name.startswith("src."):
                        out.add(a.name.split(".")[1])
        return out & known

    seen: set = set()
    stack = list(imports_of(Path(__file__).resolve()))
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        stack.extend(imports_of(src / f"{name}.py") - seen)
    return [Path(__file__).resolve()] + [src / f"{n}.py" for n in sorted(seen)]


def _code_sha256(path: Path) -> str | None:
    """SHA-256 of the module's CODE: its AST with every docstring removed.

    A comment or a docstring cannot change a number, so it must not move a
    cell's identity; anything else in the file does. Hashing the parsed tree
    rather than the file bytes is what draws that line, and it draws it exactly
    -- two files with the same value are the same program.
    """
    import ast as _ast
    try:
        tree = _ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return None
    for node in _ast.walk(tree):
        if isinstance(node, (_ast.Module, _ast.ClassDef, _ast.FunctionDef,
                             _ast.AsyncFunctionDef)):
            body = node.body
            if (body and isinstance(body[0], _ast.Expr)
                    and isinstance(body[0].value, _ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [_ast.Pass()]
    dumped = _ast.dump(tree, annotate_fields=True).encode("utf-8")
    return hashlib.sha256(dumped).hexdigest()[:16]


def _code_hashes() -> dict:
    """Per-module code hash for everything a cell's output can depend on.

    Compared by `scripts/run_sweep.py` before a finished cell is reused. This is
    the digest that decides whether two cells were trained under the same
    program; `_source_hashes` below stays byte-exact and is kept for the
    provenance record.
    """
    root = Path(__file__).resolve().parent
    out = {}
    for path in _pipeline_modules():
        if path.exists() and path.is_file():
            try:
                key = str(path.resolve().relative_to(root))
            except ValueError:
                key = str(path.resolve())
            out[key] = _code_sha256(path)
    return out


def _source_hashes() -> dict:
    root = Path(__file__).resolve().parent
    config_path = CONFIG_FILE if CONFIG_FILE.is_absolute() else root / CONFIG_FILE
    files = [Path(__file__).resolve(), config_path.resolve()]
    files.extend(sorted((root / "src").glob("*.py")))
    files.extend(sorted((root / "configs").glob("**/*.yaml")))
    out = {}
    for path in files:
        if path.exists() and path.is_file():
            resolved = path.resolve()
            try:
                key = str(resolved.relative_to(root))
            except ValueError:
                key = str(resolved)
            out[key] = _file_sha256(resolved)
    return out


def _package_versions() -> dict:
    packages = ["numpy", "pandas", "pyarrow", "xgboost", "scipy", "pyyaml", "torch"]
    out: dict[str, str | None] = {}
    for pkg in packages:
        try:
            out[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _resolved_config() -> dict:
    return _to_jsonable({
        "paths": {
            "config_file": CONFIG_FILE,
            "data_file": DATA_FILE,
            "data_source": DATA_SOURCE,
            "aux_ratios_file": AUX_RATIOS_FILE,
            "aux_fundamentals_file": AUX_FUNDAMENTALS_FILE,
            "aux_recommendations_file": AUX_RECOMMENDATIONS_FILE,
            "aux_sue_file": AUX_SUE_FILE,
        },
        "universe": asdict(UNIVERSE),
        "features": asdict(FEATURES),
        "labels": asdict(LABELS),
        "splits": asdict(SPLITS),
        "backtest": asdict(BACKTEST),
        "gpu": asdict(GPU),
        "stats": asdict(STATS),
        "model": asdict(MODEL),
    })


def _environment_stamp() -> dict:
    """Resolved compute environment: which device each model family will use.

    metadata.json previously could not distinguish a CPU-torch run from a GPU
    one under the same config (audit item: environment capture).
    """
    out: dict = {}
    try:
        import torch
        cuda_ok = bool(torch.cuda.is_available())
        out["torch"] = str(torch.__version__)
        out["torch_cuda"] = None if torch.version.cuda is None else str(torch.version.cuda)
        out["cuda_available"] = cuda_ok
        out["torch_device"] = f"cuda:{GPU.device_id}" if (GPU.is_active() and cuda_ok) else "cpu"
        if cuda_ok:
            out["gpu_name"] = str(torch.cuda.get_device_name(0))
    except Exception as exc:  # pragma: no cover - torch import failure
        out["torch_error"] = str(exc)
    return out


def _run_metadata(args, cache_signature: dict) -> dict:
    resolved = _resolved_config()
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "environment": _environment_stamp(),
        "git_commit": _git_commit(),
        "source_hashes": _source_hashes(),
        "code_hashes": _code_hashes(),
        "package_versions": _package_versions(),
        "args": vars(args),
        "config_hash": _json_hash(resolved),
        "cache_signature_hash": _json_hash(cache_signature),
        "resolved_config": resolved,
    }


def _prepare_run_dir(args, metadata: dict) -> Path:
    if getattr(args, "resume", False) and not args.run_name:
        raise ValueError("--resume requires --run-name")

    stem = args.run_name
    if stem is None:
        mode = "frozen"
        fast = "fast" if args.fast else "ensemble"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        stem = f"{stamp}_{mode}_{fast}_{metadata['config_hash']}"
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in stem)
    run_dir = REPORTS_DIR / "runs" / safe
    if getattr(args, "resume", False):
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir
    if run_dir.exists():
        base = run_dir
        i = 2
        while run_dir.exists():
            run_dir = Path(f"{base}_{i}")
            i += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _checkpoint_root(run_dir: Path) -> Path:
    return run_dir / "_checkpoint"


def _checkpoint_fold_path(run_dir: Path, group: str, fold_k: int, suffix: str) -> Path:
    path = _checkpoint_root(run_dir) / group / f"fold_{int(fold_k):03d}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _checkpoint_state_path(run_dir: Path) -> Path:
    path = _checkpoint_root(run_dir) / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _write_checkpoint_state(
    run_dir: Path,
    *,
    completed_folds: set[int] | list[int],
    status: str,
    last_completed_fold: int | None = None,
) -> None:
    fold_list = sorted(int(k) for k in completed_folds)
    state = {
        "status": str(status),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed_folds": fold_list,
        "n_completed_folds": int(len(fold_list)),
        "last_completed_fold": None if last_completed_fold is None else int(last_completed_fold),
    }
    _checkpoint_state_path(run_dir).write_text(_json_dumps(state), encoding="utf-8")


def _write_fold_checkpoint(
    run_dir: Path,
    *,
    fold_k: int,
    scores_te: pd.DataFrame,
    per_seed_scores_te: pd.DataFrame | None,
    fold_metric: dict,
    completed_folds: set[int],
    xgb_importance: pd.DataFrame | None = None,
    xgb_importance_per_seed: pd.DataFrame | None = None,
) -> None:
    scores_te.sort_index().to_parquet(_checkpoint_fold_path(run_dir, "fold_scores", fold_k, ".parquet"))
    if per_seed_scores_te is not None and not per_seed_scores_te.empty:
        per_seed_scores_te.sort_index().to_parquet(
            _checkpoint_fold_path(run_dir, "fold_per_seed_scores", fold_k, ".parquet")
        )
    _checkpoint_fold_path(run_dir, "fold_metrics", fold_k, ".json").write_text(
        _json_dumps(fold_metric),
        encoding="utf-8",
    )
    if xgb_importance is not None and not xgb_importance.empty:
        xgb_importance.to_parquet(_checkpoint_fold_path(run_dir, "xgb_fold_importance", fold_k, ".parquet"), index=False)
    if xgb_importance_per_seed is not None and not xgb_importance_per_seed.empty:
        xgb_importance_per_seed.to_parquet(
            _checkpoint_fold_path(run_dir, "xgb_fold_importance_per_seed", fold_k, ".parquet"),
            index=False,
        )
    _write_checkpoint_state(
        run_dir,
        completed_folds=completed_folds,
        status="running",
        last_completed_fold=int(fold_k),
    )


def _checkpoint_fold_numbers(run_dir: Path) -> list[int]:
    completed: set[int] = set()
    state_path = _checkpoint_root(run_dir) / "state.json"
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            completed.update(int(k) for k in state.get("completed_folds", []))
        except Exception as exc:
            log.warning("failed to read checkpoint state %s: %s", state_path, exc)
    score_dir = _checkpoint_root(run_dir) / "fold_scores"
    if score_dir.exists():
        for path in score_dir.glob("fold_*.parquet"):
            try:
                completed.add(int(path.stem.split("_")[-1]))
            except Exception:
                continue
    return sorted(completed)


def _load_resume_checkpoint(run_dir: Path) -> dict[str, object]:
    restored_scores: list[pd.DataFrame] = []
    restored_per_seed: list[pd.DataFrame] = []
    restored_metrics: list[dict] = []
    restored_xgb_importance: list[pd.DataFrame] = []
    restored_xgb_importance_per_seed: list[pd.DataFrame] = []
    restored_completed: list[int] = []

    for fold_k in _checkpoint_fold_numbers(run_dir):
        score_path = _checkpoint_fold_path(run_dir, "fold_scores", fold_k, ".parquet")
        if not score_path.exists():
            continue
        try:
            restored_scores.append(pd.read_parquet(score_path).sort_index())
        except Exception as exc:
            log.warning("failed to restore checkpoint scores for fold %d: %s", fold_k, exc)
            continue

        per_seed_path = _checkpoint_fold_path(run_dir, "fold_per_seed_scores", fold_k, ".parquet")
        if per_seed_path.exists():
            try:
                restored_per_seed.append(pd.read_parquet(per_seed_path).sort_index())
            except Exception as exc:
                log.warning("failed to restore per-seed checkpoint for fold %d: %s", fold_k, exc)

        metric_path = _checkpoint_fold_path(run_dir, "fold_metrics", fold_k, ".json")
        if metric_path.exists():
            try:
                restored_metrics.append(json.loads(metric_path.read_text(encoding="utf-8")))
            except Exception as exc:
                log.warning("failed to restore fold metrics checkpoint for fold %d: %s", fold_k, exc)

        imp_path = _checkpoint_fold_path(run_dir, "xgb_fold_importance", fold_k, ".parquet")
        if imp_path.exists():
            try:
                restored_xgb_importance.append(pd.read_parquet(imp_path))
            except Exception as exc:
                log.warning("failed to restore XGBoost importance checkpoint for fold %d: %s", fold_k, exc)

        imp_seed_path = _checkpoint_fold_path(run_dir, "xgb_fold_importance_per_seed", fold_k, ".parquet")
        if imp_seed_path.exists():
            try:
                restored_xgb_importance_per_seed.append(pd.read_parquet(imp_seed_path))
            except Exception as exc:
                log.warning("failed to restore per-seed XGBoost importance checkpoint for fold %d: %s", fold_k, exc)

        restored_completed.append(int(fold_k))

    return {
        "completed_folds": restored_completed,
        "all_scores": restored_scores,
        "all_per_seed_scores": restored_per_seed,
        "per_fold_metrics": restored_metrics,
        "xgb_fold_importance": restored_xgb_importance,
        "xgb_fold_importance_per_seed": restored_xgb_importance_per_seed,
    }


def _load_or_build(refresh: bool):
    panel, rdates, sel = data_loader.load_all(use_cache=not refresh)
    log.info("panel: %d rows, %d permnos, %d rebalance dates",
             len(panel), panel["permno"].nunique(), len(rdates))

    feat_cache = CACHE_DIR / "features.parquet"
    fwd_cache = CACHE_DIR / "fwd.parquet"
    label_cache = CACHE_DIR / "labels.parquet"
    meta_cache = CACHE_DIR / "cache_meta.json"
    expected_meta = _cache_signature()
    cache_info = {"panel": "reused" if not refresh else "rebuilt", "features": None, "fwd": None, "labels": None}

    use_cached = False
    if not refresh and feat_cache.exists() and fwd_cache.exists() and label_cache.exists() and meta_cache.exists():
        try:
            cached_meta = json.loads(meta_cache.read_text(encoding="utf-8"))
            use_cached = cached_meta == expected_meta
        except Exception as e:
            log.warning("failed to read cache metadata; rebuilding feature caches: %s", e)
            use_cached = False
    elif not refresh and feat_cache.exists() and fwd_cache.exists() and label_cache.exists():
        log.info("cache metadata missing; rebuilding feature caches to match current config")

    if use_cached:
        feats = pd.read_parquet(feat_cache)
        feats.attrs = {}
        fwd = pd.read_parquet(fwd_cache)
        lbls = pd.read_parquet(label_cache)["label"]
        cache_info.update({"features": "reused", "fwd": "reused", "labels": "reused"})
    else:
        if not refresh:
            log.info("cache signature mismatch; rebuilding features/forward returns/labels")
        log.info("building features ...")
        feats = feats_mod.build_features(panel, rdates, sel)
        log.info("building forward returns + labels ...")
        fwd = labels_mod.forward_returns_for_backtest(panel, rdates, BACKTEST)
        lbls = labels_mod.decile_labels(fwd)
        feats_cache = feats.copy(deep=False)
        feats_cache.attrs = {}
        feats_cache.to_parquet(feat_cache)
        feats.attrs = {}
        fwd.to_parquet(fwd_cache)
        lbls.to_frame().to_parquet(label_cache)
        meta_cache.write_text(_json_dumps(expected_meta), encoding="utf-8")
        cache_info.update({"features": "rebuilt", "fwd": "rebuilt", "labels": "rebuilt"})

    log.info("features: %d rows  |  forward returns: %d rows", len(feats), len(fwd))
    return panel, rdates, sel, feats, fwd, lbls, cache_info


def _slice(df: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    mask = df.index.get_level_values("rebalance_date").isin(dates)
    return df[mask]


def _slice_series(s: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    mask = s.index.get_level_values("rebalance_date").isin(dates)
    return s[mask]


def _has_min_query_size(X: pd.DataFrame, min_size: int = 2, y: pd.Series | None = None) -> bool:
    if X.empty:
        return False
    if y is not None:
        target = pd.to_numeric(y.reindex(X.index), errors="coerce")
        valid = target.notna()
        if not bool(valid.any()):
            return False
        sizes = X.loc[valid].groupby(level="rebalance_date").size()
    else:
        sizes = X.groupby(level="rebalance_date").size()
    return bool((sizes >= int(min_size)).any())


def _base_feature_name(col: str) -> str:
    parts = str(col).split("_", 1)
    if len(parts) == 2 and parts[0] in {"g", "u", "c"}:
        return parts[1]
    return str(col)


def _score_frame_from_per_seed(per_seed: np.ndarray, index: pd.MultiIndex) -> pd.DataFrame:
    score = aggregate_seed_predictions(per_seed, index, MODEL.ensemble_method).astype(np.float32, copy=False)
    dispersion = percentile_rank_dispersion(per_seed, index)
    out = pd.DataFrame(
        {
            "score": score,
            "rank_pct_std": dispersion.astype(np.float32, copy=False),
        },
        index=index,
    )
    out.index.names = ["rebalance_date", "permno"]
    return out


def _seed_suffix(seed) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in str(seed))


def _per_seed_score_frame(per_seed: np.ndarray, index: pd.MultiIndex, seeds: tuple) -> pd.DataFrame:
    if per_seed.ndim != 2:
        raise ValueError("per_seed predictions must have shape (n_seeds, n_rows)")
    if per_seed.shape[1] != len(index):
        raise ValueError("per_seed prediction width must match the prediction index length")
    seed_labels = tuple(seeds)
    if len(seed_labels) != per_seed.shape[0]:
        seed_labels = tuple(range(per_seed.shape[0]))

    rank_pct = rank_percentiles(per_seed, index)
    data = {}
    for row, seed in enumerate(seed_labels):
        suffix = _seed_suffix(seed)
        data[f"score_seed_{suffix}"] = per_seed[row].astype(np.float32, copy=False)
        data[f"rank_pct_seed_{suffix}"] = rank_pct[row].astype(np.float32, copy=False)
    out = pd.DataFrame(data, index=index)
    out.index.names = ["rebalance_date", "permno"]
    return out


def _score_dispersion_by_date(scores: pd.DataFrame) -> pd.DataFrame:
    grp = scores.groupby(level="rebalance_date")["rank_pct_std"]
    out = pd.DataFrame(
        {
            "rank_pct_std_mean": grp.mean().astype(np.float32),
            "rank_pct_std_median": grp.median().astype(np.float32),
            "rank_pct_std_p90": grp.quantile(0.9).astype(np.float32),
            "n_names": grp.size().astype(np.int32),
        }
    )
    out.index.name = "rebalance_date"
    return out


def _verify_resume_compatibility(run_dir: Path, metadata: dict, args) -> None:
    """Refuse to resume into a run produced by a different specification.

    Restored folds carry no configuration of their own: mixing them with folds
    trained under an edited config would produce a scores.parquet stamped with
    a single provenance it does not have. The check runs BEFORE metadata.json
    is overwritten, so a refused resume leaves the original record intact.
    """
    meta_path = run_dir / "metadata.json"
    if not meta_path.exists():
        return
    try:
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(
            f"--resume: cannot read existing metadata at {meta_path} ({exc}); "
            "delete the run directory to start over"
        ) from exc
    mismatches = []
    for key in ("config_hash", "cache_signature_hash"):
        old, new = existing.get(key), metadata.get(key)
        if old is not None and old != new:
            mismatches.append(f"{key}: checkpointed {old} vs current {new}")
    old_fast = (existing.get("args") or {}).get("fast")
    if old_fast is not None and bool(old_fast) != bool(args.fast):
        mismatches.append(f"--fast: checkpointed {old_fast} vs current {bool(args.fast)}")
    if mismatches:
        raise ValueError(
            "--resume refused: the run directory was produced under a different "
            "specification and restored folds would be silently mixed with the "
            "current one.\n- " + "\n- ".join(mismatches) +
            "\nStart a fresh --run-name (or delete the directory) instead."
        )


def main(args):
    cache_signature = _cache_signature()
    metadata = _run_metadata(args, cache_signature)
    run_dir = _prepare_run_dir(args, metadata)
    if args.resume:
        _verify_resume_compatibility(run_dir, metadata, args)
    run_meta = metadata | {"run_dir": str(run_dir)}
    (run_dir / "metadata.json").write_text(_json_dumps(run_meta), encoding="utf-8")
    file_handlers = _attach_run_loggers(run_dir, append_run_log=bool(args.resume and (run_dir / "run.log").exists()))
    completed_folds: set[int] = set()

    try:
        log.info("run_dir: %s", run_dir)
        if args.resume and (run_dir / "summary.json").exists():
            log.info("run already has summary.json; nothing to resume")
            return

        panel, rdates, sel, feats, fwd, lbls, cache_info = _load_or_build(args.refresh_cache)
        run_meta["cache_events"] = cache_info

        if getattr(SPLITS, "history_start", None):
            _hist_start = pd.Timestamp(SPLITS.history_start)
            n_before = len(rdates)
            rdates = rdates[rdates >= _hist_start]
            log.info("history_start=%s: using %d of %d rebalance dates (from %s)",
                     _hist_start.date(), len(rdates), n_before,
                     rdates.min().date() if len(rdates) else "n/a")

        common = feats.index.intersection(lbls.dropna().index).intersection(fwd.index)
        feats = feats.loc[common].sort_index()
        fwd = fwd.loc[common].sort_index()
        lbls = lbls.loc[common].sort_index().astype(int)

        feature_mode = getattr(FEATURES, "model_feature_mode", "gaussian")
        feature_cols = feats_mod.feature_columns(feats, gaussian=(feature_mode == "gaussian"), mode=feature_mode)
        include_feature_cols = tuple(getattr(FEATURES, "model_feature_include", ()) or ())
        if include_feature_cols:
            include_set = set(str(col) for col in include_feature_cols)
            missing = [col for col in include_feature_cols if col not in feats.columns]
            if missing:
                raise ValueError("configured features.model_feature_include columns are missing from feats: " + ", ".join(map(str, missing)))
            feature_cols = [col for col in feature_cols if col in include_set]
        log.info("using %d features", len(feature_cols))
        X_all = feats[feature_cols]
        train_target = lbls if model_factory.training_target_kind() == "labels" else fwd["fwd_ret"]

        run_meta["feature_columns"] = feature_cols
        (run_dir / "metadata.json").write_text(_json_dumps(run_meta), encoding="utf-8")

        folds = list(splits_mod.walk_forward_purged(rdates))
        log.info("walk-forward folds: %d", len(folds))

        restored = _load_resume_checkpoint(run_dir) if args.resume else {
            "completed_folds": [],
            "all_scores": [],
            "all_per_seed_scores": [],
            "per_fold_metrics": [],
            "xgb_fold_importance": [],
            "xgb_fold_importance_per_seed": [],
        }
        completed_folds = set(int(k) for k in restored["completed_folds"])
        all_scores = list(restored["all_scores"])
        all_per_seed_scores = list(restored["all_per_seed_scores"])
        per_fold_metrics = list(restored["per_fold_metrics"])
        xgb_fold_importance = list(restored["xgb_fold_importance"])
        xgb_fold_importance_per_seed = list(restored["xgb_fold_importance_per_seed"])
        _write_checkpoint_state(
            run_dir,
            completed_folds=completed_folds,
            status="running",
            last_completed_fold=max(completed_folds) if completed_folds else None,
        )
        if args.resume:
            if completed_folds:
                log.info(
                    "resuming from checkpoint: restored %d completed folds (%s)",
                    len(completed_folds),
                    ", ".join(str(k) for k in sorted(completed_folds)),
                )
            else:
                log.info("resume requested but no fold checkpoint was found; restarting from fold 1")

        params = model_factory.default_params()
        fit_rounds = model_factory.default_training_rounds()
        early_stopping_rounds = model_factory.default_early_stopping_rounds()

        eval_start = pd.Timestamp(SPLITS.evaluation_start) if getattr(SPLITS, "evaluation_start", None) else None
        ranker = None

        for fold in folds:
            if int(fold.k) in completed_folds:
                log.info("fold %d: restored from checkpoint, skipping", fold.k)
                continue

            log.info("fold %d  train=%s..%s  val=%s..%s  test=%s..%s",
                     fold.k,
                     fold.train_idx.min().date(), fold.train_idx.max().date(),
                     fold.val_idx.min().date(), fold.val_idx.max().date(),
                     fold.test_idx.min().date(), fold.test_idx.max().date())

            X_tr, y_tr = _slice(X_all, fold.train_idx), _slice_series(train_target, fold.train_idx)
            X_va, y_va = _slice(X_all, fold.val_idx), _slice_series(train_target, fold.val_idx)
            X_te = _slice(X_all, fold.test_idx)
            fwd_va = _slice(fwd, fold.val_idx)
            lbls_va = _slice_series(lbls, fold.val_idx)

            if X_tr.empty or X_va.empty or X_te.empty:
                log.warning("fold %d: empty slice, skipping", fold.k)
                continue

            if (
                not _has_min_query_size(X_tr, min_size=2, y=y_tr)
            ):
                log.warning(
                    "fold %d: no train queries with at least 2 names after feature/label availability, skipping",
                    fold.k,
                )
                continue

            if eval_start is not None and fold.test_idx.min() < eval_start:
                log.info("fold %d: test starts %s before evaluation_start %s, not reported",
                         fold.k, fold.test_idx.min().date(), eval_start.date())
                continue

            seeds = (0,) if args.fast else MODEL.seeds
            xgb_importance_checkpoint = None
            xgb_importance_per_seed_checkpoint = None

            schedule = model_factory.training_schedule()
            probe = None
            probe_selected_round = None
            if schedule == "fixed":
                # The budget IS the rule: every cell trains the same fixed
                # number of epochs, so no probe is fitted and nothing is
                # selected. (The old probe/floor apparatus selected an epoch
                # on validation and then overrode it with the floor in ~80%
                # of fits -- this states the operative protocol directly.)
                refit_rounds = model_factory.fixed_training_rounds()
            else:
                probe = model_factory.build_ranker(
                    params=params,
                    num_rounds=fit_rounds,
                    early_stopping_rounds=early_stopping_rounds,
                    seeds=(0,),
                    ensemble_method=MODEL.ensemble_method,
                )
                probe.fit(X_tr, y_tr, X_va, y_va)
                scale = (len(X_tr) + len(X_va)) / max(len(X_tr), 1)
                if schedule == "convergence_matched":
                    # Robustness protocol: each cell at its own operating
                    # point. The one-SE rule guards the selection against
                    # validation noise (a raw argmin picks epoch 1-2 in a
                    # third of fits); no floor, so the selection binds.
                    selected = int(getattr(probe, "best_iteration_one_se",
                                           probe.best_iteration)) + 1
                    refit_rounds = max(1, int(round(selected * scale)))
                else:
                    # Legacy probe/floor mechanics (XGBoost, linear).
                    selected = int(probe.best_iteration) + 1
                    refit_rounds = max(model_factory.refit_floor(),
                                       int(round(selected * scale)))
                probe_selected_round = selected

            X_fit = pd.concat([X_tr, X_va]).sort_index()
            y_fit = pd.concat([y_tr, y_va]).sort_index()
            ranker = model_factory.build_ranker(
                params=params,
                num_rounds=refit_rounds,
                early_stopping_rounds=0,
                seeds=seeds,
                ensemble_method=MODEL.ensemble_method,
            )
            ranker.fit(X_fit, y_fit)
            per_seed_te = ranker.predict_per_seed(X_te) if hasattr(ranker, "predict_per_seed") else np.asarray([ranker.predict(X_te)])
            scores_te = _score_frame_from_per_seed(per_seed_te, X_te.index)
            if model_factory.model_kind() == "xgboost":
                imp_frames = _xgboost_importance_frames(ranker, list(X_fit.columns))
                if imp_frames is not None:
                    agg_imp, per_seed_imp = imp_frames
                    agg_imp = agg_imp.reset_index().rename(columns={"index": "feature"})
                    agg_imp["fold"] = int(fold.k)
                    agg_imp["train_start"] = str(fold.train_idx.min().date())
                    agg_imp["train_end"] = str(fold.train_idx.max().date())
                    agg_imp["val_start"] = str(fold.val_idx.min().date())
                    agg_imp["val_end"] = str(fold.val_idx.max().date())
                    agg_imp["test_start"] = str(fold.test_idx.min().date())
                    agg_imp["test_end"] = str(fold.test_idx.max().date())
                    xgb_importance_checkpoint = agg_imp
                    xgb_fold_importance.append(agg_imp)

                    if not per_seed_imp.empty:
                        per_seed_imp = per_seed_imp.copy()
                        per_seed_imp["fold"] = int(fold.k)
                        per_seed_imp["train_start"] = str(fold.train_idx.min().date())
                        per_seed_imp["train_end"] = str(fold.train_idx.max().date())
                        per_seed_imp["val_start"] = str(fold.val_idx.min().date())
                        per_seed_imp["val_end"] = str(fold.val_idx.max().date())
                        per_seed_imp["test_start"] = str(fold.test_idx.min().date())
                        per_seed_imp["test_end"] = str(fold.test_idx.max().date())
                        xgb_importance_per_seed_checkpoint = per_seed_imp
                        xgb_fold_importance_per_seed.append(per_seed_imp)
            all_scores.append(scores_te)
            per_seed_scores_te = _per_seed_score_frame(per_seed_te, scores_te.index, tuple(seeds))
            all_per_seed_scores.append(per_seed_scores_te)

            fwd_te = _slice(fwd, fold.test_idx)
            lbls_te = _slice_series(lbls, fold.test_idx)
            per_fold_metrics.append({
                "fold": fold.k,
                "test_start": str(fold.test_idx.min().date()),
                "test_end": str(fold.test_idx.max().date()),
                "training_schedule": schedule,
                "probe_selected_round": probe_selected_round,
                "refit_nbr": refit_rounds,
                "refit_rounds": refit_rounds,
                **metrics_mod.ranking_summary(scores_te["score"], fwd_te, k=100, labels=lbls_te),
            })
            if probe is not None and getattr(probe, "selection_diagnostics_", None):
                per_fold_metrics[-1].update({
                    f"probe_{k}": v
                    for k, v in probe.selection_diagnostics_[0].items()
                    if k != "seed"
                })
            completed_folds.add(int(fold.k))
            _write_fold_checkpoint(
                run_dir,
                fold_k=int(fold.k),
                scores_te=scores_te,
                per_seed_scores_te=per_seed_scores_te,
                fold_metric=per_fold_metrics[-1],
                completed_folds=completed_folds,
                xgb_importance=xgb_importance_checkpoint,
                xgb_importance_per_seed=xgb_importance_per_seed_checkpoint,
            )
            log.info(
                "checkpoint saved after fold %d (%d/%d folds completed)",
                fold.k,
                len(completed_folds),
                len(folds),
            )

        if not all_scores:
            log.error("no folds produced predictions; aborting")
            return

        scores = pd.concat(all_scores).sort_index()
        scores.to_parquet(run_dir / "scores.parquet")

        # A non-finite score is never benign. It means a model diverged, a seed
        # produced NaN that the rank-sum ensemble propagated across the row, or
        # a feature row arrived all-NaN -- and the portfolio cannot rank it, so
        # the name is dropped from selection (src/backtest._select_long_short)
        # and the cross-section silently shrinks. Counted here, at the point of
        # production, and recorded in summary.json so a sweep can surface it
        # afterwards rather than leaving it buried in a six-million-line log.
        score_col = scores.iloc[:, 0]
        bad = ~np.isfinite(score_col.to_numpy(dtype=np.float64, copy=False))
        n_bad = int(bad.sum())
        nan_report = {"n_scores": int(len(score_col)), "n_non_finite": n_bad}
        if n_bad:
            by_date = score_col[bad].groupby(level="rebalance_date").size()
            nan_report["n_dates_affected"] = int(len(by_date))
            nan_report["worst_date"] = str(by_date.idxmax().date())
            nan_report["worst_date_count"] = int(by_date.max())
            log.warning(
                "NON-FINITE SCORES: %d of %d name-dates (%.4f%%) across %d rebalance "
                "date(s); worst %s with %d. These names cannot be ranked and are "
                "excluded from selection -- inspect before using this run.",
                n_bad, len(score_col), 100.0 * n_bad / max(len(score_col), 1),
                len(by_date), nan_report["worst_date"], nan_report["worst_date_count"],
            )
        else:
            log.info("score finiteness: all %d name-dates finite", len(score_col))

        if all_per_seed_scores:
            per_seed_scores = pd.concat(all_per_seed_scores).sort_index()
            per_seed_scores.to_parquet(run_dir / "per_seed_scores.parquet")

        if model_factory.model_kind() == "xgboost" and all_scores and ranker is not None:
            xgb_diag = _save_xgboost_diagnostics(
                run_dir,
                ranker,
                list(X_all.columns),
                model_stem=str(model_factory.model_kind()),
            )
            if xgb_diag is not None:
                run_meta["xgboost_diagnostics"] = {k: str(v) for k, v in xgb_diag.items()}
                (run_dir / "metadata.json").write_text(_json_dumps(run_meta), encoding="utf-8")
            if xgb_fold_importance:
                pd.concat(xgb_fold_importance, ignore_index=True).to_parquet(
                    run_dir / "xgboost_diagnostics" / "xgboost_feature_importance_by_fold.parquet",
                    index=False,
                )
            if xgb_fold_importance_per_seed:
                pd.concat(xgb_fold_importance_per_seed, ignore_index=True).to_parquet(
                    run_dir / "xgboost_diagnostics" / "xgboost_feature_importance_by_fold_per_seed.parquet",
                    index=False,
                )

        score_dispersion = _score_dispersion_by_date(scores)
        score_dispersion.to_parquet(run_dir / "score_dispersion_by_date.parquet")

        risk_cache = bt_mod.build_backtest_cache(
            panel,
            scores.index.get_level_values("rebalance_date"),
            permnos=scores.index.get_level_values("permno"),
        )

        log.info("running portfolio backtest ...")
        res = bt_mod.run_portfolio(panel, scores["score"], fwd, risk_cache=risk_cache)
        pnl_long = bt_mod.run_leg(panel, scores["score"], fwd, side="long", risk_cache=risk_cache)
        pnl_short = bt_mod.run_leg(panel, scores["score"], fwd, side="short", risk_cache=risk_cache)

        res_rescaled = copy.deepcopy(res)
        res_rescaled.rescale(BACKTEST.vol_target)

        pnl = res_rescaled.pnl
        pnl.to_frame("pnl").to_parquet(run_dir / "pnl.parquet")

        summary = {
            "metadata": run_meta,
            "score_finiteness": nan_report,
            "n_rebalances": int(len(pnl)),
            "raw": metrics_mod.perf_summary(res.pnl),
            "rescaled_15pct": metrics_mod.perf_summary(pnl),
            "long_only_raw": metrics_mod.perf_summary(pnl_long),
            "short_only_raw": metrics_mod.perf_summary(pnl_short),
            "ranking": metrics_mod.ranking_summary(scores["score"], fwd, k=100, labels=lbls),
            "turnover_avg_one_side_net": float(res.turnover.mean()),
            "n_long_avg": float(res.n_long.mean()),
            "n_short_avg": float(res.n_short.mean()),
            "avg_cost_per_rebalance": float(res.costs.mean()) if len(res.costs) else 0.0,
            "rank_pct_std_mean": float(score_dispersion["rank_pct_std_mean"].mean()) if len(score_dispersion) else 0.0,
            "rank_pct_std_median": float(score_dispersion["rank_pct_std_median"].median()) if len(score_dispersion) else 0.0,
            "pnl_rescale_factor": float(res_rescaled.pnl_scale),
            "tx_cost_bps": float(BACKTEST.tx_cost_bps),
            "borrow_cost_bps_yr": float(BACKTEST.borrow_cost_bps_yr),
            "apply_tx_costs": bool(BACKTEST.apply_tx_costs),
            "pnl_aggregation": BACKTEST.pnl_aggregation,
            "ensemble_method": MODEL.ensemble_method,
            "model_kind": model_factory.model_kind(),
            "per_fold": per_fold_metrics,
        }
        # Bucket on the month the return was EARNED, not the rebalance that
        # formed the book: a return stamped 2009-12-31 is a January 2010 return
        # and belongs to the 2010s, not to `pre_2010`.
        yrs = metrics_mod.earned_month(pnl.index).year
        summary["subperiods"] = {
            "pre_2010": metrics_mod.perf_summary(pnl[yrs < 2010]),
            "2010s": metrics_mod.perf_summary(pnl[(yrs >= 2010) & (yrs < 2020)]),
            "2020s": metrics_mod.perf_summary(pnl[yrs >= 2020]),
        }

        try:
            fac = fac_mod.factor_regression(pnl, grid=rdates)
            if fac is not None:
                summary["factor_attribution"] = fac
                log.info("FF regression alpha_ann=%.4f (t=%.2f), R2=%.3f",
                         fac["alpha_ann"], fac["alpha_t"], fac["r_squared"])
        except Exception as e:
            log.warning("factor regression failed: %s", e)

        # ---- one-pass evaluation surface -----------------------------------
        # Every quantity the thesis reports about this specification (width x
        # scheme x regime grid, cost decomposition, leg attribution, ranking
        # diagnostics, factor spanning) is computed here from the frozen scores,
        # so a reviewer who runs the sweep needs no follow-up scripts. The
        # per-date series for paired inference across specifications go to
        # evaluation_series.parquet; scripts/aggregate_sweep.py consumes them.
        try:
            log.info("computing one-pass evaluation surface ...")
            eval_dates = pd.DatetimeIndex(
                sorted(scores.index.get_level_values("rebalance_date").unique())
            )
            # The cached fwd frame follows the run's own (gross) convention; it
            # is only rebuilt if this run was configured to train net.
            # The label window is defined by the FULL rebalance grid, so `rdates`
            # is passed as the grid and the evaluation dates only restrict the
            # output. Passing `eval_dates` as the grid would exit each label at
            # the next EVALUATED date and strip the last one of its label.
            fwd_gross = fwd if not BACKTEST.apply_tx_costs else (
                labels_mod.forward_returns_for_backtest(
                    panel, rdates, replace(BACKTEST, apply_tx_costs=False),
                    emit_dates=eval_dates)
            )
            net_eval_cfg = replace(BACKTEST, **eval_mod.REALISTIC)
            fwd_net = labels_mod.forward_returns_for_backtest(
                panel, rdates, net_eval_cfg, emit_dates=eval_dates)
            # The cache must be built under the net config: ADV and quoted
            # half-spread snapshots are only assembled when costs are on, and
            # the gross runs simply never read them.
            eval_cache = bt_mod.build_backtest_cache(
                panel,
                eval_dates,
                cfg=net_eval_cfg,
                permnos=scores.index.get_level_values("permno"),
            )
            evaluation = eval_mod.evaluate_specification(
                panel, scores["score"], fwd_gross, fwd_net, eval_cache, labels=lbls,
                grid=rdates,
            )
            series = evaluation.pop("series")
            # Every cell's per-date series, not only the headline: a paired test
            # of a width or weighting contrast needs both return series, and
            # storing point estimates alone leaves those contrasts untestable.
            # `pnl_gross`/`pnl_net`/`rank_ic` are retained under their original
            # names so existing readers keep working.
            series_df = pd.DataFrame(
                {
                    "pnl_gross": series.get("gross"),
                    "pnl_net": series.get("net"),
                    "rank_ic": series.get("rank_ic"),
                    **{k: v for k, v in series.items()
                       if k not in ("gross", "net", "rank_ic")},
                }
            )
            series_df.index.name = "rebalance_date"
            series_df.to_parquet(run_dir / "evaluation_series.parquet")
            summary["evaluation"] = evaluation
            log.info(
                "evaluation surface: %d grid cells, headline gross Sharpe %.3f, net Sharpe %.3f",
                len(evaluation["grid"]),
                evaluation["grid"].get("inverse_vol|0.1000", {}).get("gross", {}).get("raw_Sharpe", float("nan")),
                evaluation["grid"].get("inverse_vol|0.1000", {}).get("net", {}).get("raw_Sharpe", float("nan")),
            )
        except Exception:
            # Recorded, not swallowed: a missing surface must be visible in the
            # summary, but it must not destroy hours of completed training.
            log.exception("one-pass evaluation surface failed")
            summary["evaluation_error"] = traceback.format_exc()

        # Every artifact of the run lives in its own directory; the shared
        # reports directory carries only a pointer so an auditor (or the next
        # tool) can find the most recent run without risking a stale copy of
        # another cell's numbers under a generic filename (audit M15).
        summary_text = _json_dumps(summary)
        (run_dir / "summary.json").write_text(summary_text, encoding="utf-8")
        (REPORTS_DIR / "latest_run.json").write_text(_json_dumps({
            "run_dir": str(run_dir),
            "run_name": run_dir.name,
            "config_hash": run_meta.get("config_hash"),
            "created_at_utc": run_meta.get("created_at_utc"),
            "summary": str(run_dir / "summary.json"),
        }), encoding="utf-8")
        _write_checkpoint_state(
            run_dir,
            completed_folds=completed_folds,
            status="completed",
            last_completed_fold=max(completed_folds) if completed_folds else None,
        )
        log.info("wrote %s (latest_run.json pointer updated)", run_dir / "summary.json")
        log.info("rescaled full-sample summary: %s", summary["rescaled_15pct"])
    except Exception:
        _write_checkpoint_state(
            run_dir,
            completed_folds=completed_folds,
            status="failed",
            last_completed_fold=max(completed_folds) if completed_folds else None,
        )
        (run_dir / "error.json").write_text(
            _json_dumps({"metadata": run_meta, "traceback": traceback.format_exc()}),
            encoding="utf-8",
        )
        log.exception("fatal run failure")
        raise
    finally:
        _detach_run_loggers(file_handlers)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--refresh-cache", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="reuse the existing --run-name directory and resume from per-fold checkpoints if present")
    p.add_argument("--fast", action="store_true",
                   help="single-seed (no ensemble) for a quick run")
    p.add_argument("--run-name", default=None,
                   help="optional unique name under outputs/reports/runs/")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())


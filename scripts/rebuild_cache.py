"""Rebuild the data caches without training, so the panel can be audited first.

Mirrors the cache-building half of ``run_backtest._load_or_build``. Run this with
the LMOM_CONFIG of the arm whose feature surface should be materialised.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data_loader, features as feats_mod, labels as labels_mod  # noqa: E402
from src.config import BACKTEST, CACHE_DIR, CONFIG_FILE  # noqa: E402
from run_backtest import _cache_signature, _json_dumps  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("rebuild_cache")


def main() -> None:
    log.info("config: %s", CONFIG_FILE)

    # Invalidate first: if a stale cache_meta.json from a different config were
    # left beside freshly written parquets, the runner would match the old meta
    # and silently train that other configuration on these features. Deleting
    # the meta up front makes any interruption fail safe (missing meta forces a
    # rebuild), and the correct meta is written only after every parquet is
    # complete.
    meta_path = CACHE_DIR / "cache_meta.json"
    if meta_path.exists():
        meta_path.unlink()

    panel, rdates, sel = data_loader.load_all(use_cache=False)
    log.info("panel: %d rows, %d permnos, %d rebalance dates",
             len(panel), panel["permno"].nunique(), len(rdates))

    log.info("building features ...")
    feats = feats_mod.build_features(panel, rdates, sel)
    log.info("building forward returns + labels ...")
    fwd = labels_mod.forward_returns_for_backtest(panel, rdates, BACKTEST)
    lbls = labels_mod.decile_labels(fwd)

    feats_cache = feats.copy(deep=False)
    feats_cache.attrs = {}
    feats_cache.to_parquet(CACHE_DIR / "features.parquet")
    fwd.to_parquet(CACHE_DIR / "fwd.parquet")
    lbls.to_frame().to_parquet(CACHE_DIR / "labels.parquet")
    meta_path.write_text(_json_dumps(_cache_signature()), encoding="utf-8")

    log.info("features: %d rows, %d columns", len(feats), feats.shape[1])
    log.info("forward returns: %d rows", len(fwd))
    log.info("cache rebuild complete (cache_meta.json stamped for this config)")


if __name__ == "__main__":
    main()

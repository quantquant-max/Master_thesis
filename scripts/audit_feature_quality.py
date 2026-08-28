"""Pre-imputation feature quality audit: NaN%% and exact-zero%% per feature.

Builds the full feature surface (panel -> rebalance calendar -> selectable
universe -> build_features) and dumps, for every raw/derived feature BEFORE
the cross-sectional median fill:

  * nan_frac   share of missing values over the selectable rows
  * zero_frac  share of EXACT zeros among the finite values

A feature can fail either way: high NaN means the median fill parks a large
slice of the cross-section at one value; high zero means a mass point the
rank transform turns into one big tie. Both are reported separately, plus the
per-year NaN profile so early-sample coverage cliffs are visible.

Outputs (under outputs/reports/):
    feature_quality_prefill.csv          per-feature nan_frac / zero_frac
    feature_quality_prefill_by_year.csv  per-feature, per-year NaN fraction

Usage (from project root; rebuilds stale caches, so the first run is long):
    python scripts/audit_feature_quality.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data_loader, features as feats_mod
from src.config import REPORTS_DIR


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    panel, rdates, selectable = data_loader.load_all()
    feats = feats_mod.build_features(panel, rdates, selectable)

    nan_frac = feats.attrs["nan_fraction_prefill"]
    zero_frac = feats.attrs["zero_fraction_prefill"]
    by_year = feats.attrs["nan_fraction_prefill_by_year"]

    report = pd.DataFrame({
        "nan_frac": pd.Series(nan_frac, dtype=float),
        "zero_frac": pd.Series(zero_frac, dtype=float),
    }).sort_index()
    report.index.name = "feature"

    out_csv = REPORTS_DIR / "feature_quality_prefill.csv"
    report.to_csv(out_csv, float_format="%.6f")
    by_year_csv = REPORTS_DIR / "feature_quality_prefill_by_year.csv"
    by_year.to_csv(by_year_csv, float_format="%.4f")

    n_rows = len(feats)
    print(f"\nselectable rows: {n_rows:,}; features audited: {len(report)}")
    print(f"wrote {out_csv}")
    print(f"wrote {by_year_csv}")

    print("\n=== Top 30 by NaN fraction (pre-fill) ===")
    print(report.sort_values("nan_frac", ascending=False).head(30).to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n=== Top 30 by exact-zero fraction (among finite) ===")
    print(report.sort_values("zero_frac", ascending=False).head(30).to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()

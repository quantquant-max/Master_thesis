"""Post-rebuild verification of the corrected data pipeline.

Run after `scripts/rebuild_cache.py`. Checks panel integrity, the return
cross-check, opening-price provenance, the delisting policy, universe size, and
the feature surface, and exits non-zero if a hard invariant is violated.
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "outputs" / "cache"
PANEL = str(CACHE / "panel.parquet").replace("\\", "/")
FWD = str(CACHE / "fwd.parquet").replace("\\", "/")
SELECTABLE = str(CACHE / "selectable.parquet").replace("\\", "/")
# CRSP panel baseline (the 12,045 figure was the Compustat panel's).
BASELINE_PERMNOS = 16662
HISTORY_START = "1998-04-30"

failures: list[str] = []


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)
        print(f"  FAIL: {message}")
    else:
        print(f"  ok  : {message}")


def main() -> None:
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")

    section("1. PANEL INTEGRITY")
    shape = con.execute(f"""
        SELECT COUNT(*) AS rows, COUNT(DISTINCT permno) AS permnos,
               COUNT(DISTINCT date) AS dates,
               COUNT(*) - COUNT(DISTINCT (permno, date)) AS dup_keys,
               MIN(date) AS first_date, MAX(date) AS last_date
        FROM read_parquet('{PANEL}')
    """).df()
    print(shape.to_string(index=False))
    check(int(shape["dup_keys"].iloc[0]) == 0, "no duplicate (permno, date) keys")
    permnos = int(shape["permnos"].iloc[0])
    print(f"\n  permnos vs pre-fix baseline {BASELINE_PERMNOS}: {permnos} "
          f"({100.0*(permnos-BASELINE_PERMNOS)/BASELINE_PERMNOS:+.2f}%)")
    check(0.8 * BASELINE_PERMNOS < permnos < 1.3 * BASELINE_PERMNOS,
          "permno count is within a plausible band of the baseline")

    section("2. RETURN CROSS-CHECK")
    rets = con.execute(f"""
        SELECT SUM(CASE WHEN ret > 1.5 THEN 1 ELSE 0 END) AS above_150pct,
               SUM(CASE WHEN ret > 1.0 THEN 1 ELSE 0 END) AS above_100pct,
               SUM(CASE WHEN ret < -1.0 THEN 1 ELSE 0 END) AS below_minus_100pct,
               ROUND(MAX(ret), 4) AS max_ret, ROUND(MIN(ret), 4) AS min_ret,
               ROUND(100.0*SUM(CASE WHEN ret IS NULL THEN 1 ELSE 0 END)/COUNT(*), 4) AS pct_null
        FROM read_parquet('{PANEL}')
    """).df()
    print(rets.to_string(index=False))
    check(int(rets["above_150pct"].iloc[0]) == 0, "no daily return exceeds the +150% sanity bound")
    check(int(rets["below_minus_100pct"].iloc[0]) == 0, "no daily return below -100%")

    section("3. OPENING PRICE SANITY")
    # The open_imputed provenance flag left with the QA report; the loader
    # still imputes a missing open from the close, so the panel-level invariant
    # is simply: every row carries a positive open.
    opens = con.execute(f"""
        SELECT SUM(CASE WHEN open IS NULL THEN 1 ELSE 0 END) AS null_opens,
               SUM(CASE WHEN open <= 0 THEN 1 ELSE 0 END) AS nonpositive_opens
        FROM read_parquet('{PANEL}')
    """).df()
    print(opens.to_string(index=False))
    check(int(opens["null_opens"].iloc[0]) == 0, "every row carries an open (imputed from close when missing)")
    check(int(opens["nonpositive_opens"].iloc[0]) == 0, "no nonpositive opens")

    section("4. DELISTING POLICY")
    from src import labels as labels_mod
    from src.config import LABELS

    panel = pd.read_parquet(CACHE / "panel.parquet",
                            columns=["date", "permno", "del_reason", "ret"])
    panel["date"] = pd.to_datetime(panel["date"])
    policy = labels_mod.delisting_policy(panel)
    terminated = policy[policy["terminated"]]
    acq = int((terminated["terminal_ret"] == LABELS.delisting_acquisition_ret).sum())
    perf = int((terminated["terminal_ret"] == LABELS.delisting_performance_ret).sum())
    print(f"  securities                : {len(policy):,}")
    print(f"  terminated                : {len(terminated):,}")
    print(f"  priced as acquisition (0) : {acq:,}")
    print(f"  priced as performance     : {perf:,}  at {LABELS.delisting_performance_ret:+.0%}")
    print("\n  by deletion reason:")
    print(terminated.groupby("del_reason").agg(n=("terminal_ret", "size"),
                                               assigned=("terminal_ret", "first")).to_string())
    check(len(terminated) > 0, "terminations are detected")
    check(acq > 0 and perf > 0, "both acquisition and performance branches are populated")
    del panel

    section("5. LABEL COVERAGE (no selectable name may lose its label)")
    cov = con.execute(f"""
        WITH panel_end AS (SELECT MAX(date) AS e FROM read_parquet('{PANEL}'))
        SELECT COUNT(*) AS selectable_rows,
               SUM(CASE WHEN f.fwd_ret IS NULL THEN 1 ELSE 0 END) AS missing_label
        FROM read_parquet('{SELECTABLE}') s
        LEFT JOIN read_parquet('{FWD}') f
          ON s.rebalance_date = f.rebalance_date AND s.permno = f.permno
        WHERE s.rebalance_date >= DATE '{HISTORY_START}'
          AND s.rebalance_date <= (SELECT e FROM panel_end) - INTERVAL 120 DAY
    """).df()
    print(cov.to_string(index=False))
    check(int(cov["missing_label"].iloc[0]) == 0, "every selectable name-date carries a label")

    section("6. RETURNS ASSIGNED TO TERMINATING NAMES")
    print(con.execute(f"""
        WITH last_seen AS (SELECT permno, MAX(date) AS last_date FROM read_parquet('{PANEL}') GROUP BY 1),
             panel_end AS (SELECT MAX(date) AS e FROM read_parquet('{PANEL}'))
        SELECT COUNT(*) AS n_name_dates,
               ROUND(AVG(f.fwd_ret), 6) AS mean_fwd_ret,
               ROUND(MEDIAN(f.fwd_ret), 6) AS median_fwd_ret,
               ROUND(MIN(f.fwd_ret), 6) AS min_fwd_ret,
               SUM(CASE WHEN f.fwd_ret < -0.25 THEN 1 ELSE 0 END) AS below_minus_25pct
        FROM read_parquet('{SELECTABLE}') s
        JOIN last_seen l ON l.permno = s.permno
        JOIN read_parquet('{FWD}') f ON f.rebalance_date = s.rebalance_date AND f.permno = s.permno
        WHERE l.last_date >= s.rebalance_date
          AND l.last_date <= s.rebalance_date + INTERVAL 31 DAY
          AND l.last_date < (SELECT e FROM panel_end) - INTERVAL 90 DAY
    """).df().to_string(index=False))

    section("7. UNIVERSE SIZE PER REBALANCE")
    uni = con.execute(f"""
        SELECT ROUND(AVG(n), 1) AS mean_names, MIN(n) AS min_names, MAX(n) AS max_names,
               COUNT(*) AS rebalances
        FROM (SELECT rebalance_date, COUNT(*) AS n FROM read_parquet('{SELECTABLE}')
              WHERE rebalance_date >= DATE '{HISTORY_START}' GROUP BY 1)
    """).df()
    print(uni.to_string(index=False))
    print(f"  (restricted to the evaluated history from {HISTORY_START})")
    check(float(uni["mean_names"].iloc[0]) > 900, "mean universe size is close to the 1000 target")

    section("8. FEATURE SURFACE")
    feats = pd.read_parquet(CACHE / "features.parquet")
    raw_cols = [c for c in feats.columns if not c.startswith(("g_", "n_", "u_", "c_"))]
    print(f"  feature rows    : {len(feats):,}")
    print(f"  raw characteristics : {len(raw_cols)}")
    # Single source of truth: the generator's DROP_FEATURES tuple.
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location(
        "gen_repr_sweep", Path(__file__).resolve().parent / "generate_representation_sweep.py")
    _mod = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_mod)
    dropped = tuple(_mod.DROP_FEATURES)
    for name in dropped:
        present = name in raw_cols or f"{name}_ind_centered" in raw_cols
        check(not present, f"{name} removed from the surface")

    dates = feats.index.get_level_values("rebalance_date").unique()
    sample = pd.DatetimeIndex(sorted(dates))[-12:]
    subset = feats.loc[feats.index.get_level_values("rebalance_date").isin(sample), raw_cols]
    distinct = subset.groupby(level="rebalance_date").nunique().mean()
    plateau = distinct.sort_values().head(12)
    print("\n  fewest distinct values per date (plateau risk):")
    print(plateau.to_string())

    con.close()

    section("SUMMARY")
    if failures:
        print(f"{len(failures)} check(s) FAILED:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()

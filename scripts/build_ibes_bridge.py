"""Build the standalone IBES ticker -> gvkey crosswalk from the IBES
recommendations summary file.

Why this artifact exists
------------------------
The IBES SUE (earnings surprise) extract identifies firms only by the IBES
ticker and the official exchange ticker -- it carries no CUSIP. The IBES
recommendations summary file is the one delivered IBES file that pairs the
IBES ticker with a CUSIP, which resolves to gvkey through the point-in-time
identifier bridge built from the WRDS ratios / Compustat fundamentals files.
Mapping SUE by exchange ticker alone covers 63% of announcements and
mis-assigns ~0.6% of the matches it does make (ticker reuse); routing through
this CUSIP-anchored crosswalk covers 93.5% with none of those collisions.

Rather than loading the full recommendations file at runtime purely for its
identifier columns, this script extracts the crosswalk ONCE into a small,
versioned parquet that the pipeline (and the manuscript) reference directly:

    data/ibes_ticker_bridge.parquet    one row per observed
                                       (ibes_ticker, oftic, cusip8, gvkey)
                                       combination, in first-appearance order
    data/ibes_ticker_bridge.meta.json  provenance: source-file stamp, input
                                       bridge stamp, row/coverage accounting

`auxiliary_data._map_sue` consumes the parquet through the same
`_stable_unique_map` disambiguation as before, so the resulting SUE->gvkey
assignment is identical to the one produced by loading the recommendations
file (asserted at build time below). Ambiguity is dropped, never resolved:
a ticker that ever points at two gvkeys maps nothing.

Usage (from project root, after any refresh of the WRDS files):
    python scripts/build_ibes_bridge.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import auxiliary_data as aux
from src.config import AUX_IBES_BRIDGE_FILE, AUX_RECOMMENDATIONS_FILE

IDENTIFIER_COLS = ["TICKER", "OFTIC", "CUSIP", "STATPERS"]


def build_bridge() -> tuple[pd.DataFrame, dict]:
    rec_path = aux._configured_path(AUX_RECOMMENDATIONS_FILE, "analyst recommendations")
    print(f"reading identifier columns from {rec_path.name} ...")
    rec = aux._read_selected_csv(rec_path, IDENTIFIER_COLS)
    n_raw = len(rec)

    aux._to_date(rec, ["STATPERS"])
    rec["ibes_ticker"] = aux._clean_text(rec["TICKER"])
    rec["oftic"] = aux._clean_upper(rec["OFTIC"])
    rec["cusip8"] = aux._cusip8(rec["CUSIP"])

    # Same eligibility as the runtime path: a usable row needs an IBES ticker,
    # a statistics period, and a CUSIP to anchor the gvkey.
    rec = rec.dropna(subset=["ibes_ticker", "STATPERS"])
    n_dated = len(rec)

    # CUSIP -> gvkey via the ratios/fundamentals identifier bridge, exactly as
    # `_mapped_recommendations` resolved it (ambiguous CUSIPs map nothing).
    bridge = aux._identifier_bridge()
    cusip_map = aux._stable_unique_map(
        bridge.dropna(subset=["cusip8", "gvkey"]), ["cusip8"], ["gvkey", "crsp_permno"]
    )
    rec = rec.merge(cusip_map, on="cusip8", how="left")
    rec["gvkey"] = pd.to_numeric(rec["gvkey"], errors="coerce").astype("Int64")
    n_resolved = int(rec["gvkey"].notna().sum())

    linked = rec.dropna(subset=["gvkey"]).reset_index(drop=True)
    # One row per observed identifier combination, first-appearance order --
    # `_stable_unique_map`'s groupby(...).first() semantics stay byte-identical
    # to running over the full recommendations frame.
    grouped = (
        linked.groupby(["ibes_ticker", "oftic", "cusip8", "gvkey"], sort=False, dropna=False)
        .agg(first_statpers=("STATPERS", "min"),
             last_statpers=("STATPERS", "max"),
             n_obs=("STATPERS", "size"))
        .reset_index()
    )
    for col in ("ibes_ticker", "oftic", "cusip8"):
        grouped[col] = grouped[col].astype("string")
    grouped["gvkey"] = grouped["gvkey"].astype("Int64")

    meta = {
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_file": rec_path.name,
        "source_token": aux._cache_token(rec_path, 0),
        "identifier_bridge_tokens": [
            aux._cache_token(p, 0)
            for p in (aux.AUX_RATIOS_FILE, aux.AUX_FUNDAMENTALS_FILE)
            if p is not None and p.exists()
        ],
        "rows_raw": int(n_raw),
        "rows_with_ticker_and_date": int(n_dated),
        "rows_gvkey_resolved": n_resolved,
        "gvkey_resolution_rate": round(n_resolved / max(n_dated, 1), 4),
        "bridge_rows": int(len(grouped)),
        "unique_ibes_tickers": int(grouped["ibes_ticker"].nunique()),
        "unique_gvkeys": int(grouped["gvkey"].nunique()),
    }
    return grouped, meta


def verify_against_recommendations_file(bridge_table: pd.DataFrame) -> None:
    """The crosswalk must reproduce the rec-file-based SUE mapping exactly."""
    from src.config import AUX_SUE_FILE

    if AUX_SUE_FILE is None or not AUX_SUE_FILE.exists():
        print("SUE file not configured; skipping equivalence check")
        return
    sue = aux._read_selected_csv(AUX_SUE_FILE, ["TICKER", "OFTIC"])
    sue["ibes_ticker"] = aux._clean_text(sue["TICKER"])
    sue["oftic"] = aux._clean_upper(sue["OFTIC"])

    old_frame = aux._mapped_recommendations(
        aux._configured_path(AUX_RECOMMENDATIONS_FILE, "analyst recommendations")
    )
    old_frame = old_frame.dropna(subset=["gvkey", "STATPERS", "ibes_ticker"])
    old_frame = old_frame.loc[:, ["ibes_ticker", "oftic", "gvkey", "cusip8"]]

    def resolve(frame: pd.DataFrame) -> pd.Series:
        b1 = aux._stable_unique_map(frame, ["ibes_ticker", "oftic"], ["gvkey"])
        b2 = aux._stable_unique_map(frame, ["ibes_ticker"], ["gvkey"])
        g1 = sue.merge(b1[["ibes_ticker", "oftic", "gvkey"]], on=["ibes_ticker", "oftic"], how="left")["gvkey"]
        g2 = sue.merge(b2[["ibes_ticker", "gvkey"]], on="ibes_ticker", how="left")["gvkey"]
        g1.index = g2.index = sue.index
        return g1.fillna(g2)

    got = resolve(bridge_table)
    want = resolve(old_frame)
    same = (got.isna() & want.isna()) | got.eq(want)
    if not bool(same.all()):
        raise AssertionError(
            f"crosswalk disagrees with the recommendations-file mapping on "
            f"{int((~same).sum())} of {len(same)} SUE rows"
        )
    print(f"equivalence check: {int(got.notna().sum()):,} of {len(got):,} SUE rows "
          f"gvkey-mapped, identical to the recommendations-file path")


def main() -> None:
    out_path = AUX_IBES_BRIDGE_FILE
    bridge_table, meta = build_bridge()
    verify_against_recommendations_file(bridge_table)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bridge_table.to_parquet(out_path, index=False)
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\nwrote {out_path} ({len(bridge_table):,} rows)")
    for key, value in meta.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()

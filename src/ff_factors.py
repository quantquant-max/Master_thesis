"""Daily Fama-French factor loading, shared by the feature and attribution paths.

Both consumers read the SAME two raw Ken French files:

  * `paths.ff_factors_daily_file`  -- the five-factor daily file (Mkt-RF, SMB,
    HML, RMW, CMA, RF)
  * `paths.ff_momentum_daily_file` -- the daily momentum file (MOM)

joined on date. Keeping one loader matters for more than tidiness: Ken French
rebuilds the entire factor history each time the underlying CRSP database is
updated, so two files of different vintages disagree by up to ~100 bp on a given
day, spread evenly across all sixty-odd years rather than concentrated at the
end. Pinning both sides to the same versioned files keeps one set of results
inside one vintage, and makes the factor data a reviewable input rather than a
cache of unknown provenance.

Percent units are converted to decimals here, once.
"""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["read_ken_french_csv", "load_factors_daily", "CANONICAL_TO_FF"]

# Ken French header spellings -> the lower-case names used across the codebase.
_RENAME = {
    "Mkt-RF": "mkt_rf", "SMB": "smb", "HML": "hml",
    "RMW": "rmw", "CMA": "cma", "RF": "rf", "Mom": "mom", "MOM": "mom",
}
# ... and back, for the attribution regression, which reports the published names.
CANONICAL_TO_FF = {
    "mkt_rf": "Mkt-RF", "smb": "SMB", "hml": "HML",
    "rmw": "RMW", "cma": "CMA", "rf": "RF", "mom": "MOM",
}

_HEADER_PREFIXES = (",Mkt-RF", "Date,", ",Mom", ",MOM")


def read_ken_french_csv(path_str: str, label: str) -> pd.DataFrame:
    """One Ken French daily CSV as decimal returns indexed by date.

    The preamble is sliced off in Python and only the table is handed to
    pandas. Counting lines for `skiprows` instead is fragile: these files carry
    a prose preamble of varying length and blank lines within the table, which
    pandas skips silently, so a raw line index and pandas' own row index drift
    apart and the first data row is read as the header.
    """
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")

    lines = path.read_text(encoding="utf-8").splitlines()
    header_row = None
    for row_num, line in enumerate(lines):
        if line.lstrip().startswith(_HEADER_PREFIXES):
            header_row = row_num
            break
    if header_row is None:
        raise ValueError(f"could not locate the header row in {label}: {path}")

    table = "\n".join(line for line in lines[header_row:] if line.strip())
    frame = pd.read_csv(io.StringIO(table))
    frame = frame.rename(columns={frame.columns[0]: "date"})
    frame = frame.rename(columns={c: _RENAME.get(str(c).strip(), str(c).strip())
                                  for c in frame.columns})

    frame["date"] = pd.to_datetime(frame["date"].astype(str).str.strip(),
                                   format="%Y%m%d", errors="coerce")
    frame = frame.dropna(subset=["date"])          # also drops the copyright footer
    value_cols = [c for c in frame.columns if c != "date"]
    for col in value_cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce") / 100.0
    # Ken French marks gaps with -99.99 / -999, which become -0.9999 / -9.99.
    for col in value_cols:
        frame.loc[frame[col] <= -0.99, col] = np.nan
    frame = frame.dropna(subset=value_cols, how="all")
    return frame.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()


@lru_cache(maxsize=4)
def load_factors_daily(ff_path_str: str, mom_path_str: str | None) -> pd.DataFrame:
    """Five-factor file joined with the momentum file, decimal, indexed by date.

    The join is inner, so no factor is ever carried across a day the other file
    does not cover.
    """
    factors = read_ken_french_csv(ff_path_str, "ff_factors_daily_file")
    required = {"mkt_rf", "rf"}
    missing = required.difference(factors.columns)
    if missing:
        raise ValueError(
            f"ff_factors_daily_file must contain {sorted(required)}; missing {sorted(missing)}")
    if mom_path_str:
        mom = read_ken_french_csv(mom_path_str, "ff_momentum_daily_file")
        if "mom" not in mom.columns:
            raise ValueError(
                f"ff_momentum_daily_file must contain a momentum column, got {list(mom.columns)}")
        factors = factors.join(mom[["mom"]], how="inner")
    factors = factors.dropna(subset=[c for c in factors.columns if c != "rf"], how="all")
    return factors.astype(np.float32, copy=False)

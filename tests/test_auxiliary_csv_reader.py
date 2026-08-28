"""Guards for the chunked auxiliary-CSV reader.

The pandas C tokenizer materialises every field of a chunk before `usecols`
drops anything, so the parser's peak allocation scales with rows x TOTAL
columns. A fixed 500k-row chunk on the 697-column Compustat fundamentals
extract asked for 348 million fields in one allocation and died with
"C error: out of memory" while the daily panel was resident. The reader now
budgets fields instead of rows.

Two properties matter and both are pinned here: the budget actually binds on a
wide file, and the parsed frame does not depend on where the chunk boundaries
fall -- otherwise the fix would have traded a crash for silently different
fundamentals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import auxiliary_data as aux


# --------------------------------------------------------------------------
# The field budget
# --------------------------------------------------------------------------
def test_wide_files_get_a_small_chunk_and_narrow_files_keep_the_cap():
    wide = aux._chunksize_for(697)          # the fundamentals extract
    narrow = aux._chunksize_for(12)         # the SUE extract
    assert wide * 697 <= aux._MAX_FIELDS_PER_CHUNK
    assert narrow == 500_000, "narrow files must keep the original cap"
    assert wide < 50_000, "a 697-column file must not be read in huge row chunks"


def test_budget_binds_across_a_wide_range_of_widths():
    for ncols in (1, 5, 12, 76, 200, 697, 2000, 20_000):
        rows = aux._chunksize_for(ncols)
        assert rows >= 10_000, "a floor keeps pathological widths from crawling"
        assert rows <= 500_000
        if rows > 10_000:
            assert rows * ncols <= aux._MAX_FIELDS_PER_CHUNK


def test_chunksize_never_collapses_to_zero_on_absurd_widths():
    assert aux._chunksize_for(10**9) == 10_000        # floor, not zero
    assert aux._chunksize_for(0) == 500_000           # degenerate width keeps the cap


# --------------------------------------------------------------------------
# Chunk-boundary invariance
# --------------------------------------------------------------------------
@pytest.fixture()
def wide_csv(tmp_path):
    """A wide file with the awkward cases: blanks, sentinels, mixed magnitudes."""
    rng = np.random.default_rng(0)
    n_rows, n_cols = 4000, 120
    data = {"gvkey": [f"{i % 700:06d}" for i in range(n_rows)],
            "datadate": pd.date_range("2000-01-31", periods=n_rows, freq="D").strftime("%Y-%m-%d")}
    for j in range(n_cols):
        col = rng.normal(0, 10 ** (j % 5), n_rows)
        col[rng.random(n_rows) < 0.2] = np.nan      # genuine gaps
        data[f"v{j}"] = col
    frame = pd.DataFrame(data)
    path = tmp_path / "wide.csv"
    frame.to_csv(path, index=False)
    return path, [f"v{j}" for j in range(6)] + ["gvkey", "datadate"]


def test_frame_is_identical_across_chunk_boundaries(wide_csv, monkeypatch):
    path, want = wide_csv
    a = aux._read_selected_csv(path, want, chunksize=97)      # boundaries everywhere
    b = aux._read_selected_csv(path, want, chunksize=4000)    # single chunk
    c = aux._read_selected_csv(path, want, chunksize=1001)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a, c)


def test_auto_chunking_matches_an_explicit_single_chunk(wide_csv):
    path, want = wide_csv
    auto = aux._read_selected_csv(path, want)
    single = aux._read_selected_csv(path, want, chunksize=10_000_000)
    pd.testing.assert_frame_equal(auto, single)


def test_only_requested_columns_are_returned(wide_csv):
    path, want = wide_csv
    got = aux._read_selected_csv(path, want)
    # pandas returns columns in file order, not request order; the contract is
    # that the requested SET comes back and nothing else rides along.
    assert set(got.columns) == set(want)


def test_missing_requested_columns_are_tolerated_but_all_missing_raises(wide_csv):
    path, want = wide_csv
    got = aux._read_selected_csv(path, want + ["column_that_does_not_exist"])
    assert "column_that_does_not_exist" not in got.columns
    assert len(got) == 4000
    with pytest.raises(ValueError, match="none of the requested columns"):
        aux._read_selected_csv(path, ["nope_a", "nope_b"])

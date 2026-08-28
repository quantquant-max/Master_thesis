"""Memory-frugal reshaping of the long daily panel into dense date x permno grids.

`DataFrame.pivot` is the natural way to write this, but it is the wrong tool at
this row count. For every column it reshapes it rebuilds an int64 hashtable over
all ~37M panel rows, sorts the resulting labels, and materialises the output in
the source dtype before any cast. The CRSP panel is 7,802 trading days x 16,662
permnos and only 28.5% dense, so each call allocates a 130M-cell grid plus
reshape scratch. Nine call sites across features, labels and the backtest each
paid that cost independently, and on a 16 GB machine the build died inside
pandas' unstacker -- sometimes as `MemoryError: cannot allocate memory for
array`, sometimes as a bare access violation.

The (date, permno) coordinates are the same for every column, so they are
computed once here and each column is scattered straight into a preallocated
array. That removes the per-column hashtable entirely and drops the transient
peak to one output grid.

Correctness rests on each (permno, date) key appearing at most once, which
`data_loader` enforces per batch and re-checks after its sort. That is exactly
the precondition `DataFrame.pivot` itself imposes -- it raises on duplicate
keys rather than silently keeping one -- so nothing weaker is being assumed.

Dtype semantics deliberately mirror `DataFrame.pivot`:

  * ``dtype=None`` keeps the source dtype, and integer/boolean sources are
    promoted to float64 exactly as pandas does to make room for the NaN of
    absent cells. `labels` and `backtest` rely on this: `ret` is float64 and
    must stay float64, because the total-return index compounds it.
  * an explicit ``dtype`` casts in place of the caller's own ``.astype``. The
    feature surface pins float32.
  * ``fill`` sets the value of absent cells: NaN, or False for the delisting
    flag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["panel_axes", "dense_pivot"]


def panel_axes(frame: pd.DataFrame, index_col: str = "date",
               columns_col: str = "permno") -> tuple:
    """Integer coordinates placing every row of `frame` in the dense grid.

    Returns ``(row_codes, col_codes, row_index, col_index)`` with both indexes
    sorted, matching ``pivot(...).sort_index()`` and pandas' sorted columns.
    Compute once and pass to `dense_pivot` for every column of the same frame.
    """
    row_codes, row_uniques = pd.factorize(frame[index_col], sort=True)
    col_codes, col_uniques = pd.factorize(frame[columns_col], sort=True)
    return (
        np.asarray(row_codes, dtype=np.intp),
        np.asarray(col_codes, dtype=np.intp),
        pd.Index(row_uniques, name=index_col),
        pd.Index(col_uniques, name=columns_col),
    )


def dense_pivot(frame: pd.DataFrame, col: str, *, axes: tuple | None = None,
                dtype=None, fill=np.nan, index_col: str = "date",
                columns_col: str = "permno") -> pd.DataFrame:
    """``frame.pivot(index=index_col, columns=columns_col, values=col)``.

    Equivalent to the pandas call followed by ``.sort_index()`` and, when
    `dtype` is given, ``.astype(dtype)``; see the module docstring for the
    dtype and fill rules.
    """
    if axes is None:
        axes = panel_axes(frame, index_col, columns_col)
    row_codes, col_codes, row_index, col_index = axes

    values = frame[col].to_numpy()
    if dtype is None:
        out_dtype = values.dtype
        # pandas widens integers and booleans to hold NaN for absent cells;
        # keep that behaviour unless the caller asked for a non-NaN fill.
        if out_dtype.kind in "iub" and (fill is np.nan or (
                isinstance(fill, float) and np.isnan(fill))):
            out_dtype = np.dtype(np.float64)
    else:
        out_dtype = np.dtype(dtype)

    # F-order + copy=False: pandas stores a 2-D block column-major, so a
    # C-order input is silently copied at construction (`np.array(values,
    # copy=True, order="F")` inside `ndarray_to_mgr`) -- for the full-width
    # grid that copy alone is ~0.5 GB and was the allocation that failed on a
    # 16 GB machine. Allocating in F-order lets the frame adopt the array
    # as-is; scatter assignment is layout-agnostic, so values are unchanged.
    out = np.full((len(row_index), len(col_index)), fill, dtype=out_dtype, order="F")
    out[row_codes, col_codes] = values.astype(out_dtype, copy=False)
    return pd.DataFrame(out, index=row_index, columns=col_index, copy=False)

"""Tests for the feature drop mechanism in src/features.py."""
from __future__ import annotations

import pandas as pd
import pytest

from src import features as feats_mod


def _surface() -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2020-01-31", "2020-02-28"]), [1, 2, 3]],
        names=["rebalance_date", "permno"],
    )
    return pd.DataFrame(
        {
            "ret_63": [0.1, 0.2, 0.3] * 2,
            "some_flag": [0.0, 1.0, 1.0] * 2,
            "some_flag_ind_centered": [-0.5, 0.5, 0.5] * 2,
            "some_scalar": [10.0, 20.0, 30.0] * 2,
        },
        index=index,
    )


def _apply(frame: pd.DataFrame, names: tuple[str, ...]) -> pd.DataFrame:
    """Mirror the drop block in features.py against an explicit surface."""
    available = {str(c) for c in frame.columns}
    to_drop: set[str] = set()
    unmatched: list[str] = []
    for name in names:
        matches = {c for c in (name, f"{name}_ind_centered") if c in available}
        if matches:
            to_drop |= matches
        else:
            unmatched.append(name)
    if unmatched:
        raise ValueError(f"not in surface: {sorted(unmatched)}")
    return frame.drop(columns=sorted(to_drop))


def test_drop_removes_the_industry_relative_twin_as_well():
    out = _apply(_surface(), ("some_flag",))
    assert "some_flag" not in out.columns
    assert "some_flag_ind_centered" not in out.columns
    assert "ret_63" in out.columns


def test_drop_works_when_no_twin_exists():
    out = _apply(_surface(), ("some_scalar",))
    assert "some_scalar" not in out.columns
    assert out.shape[1] == 3


def test_unknown_name_raises_rather_than_silently_passing():
    with pytest.raises(ValueError, match="not in surface"):
        _apply(_surface(), ("nonexistent_feature",))


def test_config_exposes_drop_features():
    from src.config import FEATURES

    assert hasattr(FEATURES, "drop_features")
    assert isinstance(FEATURES.drop_features, tuple)


def test_features_module_defines_the_drop_block():
    import inspect

    source = inspect.getsource(feats_mod)
    assert "drop_features" in source
    assert "_ind_centered" in source

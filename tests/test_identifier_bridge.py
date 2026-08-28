"""Regression tests for the gvkey <-> PERMNO identifier bridge.

The auxiliary files (ratios, statements, analyst) are keyed on Compustat's
gvkey. Under the CRSP panel the price side is keyed on PERMNO. Every auxiliary
feature therefore crosses an identifier boundary, and a silent error there
attaches one company's fundamentals to another company's traded shares -- a
defect that produces plausible-looking features and is invisible in aggregate
diagnostics.

These tests pin the four properties that make the crossing safe:

  1. point-in-time      -- a link is never used before it was observed
  2. no fan-out         -- one observation never becomes several
  3. ambiguity dropped  -- never resolved by position
  4. Compustat unchanged -- the gvkey path is a pure rename
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import auxiliary_data as aux


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _bridge(rows: list[tuple[str, int, object]]) -> pd.DataFrame:
    """Build a bridge frame from (asof_date, gvkey, crsp_permno) rows."""
    frame = pd.DataFrame(rows, columns=["asof_date", "gvkey", "crsp_permno"])
    frame["asof_date"] = pd.to_datetime(frame["asof_date"])
    frame["gvkey"] = frame["gvkey"].astype("Int64")
    frame["crsp_permno"] = frame["crsp_permno"].astype("Int64")
    frame["cusip8"] = pd.NA
    frame["ticker"] = pd.NA
    frame["source"] = "test"
    return frame


def _obs(rows: list[tuple[int, str, float]]) -> pd.DataFrame:
    """Observation frame from (gvkey, usable_date, value) rows."""
    frame = pd.DataFrame(rows, columns=["gvkey", "usable_date", "value"])
    frame["gvkey"] = frame["gvkey"].astype("Int64")
    frame["usable_date"] = pd.to_datetime(frame["usable_date"])
    return frame


@pytest.fixture
def crsp_space(monkeypatch):
    monkeypatch.setattr(aux, "PANEL_ID_SPACE", "permno")


@pytest.fixture
def gvkey_space(monkeypatch):
    monkeypatch.setattr(aux, "PANEL_ID_SPACE", "gvkey")


def _patch_bridge(monkeypatch, frame: pd.DataFrame) -> None:
    monkeypatch.setattr(aux, "_identifier_bridge", lambda: frame)


# --------------------------------------------------------------------------
# 1. Point-in-time
# --------------------------------------------------------------------------
def test_link_is_never_used_before_it_was_observed(crsp_space, monkeypatch):
    """A link first seen in 2021 must not map a 2020 observation."""
    _patch_bridge(monkeypatch, _bridge([("2021-01-01", 1001, 77777)]))
    out = aux._attach_panel_id(_obs([(1001, "2020-06-30", 1.0)]), "usable_date")
    assert out.empty, "a future link leaked backwards"


def test_link_applies_from_its_observation_date_onward(crsp_space, monkeypatch):
    _patch_bridge(monkeypatch, _bridge([("2020-01-01", 1001, 77777)]))
    out = aux._attach_panel_id(
        _obs([(1001, "2019-12-31", 1.0), (1001, "2020-01-01", 2.0), (1001, "2020-06-30", 3.0)]),
        "usable_date",
    )
    assert out["value"].tolist() == [2.0, 3.0]
    assert out["panel_id"].eq(77777).all()


def test_permno_change_is_honoured_at_the_transition_date(crsp_space, monkeypatch):
    """3% of linked gvkeys change PERMNO. The pre-change rows must keep the old
    PERMNO; flattening to one value would misattribute an entire history."""
    _patch_bridge(monkeypatch, _bridge([
        ("2015-01-01", 1001, 11111),
        ("2020-01-01", 1001, 22222),
    ]))
    out = aux._attach_panel_id(
        _obs([(1001, "2016-06-30", 1.0), (1001, "2019-12-31", 2.0), (1001, "2020-03-31", 3.0)]),
        "usable_date",
    )
    assert out["panel_id"].tolist() == [11111, 11111, 22222]


# --------------------------------------------------------------------------
# 2. No fan-out
# --------------------------------------------------------------------------
def test_repeated_link_rows_do_not_duplicate_observations(crsp_space, monkeypatch):
    _patch_bridge(monkeypatch, _bridge([
        ("2020-01-01", 1001, 77777),
        ("2020-01-01", 1001, 77777),   # duplicate row in the source
        ("2020-02-01", 1001, 77777),
    ]))
    obs = _obs([(1001, "2020-06-30", 1.0)])
    out = aux._attach_panel_id(obs, "usable_date")
    assert len(out) == 1


def test_map_has_one_row_per_gvkey_date(crsp_space, monkeypatch):
    _patch_bridge(monkeypatch, _bridge([
        ("2020-01-01", 1001, 77777),
        ("2020-01-01", 1001, 77777),
        ("2020-01-01", 1002, 88888),
    ]))
    link = aux._gvkey_permno_asof()
    assert not link.duplicated(["asof_date", "gvkey"]).any()


def test_many_gvkeys_to_one_permno_does_not_fan_out(crsp_space, monkeypatch):
    """Two gvkeys can point at one PERMNO after a reorganisation."""
    _patch_bridge(monkeypatch, _bridge([
        ("2020-01-01", 1001, 77777),
        ("2020-01-01", 1002, 77777),
    ]))
    out = aux._attach_panel_id(
        _obs([(1001, "2020-06-30", 1.0), (1002, "2020-06-30", 2.0)]), "usable_date"
    )
    assert len(out) == 2
    assert out["panel_id"].eq(77777).all()


# --------------------------------------------------------------------------
# 3. Ambiguity is dropped, never resolved by position
# --------------------------------------------------------------------------
def test_one_gvkey_two_permnos_same_date_is_dropped(crsp_space, monkeypatch):
    _patch_bridge(monkeypatch, _bridge([
        ("2020-01-01", 1001, 11111),
        ("2020-01-01", 1001, 22222),
    ]))
    link = aux._gvkey_permno_asof()
    assert link.empty, "an ambiguous gvkey-date link must not be resolved arbitrarily"
    out = aux._attach_panel_id(_obs([(1001, "2020-06-30", 1.0)]), "usable_date")
    assert out.empty


def test_ambiguity_on_one_date_does_not_poison_other_dates(crsp_space, monkeypatch):
    _patch_bridge(monkeypatch, _bridge([
        ("2020-01-01", 1001, 11111),
        ("2020-01-01", 1001, 22222),   # ambiguous, dropped
        ("2021-01-01", 1001, 33333),   # clean, kept
    ]))
    out = aux._attach_panel_id(
        _obs([(1001, "2020-06-30", 1.0), (1001, "2021-06-30", 2.0)]), "usable_date"
    )
    assert out["value"].tolist() == [2.0]
    assert out["panel_id"].tolist() == [33333]


def test_unmapped_observations_are_dropped_not_zero_filled(crsp_space, monkeypatch):
    _patch_bridge(monkeypatch, _bridge([("2020-01-01", 1001, 77777)]))
    out = aux._attach_panel_id(
        _obs([(1001, "2020-06-30", 1.0), (9999, "2020-06-30", 2.0)]), "usable_date"
    )
    assert out["value"].tolist() == [1.0]
    assert out["panel_id"].notna().all()


def test_empty_bridge_raises_rather_than_silently_dropping_everything(crsp_space, monkeypatch):
    _patch_bridge(monkeypatch, _bridge([]))
    with pytest.raises(ValueError, match="identifier bridge"):
        aux._attach_panel_id(_obs([(1001, "2020-06-30", 1.0)]), "usable_date")


# --------------------------------------------------------------------------
# 4. The Compustat path is unchanged
# --------------------------------------------------------------------------
def test_gvkey_panel_is_an_identity_mapping(gvkey_space, monkeypatch):
    """Under the Compustat panel the bridge must never be consulted at all."""
    def _boom():
        raise AssertionError("bridge consulted on the gvkey path")
    monkeypatch.setattr(aux, "_identifier_bridge", _boom)

    obs = _obs([(1001, "2020-06-30", 1.0), (1002, "2020-06-30", 2.0)])
    out = aux._attach_panel_id(obs, "usable_date")
    assert out["panel_id"].tolist() == [1001, 1002]
    assert len(out) == len(obs)


def test_gvkey_panel_keeps_rows_with_no_crsp_link(gvkey_space, monkeypatch):
    obs = _obs([(9999, "2020-06-30", 1.0)])
    out = aux._attach_panel_id(obs, "usable_date")
    assert len(out) == 1


# --------------------------------------------------------------------------
# 5. Row order and alignment survive the crossing
# --------------------------------------------------------------------------
def test_observation_row_order_is_preserved(crsp_space, monkeypatch):
    _patch_bridge(monkeypatch, _bridge([
        ("2019-01-01", 1001, 11111),
        ("2019-01-01", 1002, 22222),
    ]))
    obs = _obs([
        (1001, "2020-03-31", 1.0),
        (1002, "2020-01-31", 2.0),
        (1001, "2020-02-29", 3.0),
    ])
    out = aux._attach_panel_id(obs, "usable_date")
    assert out["value"].tolist() == [1.0, 2.0, 3.0], "input order must be preserved"
    assert out["panel_id"].tolist() == [11111, 22222, 11111]


def test_selected_frame_uses_panel_id_not_gvkey():
    idx = pd.MultiIndex.from_arrays(
        [pd.to_datetime(["2020-01-31", "2020-01-31"]), [10001, 10002]],
        names=["rebalance_date", "permno"],
    )
    sel = aux._selected_frame(idx)
    assert "panel_id" in sel.columns and "gvkey" not in sel.columns
    assert sel["panel_id"].tolist() == [10001, 10002]
    assert sel["__row_order"].tolist() == [0, 1]


# --------------------------------------------------------------------------
# 6. Against the real bridge artifact
# --------------------------------------------------------------------------
@pytest.mark.skipif(
    not (aux.CACHE_DIR / "extra_identifier_bridge.parquet").exists(),
    reason="identifier bridge cache not built",
)
def test_real_bridge_map_is_unique_and_monotone(crsp_space):
    link = aux._gvkey_permno_asof()
    assert not link.empty
    assert not link.duplicated(["asof_date", "gvkey"]).any()
    assert link["asof_date"].is_monotonic_increasing, "merge_asof requires a sorted right frame"
    assert link["gvkey"].notna().all() and link["permno"].notna().all()


@pytest.mark.skipif(
    not (aux.CACHE_DIR / "extra_identifier_bridge.parquet").exists(),
    reason="identifier bridge cache not built",
)
def test_real_bridge_maps_a_useful_share_of_observations(crsp_space):
    """A collapse in coverage would silently empty every auxiliary feature."""
    link = aux._gvkey_permno_asof()
    n_gvkey = link["gvkey"].nunique()
    assert n_gvkey > 10_000, f"only {n_gvkey} gvkeys carry a PERMNO link"

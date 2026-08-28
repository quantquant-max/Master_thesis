"""Guards that keep stale or mixed artifacts out of the record.

Pins the cache and resume guards: the cache signature must move when anything that
shapes cache content moves (config fields AND the content stamp of every data
input), and a resume into a run directory produced under a different
specification must be refused before its provenance record is touched.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pytest

import run_backtest as rb


# --------------------------------------------------------------------------
# Cache-signature sensitivity
# --------------------------------------------------------------------------
def test_signature_moves_with_a_feature_config_field(monkeypatch):
    base = rb._cache_signature()
    monkeypatch.setattr(rb, "FEATURES", replace(rb.FEATURES, vol_span=997))
    assert rb._cache_signature() != base


def test_signature_moves_with_a_label_config_field(monkeypatch):
    base = rb._cache_signature()
    monkeypatch.setattr(rb, "LABELS", replace(rb.LABELS, n_bins=7))
    assert rb._cache_signature() != base


def test_signature_moves_when_the_raw_file_changes_in_place(tmp_path, monkeypatch):
    """A refreshed download under the same path must invalidate the caches."""
    raw = tmp_path / "raw.parquet"
    raw.write_bytes(b"version-one")
    monkeypatch.setattr(rb, "DATA_FILE", raw)
    first = rb._cache_signature()
    raw.write_bytes(b"version-two-longer")   # size change under the same name
    assert rb._cache_signature() != first


def test_signature_records_content_stamps_not_bare_paths():
    sig = rb._cache_signature()
    stamp = sig["data_file"]
    assert set(stamp) >= {"path", "size", "mtime_ns"}
    for key in ("ff_factors_daily_file", "ff_momentum_daily_file"):
        assert sig[key] is None or set(sig[key]) >= {"path", "size", "mtime_ns"}


# --------------------------------------------------------------------------
# Resume compatibility guard
# --------------------------------------------------------------------------
def _run_dir_with(tmp_path: Path, **meta) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return run_dir


def test_resume_refused_when_config_hash_differs(tmp_path):
    run_dir = _run_dir_with(tmp_path, config_hash="AAA", cache_signature_hash="S1", args={"fast": False})
    current = {"config_hash": "BBB", "cache_signature_hash": "S1"}
    with pytest.raises(ValueError, match="resume refused"):
        rb._verify_resume_compatibility(run_dir, current, argparse.Namespace(fast=False))


def test_resume_refused_when_cache_signature_differs(tmp_path):
    run_dir = _run_dir_with(tmp_path, config_hash="AAA", cache_signature_hash="S1", args={"fast": False})
    current = {"config_hash": "AAA", "cache_signature_hash": "S2"}
    with pytest.raises(ValueError, match="resume refused"):
        rb._verify_resume_compatibility(run_dir, current, argparse.Namespace(fast=False))


def test_resume_refused_when_fast_flag_differs(tmp_path):
    run_dir = _run_dir_with(tmp_path, config_hash="AAA", cache_signature_hash="S1", args={"fast": True})
    current = {"config_hash": "AAA", "cache_signature_hash": "S1"}
    with pytest.raises(ValueError, match="fast"):
        rb._verify_resume_compatibility(run_dir, current, argparse.Namespace(fast=False))


def test_resume_allowed_when_everything_matches(tmp_path):
    run_dir = _run_dir_with(tmp_path, config_hash="AAA", cache_signature_hash="S1", args={"fast": False})
    current = {"config_hash": "AAA", "cache_signature_hash": "S1"}
    rb._verify_resume_compatibility(run_dir, current, argparse.Namespace(fast=False))


def test_resume_allowed_into_an_empty_directory(tmp_path):
    run_dir = tmp_path / "fresh"
    run_dir.mkdir()
    rb._verify_resume_compatibility(run_dir, {"config_hash": "AAA"}, argparse.Namespace(fast=False))

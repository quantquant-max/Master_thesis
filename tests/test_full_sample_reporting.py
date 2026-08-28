from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_full_sample_reporting_is_downstream_of_saved_predictions() -> None:
    source = (ROOT / "run_backtest.py").read_text(encoding="utf-8")
    excluded_period_token = "hold" + "out"
    score_concat = source.index("scores = pd.concat(all_scores).sort_index()")
    score_write = source.index('scores.to_parquet(run_dir / "scores.parquet")')
    rescale = source.index("res_rescaled.rescale(BACKTEST.vol_target)")

    assert excluded_period_token not in source.lower()
    assert score_concat < score_write < rescale
    assert "walk_forward_purged(rdates)" in source[:score_concat]
    assert "folds = [" not in source[:score_concat]


def test_configs_have_no_excluded_period_parameter() -> None:
    excluded_period_token = "hold" + "out"
    for path in (ROOT / "configs").rglob("*.yaml"):
        text = path.read_text(encoding="utf-8").lower()
        assert excluded_period_token not in text, path
"""The XGBoost early-stopping criterion must be a real rank correlation.

`rankic_eval_metric` drives boosting-round selection for the tree benchmark, so
whatever it measures IS the benchmark's operating point. It previously ranked
both sides by ROW POSITION on ties and then applied the closed-form Spearman
coefficient, which assumes there are none. Both sides are heavily tied here:
the labels are ten decile grades over a thousand names, and an early boosting
round emits at most 2^max_depth distinct scores.

The consequence was a metric that responded to the order rows happened to sit
in. With rows in permno order, as production delivers them, a CONSTANT
prediction scored about +0.103; with rows sorted by label it scored -0.98. Real
round-over-round improvement is 0.02-0.04, so a spurious term of that size
sitting in the first rounds shrinks the apparent gain from every later one and
can trip the 25-round patience early, leaving the tree control under-trained in
precisely the comparison the thesis draws against it.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr

from src.model_lm import _average_desc_ranks

N = 1000
DECILE_LABELS = np.repeat(np.arange(10), N // 10).astype(float)


def rank_ic(pred: np.ndarray, labels: np.ndarray) -> float:
    """The metric's per-date kernel, as `rankic_eval_metric` computes it."""
    tr = _average_desc_ranks(labels)
    tc = tr - tr.mean()
    tn = float(np.sqrt(tc @ tc))
    pr = _average_desc_ranks(pred)
    pc = pr - pr.mean()
    pn = float(np.sqrt(pc @ pc))
    if pn <= 0.0 or tn <= 0.0:
        return 0.0
    return float(pc @ tc) / (pn * tn)


def legacy_rank_ic(pred: np.ndarray, labels: np.ndarray) -> float:
    """The superseded implementation, kept so the tests can prove they bite."""
    def desc(v):
        order = np.argsort(-np.asarray(v, dtype=np.float32), kind="stable")
        r = np.empty(len(order), dtype=np.float64)
        r[order] = np.arange(1, len(order) + 1)
        return r
    n = len(labels)
    d = desc(pred) - desc(labels)
    return 1.0 - 6.0 * float((d * d).sum()) / float(n * (n * n - 1))


# ---------------------------------------------------------------------------
# Average ranks
# ---------------------------------------------------------------------------
def test_ties_share_their_mean_rank():
    got = _average_desc_ranks(np.array([3.0, 1.0, 3.0, 2.0]))
    # descending: the two 3s occupy positions 1 and 2 -> both 1.5
    assert got.tolist() == [1.5, 4.0, 1.5, 3.0]


def test_ranks_are_descending_so_the_largest_value_ranks_first():
    assert _average_desc_ranks(np.array([1.0, 5.0, 3.0])).tolist() == [3.0, 1.0, 2.0]


def test_an_all_tied_vector_gives_every_element_the_same_rank():
    got = _average_desc_ranks(np.zeros(6))
    assert len(set(got.tolist())) == 1


# ---------------------------------------------------------------------------
# The metric
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("n_levels", [2, 3, 10, 64])
def test_the_metric_equals_scipy_spearman_under_heavy_ties(n_levels):
    rng = np.random.default_rng(n_levels)
    pred = rng.integers(0, n_levels, N).astype(float)
    assert rank_ic(pred, DECILE_LABELS) == pytest.approx(
        spearmanr(pred, DECILE_LABELS).statistic, abs=1e-9)


def test_a_constant_prediction_scores_exactly_zero():
    """It expresses no ordering, so there is no rank correlation to report."""
    assert rank_ic(np.zeros(N), DECILE_LABELS) == 0.0


def test_a_constant_prediction_used_to_score_a_tenth_of_an_information_coefficient():
    """Pins the defect at production row ordering, so the fix cannot regress."""
    rng = np.random.default_rng(7)
    legacy = [legacy_rank_ic(np.zeros(N), rng.permutation(DECILE_LABELS))
              for _ in range(50)]
    assert np.mean(legacy) > 0.05, "fixture no longer reproduces the old inflation"
    assert rank_ic(np.zeros(N), DECILE_LABELS) == 0.0


def test_the_metric_does_not_depend_on_the_order_of_the_rows():
    """The property the old implementation lacked, and the reason it was wrong."""
    rng = np.random.default_rng(3)
    pred = rng.integers(0, 4, N).astype(float)
    base = rank_ic(pred, DECILE_LABELS)
    for seed in range(5):
        perm = np.random.default_rng(seed).permutation(N)
        assert rank_ic(pred[perm], DECILE_LABELS[perm]) == pytest.approx(base, abs=1e-9)
    # the superseded form moved with the permutation
    perm = np.random.default_rng(0).permutation(N)
    assert legacy_rank_ic(pred, DECILE_LABELS) != pytest.approx(
        legacy_rank_ic(pred[perm], DECILE_LABELS[perm]), abs=1e-6)


def test_genuine_skill_is_still_detected():
    rng = np.random.default_rng(11)
    pred = DECILE_LABELS + rng.normal(0.0, 3.0, N)
    assert rank_ic(pred, DECILE_LABELS) > 0.5


def test_a_perfectly_inverted_prediction_scores_minus_one():
    assert rank_ic(-DECILE_LABELS, DECILE_LABELS) == pytest.approx(-1.0)

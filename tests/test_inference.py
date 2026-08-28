"""Correctness checks for the paired-Sharpe inference layer.

These pin the properties that make the reported p-values meaningful: the
delta-method variance must match a brute-force bootstrap variance, the test must
have approximately nominal size under a true null, the multiplicity procedures
must be conservative in the right direction, and the estimator must be invariant
to the annualisation constant.
"""
import numpy as np
import pandas as pd
import pytest

from src import inference as inf


def _series(x, start="2003-04-30"):
    idx = pd.date_range(start, periods=len(x), freq="ME")
    return pd.Series(x, index=idx)


def test_nw_lag_rule_matches_protocol():
    # floor(4 (264/100)^(2/9)) = floor(4.96) = 4
    assert inf.newey_west_lag_rule(264) == 4
    # and it moves on shorter samples, which is the point of making it a rule
    assert inf.newey_west_lag_rule(24) < inf.newey_west_lag_rule(264)


def test_hac_covariance_reduces_to_sample_cov_at_lag_zero():
    rng = np.random.default_rng(0)
    V = rng.normal(size=(500, 3))
    S = inf.hac_covariance(V, 0)
    Vc = V - V.mean(axis=0)
    assert np.allclose(S, Vc.T @ Vc / len(V))


def test_delta_method_se_matches_iid_bootstrap_variance():
    """With iid data the HAC delta-method SE must agree with a plain bootstrap."""
    rng = np.random.default_rng(1)
    n = 3000
    a = rng.normal(0.004, 0.03, n)
    b = rng.normal(0.007, 0.032, n)
    _, se, _ = inf.sharpe_difference_se(a, b, lag=0, periods_per_year=12.0)

    boot = np.empty(2000)
    for i in range(2000):
        idx = rng.integers(0, n, n)
        A, B = a[idx], b[idx]
        sr = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(12.0)
        boot[i] = sr(B) - sr(A)
    assert se == pytest.approx(boot.std(ddof=1), rel=0.15)


def test_sharpe_difference_is_annualisation_invariant_in_t():
    rng = np.random.default_rng(2)
    a = rng.normal(0.004, 0.03, 400)
    b = rng.normal(0.006, 0.03, 400)
    d1, s1, _ = inf.sharpe_difference_se(a, b, periods_per_year=12.0)
    d2, s2, _ = inf.sharpe_difference_se(a, b, periods_per_year=252.0)
    assert (d1 / s1) == pytest.approx(d2 / s2, rel=1e-10)


def test_paired_test_has_approximately_nominal_size_under_null():
    """Two independent draws from the SAME distribution: reject ~5% of the time."""
    rng = np.random.default_rng(3)
    rejects = 0
    trials = 60
    for i in range(trials):
        a = rng.normal(0.005, 0.03, 264)
        b = rng.normal(0.005, 0.03, 264)
        r = inf.paired_sharpe_test(_series(a), _series(b), n_boot=400, seed=i)
        if np.isfinite(r["p_delta_studentised"]) and r["p_delta_studentised"] < 0.05:
            rejects += 1
    # Binomial(60, 0.05): P(>=8) is small; allow slack for the small trial count.
    assert rejects <= 8, f"size looks inflated: {rejects}/{trials} rejections"


def test_paired_test_detects_a_large_true_difference():
    rng = np.random.default_rng(4)
    common = rng.normal(0, 0.03, 264)
    a = common + rng.normal(0.000, 0.005, 264)
    b = common + rng.normal(0.012, 0.005, 264)   # large, highly paired difference
    r = inf.paired_sharpe_test(_series(a), _series(b), n_boot=800, seed=0)
    assert r["delta_sharpe"] > 0
    assert r["p_delta_studentised"] < 0.05
    assert r["ci_low"] > 0


def test_circular_bootstrap_samples_all_positions_uniformly():
    """The non-circular scheme under-samples the endpoints; the circular one must not."""
    rng = np.random.default_rng(5)
    n, block = 100, 5
    counts = np.zeros(n)
    for _ in range(4000):
        counts[inf._circular_block_index(rng, n, block)] += 1
    rel = counts / counts.mean()
    assert rel.min() > 0.9 and rel.max() < 1.1


def test_benjamini_hochberg_is_less_conservative_than_holm():
    """BH controls the false discovery rate, Holm the family-wise error rate, so
    no BH-adjusted p may exceed the Holm value for the same family. Holm is
    written out here rather than imported: the thesis does not use it, and the
    comparison is against its textbook definition."""
    raw = [0.001, 0.008, 0.02, 0.04, 0.2, 0.5]
    p = {f"h{i}": v for i, v in enumerate(raw)}
    m, running, holm = len(raw), 0.0, {}
    for i, v in enumerate(sorted(raw)):
        running = min(1.0, max(running, (m - i) * v))
        holm[f"h{raw.index(v)}"] = running
    bh = inf.benjamini_hochberg(p)
    assert all(bh[k] <= holm[k] + 1e-12 for k in p)


def test_romano_wolf_is_no_more_conservative_than_bonferroni():
    """RW exploits dependence, so it must not be uniformly harsher than Bonferroni."""
    rng = np.random.default_rng(6)
    names = [f"c{i}" for i in range(5)]
    t = {k: 3.0 - 0.2 * i for i, k in enumerate(names)}
    # strongly dependent null draws
    common = rng.normal(size=(4000, 1))
    t_boot = common + 0.3 * rng.normal(size=(4000, 5))
    adj = inf.romano_wolf(t, t_boot, names)
    bonf = min(1.0, 5 * 2 * (1 - 0.9987))     # rough Bonferroni at |t|=3
    assert adj["c0"] <= bonf + 0.05
    # monotone in the stepdown order
    vals = [adj[k] for k in names]
    assert all(vals[i] <= vals[i + 1] + 1e-12 for i in range(len(vals) - 1))


def test_pooled_se_reduces_to_the_single_pair_delta_method():
    """With K=1 the pooled estimator must be exactly `sharpe_difference_se`."""
    rng = np.random.default_rng(8)
    a = rng.normal(0.004, 0.03, 264)
    b = rng.normal(0.006, 0.032, 264)
    d1, s1, l1 = inf.sharpe_difference_se(a, b, periods_per_year=12.0)
    d2, s2, l2 = inf.pooled_sharpe_difference_se([a], [b], periods_per_year=12.0)
    assert d2 == pytest.approx(d1, rel=1e-12)
    assert s2 == pytest.approx(s1, rel=1e-12)
    assert l1 == l2


def test_pooled_se_carries_cross_pair_dependence():
    """Two IDENTICAL pairs: the pooled SE must equal the single-pair SE.

    Treating the pairs as independent would divide by sqrt(2); the joint HAC
    covariance's off-diagonal blocks are what prevent that, and they are the
    reason the pooled primary needs this estimator rather than a naive average
    of per-pair variances.
    """
    rng = np.random.default_rng(9)
    a = rng.normal(0.004, 0.03, 264)
    b = rng.normal(0.006, 0.032, 264)
    d1, s1, _ = inf.sharpe_difference_se(a, b, periods_per_year=12.0)
    dp, sp, _ = inf.pooled_sharpe_difference_se([a, a], [b, b], periods_per_year=12.0)
    assert dp == pytest.approx(d1, rel=1e-12)
    assert sp == pytest.approx(s1, rel=1e-10)


def test_joint_family_pooled_contrast_recovers_a_common_effect():
    rng = np.random.default_rng(7)
    mkt = rng.normal(0, 0.03, 264)
    pairs = {}
    for j in range(5):
        base = mkt + rng.normal(0, 0.01, 264)
        pairs[f"obj{j}"] = (_series(base), _series(base + rng.normal(0.004, 0.004, 264)))
    out = inf.joint_family_test(pairs, n_boot=500, seed=0)
    assert out["pooled"]["delta_sharpe"] > 0
    assert out["pooled"]["p_studentised"] < 0.05
    assert out["pooled"]["n_members"] == 5
    assert set(out["contrasts"]) == set(pairs)

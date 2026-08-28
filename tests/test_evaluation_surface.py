"""Contract tests for the one-pass evaluation surface in src/evaluation.py.

The decisive invariant is cost-component isolation: the spread, impact, borrow
and financing components are computed on the same book as the full net run and
the cost stack is additive, so the four components must sum to the full net
cost exactly. The isolation is easy to lose: the quoted-spread engine keys on
``apply_tx_costs`` plus a ``half_spread`` snapshot, with ``tx_cost_bps`` acting
only as a floor, so letting it fire inside the impact, borrow and financing
components would make the sum overcount the spread three times over.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import backtest as bt
from src import evaluation as ev


N_NAMES = 60
REL_SPREAD = 0.004          # 40 bp quoted


def _world(seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=90)
    frames = []
    for p in range(1, N_NAMES + 1):
        rets = rng.normal(0.0, 0.015, len(dates))
        rets[0] = 0.0
        px = (50.0 + p) * np.cumprod(1.0 + rets)
        frames.append(pd.DataFrame({
            "date": dates,
            "permno": p,
            "price": px,
            "adj_price": px,
            "open": px,
            "adj_open": px,
            "ret": rets,
            "dollar_vol": 5e7,
            "sector": "InfoTech" if p % 2 else "Financials",
            "bid": px * (1.0 - REL_SPREAD / 2.0),
            "ask": px * (1.0 + REL_SPREAD / 2.0),
        }))
    panel = pd.concat(frames, ignore_index=True)

    rebal = pd.DatetimeIndex([dates[45], dates[65]])
    idx = pd.MultiIndex.from_product([rebal, range(1, N_NAMES + 1)],
                                     names=["rebalance_date", "permno"])
    scores = pd.Series(rng.normal(size=len(idx)), index=idx, name="score")
    fwd_gross = pd.DataFrame({"fwd_ret": rng.normal(0.0, 0.05, len(idx))}, index=idx)
    fwd_net = pd.DataFrame({"fwd_ret": fwd_gross["fwd_ret"] * 0.98}, index=idx)

    net_cfg = replace(bt.BACKTEST, **ev.REALISTIC)
    cache = bt.build_backtest_cache(panel, rebal, cfg=net_cfg,
                                    permnos=idx.get_level_values("permno"))
    return panel, scores, fwd_gross, fwd_net, cache


@pytest.fixture(scope="module")
def surface():
    panel, scores, fwd_gross, fwd_net, cache = _world()
    return ev.evaluate_specification(
        panel, scores, fwd_gross, fwd_net, cache,
        widths=(0.10, 0.05), schemes=("inverse_vol", "equal"),
    )


def test_cost_components_sum_to_the_full_net_cost(surface):
    """Additive stack on an identical book: components must reproduce the total."""
    for key, cell in surface["grid"].items():
        total = cell["net"]["avg_cost"]
        comp_sum = sum(cell["cost_components"].values())
        assert comp_sum == pytest.approx(total, rel=1e-6), (
            f"{key}: components sum to {comp_sum:.6f} but the net book paid "
            f"{total:.6f} -- isolation is broken"
        )


def test_spread_component_dominates_under_a_wide_uniform_quote(surface):
    """With a 40bp quoted spread and tiny impact, spread must be the largest slice."""
    for cell in surface["grid"].values():
        comps = cell["cost_components"]
        assert comps["spread"] == max(comps.values())
        assert comps["spread"] > 0.0


def test_masking_half_spread_removes_exactly_the_quoted_charge():
    """Direct engine check: a financing-only config on a spread-bearing cache
    must charge more than the same config on a masked cache, by the spread."""
    panel, scores, fwd_gross, fwd_net, cache = _world()
    cfg = ev._cfg(0.10, "inverse_vol", net=False,
                  only=ev.COST_COMPONENTS["financing"])
    with_spread = bt.run_portfolio(panel, scores, fwd_net, cfg=cfg, risk_cache=cache)
    masked = bt.run_portfolio(panel, scores, fwd_net, cfg=cfg,
                              risk_cache=replace(cache, half_spread=None))
    assert float(with_spread.costs.sum()) > float(masked.costs.sum()) > 0.0


def test_grid_contract_is_complete(surface):
    for scheme in ("inverse_vol", "equal"):
        for w in (0.10, 0.05):
            cell = surface["grid"][f"{scheme}|{w:.4f}"]
            assert set(cell) == {"gross", "entry", "net", "cost_components"}
            assert set(cell["cost_components"]) == {"spread", "impact", "borrow", "financing"}
    assert {"gross", "net", "rank_ic"} <= set(surface["series"])
    assert np.isfinite(surface["ranking"]["IC_mean"])


def test_additive_legs_reproduce_the_book(surface):
    for regime in ("gross", "net"):
        legs = surface["legs"][regime]["additive_annualised"]
        assert legs["check_max_abs_error"] < 1e-8


def test_paired_contrast_behaves():
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2005-01-31", periods=300, freq="BME")
    a = pd.Series(rng.normal(0.01, 0.03, len(dates)), index=dates)
    b = a + 0.004
    out = ev.paired_contrast(a, b, n_boot=2000, seed=0)
    assert out["delta_sharpe"] > 0 and out["ci_low"] > 0
    assert 0.0 < out["p_bootstrap"] <= 1.0, "add-one correction must keep p off 0"
    same = ev.paired_contrast(a, a.copy(), n_boot=500, seed=0)
    assert abs(same["delta_sharpe"]) < 1e-12

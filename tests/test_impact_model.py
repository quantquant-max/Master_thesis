"""Unit tests for the volatility-scaled square-root impact law in src/backtest.py.

The law charges, per traded dollar, Y * sigma_daily * sqrt($traded / ADV). The
tests pin the three properties that make it the empirically supported form:
linearity in the name's own volatility, square-root scaling in participation
(via AUM), and costly -- not free -- data gaps.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import backtest as bt
from src import evaluation as ev


def _cfg(**over):
    base = dict(
        apply_tx_costs=True, tx_cost_bps=0.0,
        impact_coef_sigma=0.0, borrow_cost_bps_yr=0.0, hard_to_borrow_bps_yr=0.0,
        financing_spread_bps_yr=0.0,
    )
    base.update(over)
    return replace(bt.BACKTEST, **base)


def _impact(delta_w, adv, sigma_an, *, aum, y=0.5):
    cfg = _cfg(impact_coef_sigma=y)
    return bt._execution_costs(
        delta_w, None, None, adv, cfg, aum=aum, sigma_tau=sigma_an,
    )


def test_impact_is_linear_in_the_names_own_volatility():
    """Same trade, same ADV, twice the vol -> twice the impact."""
    idx = pd.Index([1, 2], name="permno")
    delta_w = pd.Series([0.02, 0.02], index=idx)
    adv = pd.Series([5e6, 5e6], index=idx)
    lo = _impact(delta_w.iloc[:1], adv, pd.Series([0.16], index=idx[:1]), aum=1e6)
    hi = _impact(delta_w.iloc[1:], adv, pd.Series([0.32], index=idx[1:]), aum=1e6)
    assert hi == pytest.approx(2.0 * lo, rel=1e-9)
    assert lo > 0


def test_impact_scales_as_sqrt_of_aum():
    """Doubling AUM at fixed weights multiplies participation by 2, cost by sqrt(2)."""
    idx = pd.Index([1], name="permno")
    delta_w = pd.Series([0.02], index=idx)
    adv = pd.Series([5e6], index=idx)
    sig = pd.Series([0.25], index=idx)
    c1 = _impact(delta_w, adv, sig, aum=1e6)
    c2 = _impact(delta_w, adv, sig, aum=2e6)
    assert c2 == pytest.approx(np.sqrt(2.0) * c1, rel=1e-9)


def test_impact_matches_the_closed_form():
    idx = pd.Index([1], name="permno")
    traded, aum, adv_d, sig_an, y = 0.02, 1e6, 4e6, 0.32, 0.5
    got = _impact(pd.Series([traded], index=idx), pd.Series([adv_d], index=idx),
                  pd.Series([sig_an], index=idx), aum=aum, y=y)
    want = traded * y * (sig_an / np.sqrt(252.0)) * np.sqrt(traded * aum / adv_d)
    assert got == pytest.approx(want, rel=1e-12)


def test_missing_sigma_fills_with_the_cross_section_median_not_zero():
    idx = pd.Index([1, 2], name="permno")
    delta_w = pd.Series([0.02, 0.02], index=idx)
    adv = pd.Series([5e6, 5e6], index=idx)
    sig = pd.Series([0.30, np.nan], index=idx)
    both = _impact(delta_w, adv, sig, aum=1e6)
    known_only = _impact(delta_w.iloc[:1], adv, sig.iloc[:1], aum=1e6)
    # The NaN name is charged at the median (= the known name's sigma), so the
    # two names cost the same and the total is exactly twice the known charge.
    assert both == pytest.approx(2.0 * known_only, rel=1e-9)


def test_zero_coefficient_charges_nothing():
    idx = pd.Index([1], name="permno")
    got = _impact(pd.Series([0.05], index=idx), pd.Series([5e6], index=idx),
                  pd.Series([0.4], index=idx), aum=1e6, y=0.0)
    assert got == 0.0


def test_missing_adv_is_charged_at_the_cross_section_median_not_free():
    """A data gap must not be cheaper than a measured name."""
    idx = pd.Index([1, 2], name="permno")
    delta_w = pd.Series([0.02, 0.02], index=idx)
    adv = pd.Series([5e6, np.nan], index=idx)
    sig = pd.Series([0.30, 0.30], index=idx)
    both = _impact(delta_w, adv, sig, aum=1e6)
    known_only = _impact(delta_w.iloc[:1], adv.iloc[:1], sig.iloc[:1], aum=1e6)
    assert both == pytest.approx(2.0 * known_only, rel=1e-9)


def test_component_isolation_stays_in_sync_with_the_realistic_stack():
    """Every parameter a component arms must equal the full-stack value, so the
    decomposition keeps summing to the total when REALISTIC is recalibrated."""
    for name, only in ev.COST_COMPONENTS.items():
        for key, val in only.items():
            assert ev.REALISTIC.get(key) == val, (
                f"component {name!r} sets {key}={val} but REALISTIC has "
                f"{ev.REALISTIC.get(key)} -- the bridge would stop reconciling"
            )

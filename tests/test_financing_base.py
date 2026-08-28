"""The financing spread keys on the DEBIT BALANCE, not on gross notional.

A long/short book at gross G against one unit of equity holds G/2 a side. It
buys G/2 with one unit of its own money and G/2 - 1 of borrowed cash, so the
margin loan is G/2 - 1. The short side is not funded by that loan: selling short
releases cash, the proceeds are pledged to the stock lender, and what the short
book costs is the lender's fee -- which the stock-loan component already charges
on exactly that notional. Charging the funding spread on the short notional as
well prices the same notional twice.

The defect this pins was a `w.abs().sum()` where the manuscript's eq:financing
specifies `sum_{i: w_i > 0} w_i`. At the shipped G = 4 that is 3 units against
1, so the book paid 300 bp a year where the documented model charges 100, and
every net figure in the study was understated by 200 bp a year.

The decisive test is not the level at one G. It is the SHAPE: the charge must be
affine in the long market value and flat in the short one.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import backtest as bt

N_NAMES = 40
SPREAD_BPS = 100.0
PPY = 12


def _panel(seed: int = 0, n_days: int = 90) -> pd.DataFrame:
    """Quote-free daily panel: with no bid/ask and a zero commission the only
    cost that can fire is the one under test."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    frames = []
    for p in range(1, N_NAMES + 1):
        rets = rng.normal(0.0, 0.015, len(dates))
        rets[0] = 0.0
        px = (50.0 + p) * np.cumprod(1.0 + rets)
        frames.append(pd.DataFrame({
            "date": dates, "permno": p, "price": px, "adj_price": px,
            "open": px, "adj_open": px, "ret": rets, "dollar_vol": 5e7,
            "sector": "InfoTech" if p % 2 else "Financials",
            "bid": np.nan, "ask": np.nan,
        }))
    return pd.concat(frames, ignore_index=True)


def _world(gross: float, seed: int = 0):
    panel = _panel(seed)
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    rebal = pd.DatetimeIndex([dates[45], dates[65]])
    idx = pd.MultiIndex.from_product([rebal, range(1, N_NAMES + 1)],
                                     names=["rebalance_date", "permno"])
    rng = np.random.default_rng(seed + 1)
    scores = pd.Series(rng.normal(size=len(idx)), index=idx, name="score")
    fwd = pd.DataFrame({"fwd_ret": rng.normal(0.0, 0.05, len(idx))}, index=idx)
    cfg = replace(
        bt.BACKTEST,
        apply_tx_costs=True, tx_cost_bps=0.0,
        impact_coef_sigma=0.0, borrow_cost_bps_yr=0.0, hard_to_borrow_bps_yr=0.0,
        financing_spread_bps_yr=SPREAD_BPS, gross_leverage_cap=float(gross),
        long_pct=0.10, short_pct=0.10, weight_scheme="inverse_vol",
    )
    cache = bt.build_backtest_cache(panel, rebal, cfg=cfg,
                                    permnos=idx.get_level_values("permno"))
    res = bt.run_portfolio(panel, scores, fwd, cfg=cfg, risk_cache=cache)
    return res, cfg


def _annual_financing(gross: float) -> float:
    res, _ = _world(gross)
    assert len(res.costs), "backtest produced no periods"
    return float(res.costs.mean()) * PPY


def _expected(gross: float) -> float:
    """eq:financing: the spread on max(0, long market value - 1)."""
    return (SPREAD_BPS / 1e4) * max(0.0, gross / 2.0 - 1.0)


@pytest.mark.parametrize("gross", [2.0, 3.0, 4.0, 6.0])
def test_charge_is_the_spread_on_the_debit_balance(gross):
    got = _annual_financing(gross)
    assert got == pytest.approx(_expected(gross), abs=1e-9), (
        f"at G={gross} the book paid {got*1e4:.1f} bp a year; eq:financing "
        f"specifies {_expected(gross)*1e4:.1f} bp on a debit balance of "
        f"{max(0.0, gross/2 - 1):.2f}"
    )


def test_the_short_book_is_not_funded_by_the_margin_loan():
    """The defect, stated directly: gross - 1 would be three units at G = 4."""
    got = _annual_financing(4.0)
    on_gross = (SPREAD_BPS / 1e4) * (4.0 - 1.0)
    assert got != pytest.approx(on_gross, abs=1e-9), (
        "financing is being charged on gross notional; the short proceeds are "
        "pledged collateral, not borrowed cash, and the stock-loan component "
        "already charges them"
    )
    assert got == pytest.approx(on_gross / 3.0, abs=1e-9)


def test_a_book_that_borrows_nothing_pays_nothing():
    """At G = 2 the long side is exactly one unit of equity: no margin loan."""
    assert _annual_financing(2.0) == pytest.approx(0.0, abs=1e-12)


def test_the_charge_is_affine_in_the_long_market_value():
    """Doubling the debit balance must exactly double the charge."""
    at4, at6 = _annual_financing(4.0), _annual_financing(6.0)
    assert at6 == pytest.approx(2.0 * at4, rel=1e-9), (
        "the charge is not affine in the debit balance, so it is not keying on it"
    )


def test_the_source_does_not_key_financing_on_absolute_weights():
    """Structural guard against the defect returning under a different name."""
    import inspect
    src = inspect.getsource(bt.run_portfolio)
    block = src[src.index("Financing spread"):]
    block = block[:block.index("pnls[tau]")]
    assert "w.abs()" not in block, (
        "financing block references absolute weights; it must key on the long "
        "market value, sum_{i: w_i > 0} w_i"
    )
    assert "w[w > 0]" in block

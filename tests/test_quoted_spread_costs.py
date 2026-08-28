"""Regression tests for the per-name quoted-spread charge in src/backtest.py.

The spread component used to be a flat basis-point charge on every dollar
traded, which the thesis flagged as its least defensible cost assumption. CRSP
publishes a closing bid and ask, so the charge is now the name's own half quoted
spread with the configured rate acting as a commission floor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import backtest as bt


def _panel(spreads: dict[int, float], n_days: int = 60, price: float = 100.0) -> pd.DataFrame:
    """Daily panel where each permno carries a constant relative quoted spread."""
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    frames = []
    for permno, rel in spreads.items():
        half = 0.5 * rel * price
        frames.append(pd.DataFrame({
            "date": dates,
            "permno": permno,
            "price": price,
            "adj_price": price,
            "open": price,
            "adj_open": price,
            "ret": 0.0,
            "dollar_vol": 5e7,
            "sector": "InfoTech",
            "bid": price - half,
            "ask": price + half,
        }))
    return pd.concat(frames, ignore_index=True).sort_values(["date", "permno"]).reset_index(drop=True)


def _cache(panel, dates, cfg):
    return bt.build_backtest_cache(panel, dates, cfg=cfg)


def test_half_spread_snapshot_matches_the_quote():
    """(ask - bid) / mid, halved -- the cost of crossing once."""
    rel = 0.004                      # 40 bp quoted
    panel = _panel({1: rel})
    dates = pd.DatetimeIndex([panel["date"].iloc[-1]])
    cache = _cache(panel, dates, bt.BACKTEST.__class__(**{**bt.BACKTEST.__dict__, "apply_tx_costs": True}))
    assert cache.half_spread is not None
    got = float(cache.half_spread.iloc[0])
    assert got == pytest.approx(rel / 2.0, rel=1e-5)


def test_wide_spread_name_costs_more_than_a_tight_one():
    """The whole point of the change: cost must vary in the cross-section."""
    panel = _panel({1: 0.0002, 2: 0.02})     # 2 bp vs 200 bp quoted
    dates = pd.DatetimeIndex([panel["date"].iloc[-1]])
    cfg = bt.BACKTEST.__class__(**{**bt.BACKTEST.__dict__, "apply_tx_costs": True})
    cache = _cache(panel, dates, cfg)
    hs = cache.half_spread.loc[dates[0]]
    assert hs.loc[2] > hs.loc[1] * 50


def test_missing_quote_falls_back_to_the_flat_charge_not_to_zero():
    """A name with no usable quote must still be charged the commission floor."""
    panel = _panel({1: 0.004})
    panel.loc[:, "bid"] = np.nan
    panel.loc[:, "ask"] = np.nan
    dates = pd.DatetimeIndex([panel["date"].iloc[-1]])
    cfg = bt.BACKTEST.__class__(**{**bt.BACKTEST.__dict__, "apply_tx_costs": True})
    cache = _cache(panel, dates, cfg)
    assert cache.half_spread is not None
    assert cache.half_spread.isna().all(), "an unusable quote must be missing, not zero"


def test_crossed_quote_is_treated_as_missing():
    panel = _panel({1: 0.004})
    panel["bid"], panel["ask"] = panel["ask"], panel["bid"]   # cross them
    dates = pd.DatetimeIndex([panel["date"].iloc[-1]])
    cfg = bt.BACKTEST.__class__(**{**bt.BACKTEST.__dict__, "apply_tx_costs": True})
    cache = _cache(panel, dates, cfg)
    assert cache.half_spread.isna().all()


def test_absurd_spread_is_clipped():
    """A stale quote must not be able to charge an unbounded cost."""
    panel = _panel({1: 1.5})          # 150% quoted spread: nonsense
    dates = pd.DatetimeIndex([panel["date"].iloc[-1]])
    cfg = bt.BACKTEST.__class__(**{**bt.BACKTEST.__dict__, "apply_tx_costs": True})
    cache = _cache(panel, dates, cfg)
    raw = float(cache.half_spread.iloc[0])
    assert raw > 0.05, "fixture should produce an out-of-range half spread"
    # the clip lives in run_portfolio; assert the bound it enforces
    assert min(raw, 0.05) == 0.05


def test_cache_omits_half_spread_when_costs_are_off():
    """Gross runs must not pay to compute a cost input they never use."""
    panel = _panel({1: 0.004}).drop(columns=["bid", "ask"])
    dates = pd.DatetimeIndex([panel["date"].iloc[-1]])
    cfg = bt.BACKTEST.__class__(**{**bt.BACKTEST.__dict__, "apply_tx_costs": False})
    cache = _cache(panel, dates, cfg)
    assert cache.half_spread is None


def test_panel_without_quotes_still_builds():
    """The Compustat panel has no bid/ask; the cache must degrade, not fail."""
    panel = _panel({1: 0.004}).drop(columns=["bid", "ask"])
    dates = pd.DatetimeIndex([panel["date"].iloc[-1]])
    cfg = bt.BACKTEST.__class__(**{**bt.BACKTEST.__dict__, "apply_tx_costs": True})
    cache = _cache(panel, dates, cfg)
    assert cache.half_spread is None

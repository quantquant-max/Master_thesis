"""Standalone leg diagnostics are reported on the excess basis; the book is not.

`sum_i w_i (r_i - rf) = sum_i w_i r_i - rf * sum_i w_i`, so the risk-free
correction is proportional to NET investment. The dollar-neutral book has none
and needs no correction -- which is why every headline figure in the study is
untouched by this. A standalone leg is one-sided: `run_leg` renormalises the
surviving side to the full gross cap, so the long leg gives up G * rf (equity
forgone plus borrowed cash) and the short leg is credited G * rf (its proceeds
sit in cash).

Before this was wired, `tab:legs` printed the uncorrected figures while the
manuscript quoted the corrected ones, and the two disagreed by about 0.09 of
Sharpe -- enough to move the long-leg comparison that Chapter 6 rests on.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import backtest as bt
from src import evaluation as ev
from src import factor_regression as fr
from src import metrics as mt

N_NAMES = 60
RF_PER_PERIOD = 0.002          # 2.4%/yr, constant, so the algebra is checkable


def _world(seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=120)
    frames = []
    for p in range(1, N_NAMES + 1):
        rets = rng.normal(0.0, 0.015, len(dates))
        rets[0] = 0.0
        px = (50.0 + p) * np.cumprod(1.0 + rets)
        frames.append(pd.DataFrame({
            "date": dates, "permno": p, "price": px, "adj_price": px,
            "open": px, "adj_open": px, "ret": rets, "dollar_vol": 5e7,
            "sector": "InfoTech" if p % 2 else "Financials",
            "bid": px * 0.998, "ask": px * 1.002,
        }))
    panel = pd.concat(frames, ignore_index=True)
    rebal = pd.DatetimeIndex([dates[40], dates[60], dates[80], dates[100]])
    idx = pd.MultiIndex.from_product([rebal, range(1, N_NAMES + 1)],
                                     names=["rebalance_date", "permno"])
    scores = pd.Series(rng.normal(size=len(idx)), index=idx, name="score")
    fwd_gross = pd.DataFrame({"fwd_ret": rng.normal(0.0, 0.05, len(idx))}, index=idx)
    fwd_net = pd.DataFrame({"fwd_ret": fwd_gross["fwd_ret"] * 0.98}, index=idx)
    net_cfg = replace(bt.BACKTEST, **ev.REALISTIC)
    cache = bt.build_backtest_cache(panel, rebal, cfg=net_cfg,
                                    permnos=idx.get_level_values("permno"))
    return panel, scores, fwd_gross, fwd_net, cache, rebal


@pytest.fixture(scope="module")
def surface_and_rate(request):
    """Evaluate with a KNOWN constant risk-free series patched in."""
    panel, scores, fwd_gross, fwd_net, cache, rebal = _world()
    mp = pytest.MonkeyPatch()

    def _fake_rf(stamps, grid=None, use_cache=True):
        return pd.Series(RF_PER_PERIOD, index=pd.DatetimeIndex(stamps))

    mp.setattr(fr, "risk_free_by_rebalance", _fake_rf)
    request.addfinalizer(mp.undo)
    surface = ev.evaluate_specification(
        panel, scores, fwd_gross, fwd_net, cache,
        widths=(0.10,), schemes=("inverse_vol",),
    )
    return surface


def _gross_cap() -> float:
    return float(bt.BACKTEST.gross_leverage_cap)


@pytest.mark.parametrize("regime", ["gross", "net"])
@pytest.mark.parametrize("side,sign", [("long", +1.0), ("short", -1.0)])
def test_standalone_leg_is_reported_on_the_excess_basis(surface_and_rate, regime, side, sign):
    surface = surface_and_rate
    raw = surface["series"][f"leg_{side}|{regime}"]
    reported = surface["legs"][regime][f"{side}_standalone"]
    expected = mt.perf_summary(raw - sign * _gross_cap() * RF_PER_PERIOD)
    assert reported["Sharpe"] == pytest.approx(expected["Sharpe"], rel=1e-9), (
        f"{side} leg, {regime}: reported Sharpe {reported['Sharpe']:.4f} is not the "
        f"excess-basis figure {expected['Sharpe']:.4f}"
    )


def test_the_stored_series_stays_raw(surface_and_rate):
    """Only the reported summary moves. The series feeds the equity figures and
    the leg correlation, both of which want the book's own realised return."""
    surface = surface_and_rate
    raw = surface["series"]["leg_long|gross"]
    reported = surface["legs"]["gross"]["long_standalone"]
    assert mt.perf_summary(raw)["Sharpe"] != pytest.approx(reported["Sharpe"], rel=1e-6)


def test_the_long_leg_gives_up_the_rate_and_the_short_leg_is_credited(surface_and_rate):
    """Signs, stated as a behaviour rather than as an implementation detail."""
    surface = surface_and_rate
    for regime in ("gross", "net"):
        for side, worse in (("long", True), ("short", False)):
            raw_mu = float(surface["series"][f"leg_{side}|{regime}"].mean())
            rep_mu = float(surface["legs"][regime][f"{side}_standalone"]["E[Returns]"])
            uncorrected = raw_mu * 12.0
            if worse:
                assert rep_mu < uncorrected, "the long leg must give up the risk-free rate"
            else:
                assert rep_mu > uncorrected, "the short leg is a net lender and is credited"


def test_the_dollar_neutral_book_is_never_corrected(surface_and_rate):
    """The headline endpoint must not move: net investment is zero."""
    surface = surface_and_rate
    combined = surface["legs"]["gross"]["combined"]
    book = surface["series"]["gross"]
    assert combined["raw_Sharpe"] == pytest.approx(
        mt.perf_summary(book)["Sharpe"], rel=1e-9), (
        "the combined book has been shifted by a risk-free term; a dollar-neutral "
        "book has zero net investment and its raw return is already excess"
    )


def test_the_surface_records_which_basis_it_used(surface_and_rate):
    """So a shipped artefact can be checked rather than trusted."""
    for regime in ("gross", "net"):
        assert surface_and_rate["legs"][regime]["excess_basis"] is True


def test_partial_coverage_falls_back_rather_than_mixing_two_conventions(monkeypatch, caplog):
    """Correcting some periods and not others would put two conventions inside
    one Sharpe ratio; dropping the uncovered ones would shorten the sample."""
    panel, scores, fwd_gross, fwd_net, cache, rebal = _world(seed=5)

    def _short_rf(stamps, grid=None, use_cache=True):
        idx = pd.DatetimeIndex(stamps)
        s = pd.Series(RF_PER_PERIOD, index=idx)
        s.iloc[-1] = np.nan                      # last window not covered
        return s.dropna()

    monkeypatch.setattr(fr, "risk_free_by_rebalance", _short_rf)
    with caplog.at_level("WARNING"):
        surface = ev.evaluate_specification(
            panel, scores, fwd_gross, fwd_net, cache,
            widths=(0.10,), schemes=("inverse_vol",),
        )
    raw = surface["series"]["leg_long|gross"]
    reported = surface["legs"]["gross"]["long_standalone"]
    assert reported["Sharpe"] == pytest.approx(mt.perf_summary(raw)["Sharpe"], rel=1e-9)
    assert surface["legs"]["gross"]["excess_basis"] is False
    assert any("covers" in r.message for r in caplog.records)


def test_absent_ken_french_cache_degrades_loudly_not_silently(monkeypatch, caplog):
    """No rate available -> uncorrected figures, and a warning that says so."""
    panel, scores, fwd_gross, fwd_net, cache, _ = _world(seed=3)
    monkeypatch.setattr(fr, "risk_free_by_rebalance", lambda *a, **k: None)
    with caplog.at_level("WARNING"):
        surface = ev.evaluate_specification(
            panel, scores, fwd_gross, fwd_net, cache,
            widths=(0.10,), schemes=("inverse_vol",),
        )
    raw = surface["series"]["leg_long|gross"]
    reported = surface["legs"]["gross"]["long_standalone"]
    assert reported["Sharpe"] == pytest.approx(mt.perf_summary(raw)["Sharpe"], rel=1e-9)
    assert any("Ken French" in r.message for r in caplog.records)

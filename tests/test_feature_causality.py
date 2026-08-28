"""Look-ahead canary for the feature surface.

The single most important property of `build_features`: a feature stamped at
rebalance date tau may depend only on data dated <= tau. The canary mutates
panel rows strictly AFTER tau and asserts the surface at tau is bit-identical;
the sensitivity control mutates a row BEFORE tau and asserts the surface moves,
proving the test has teeth.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import features as feats_mod
from test_mean_reversion_features import _mean_reversion_panel


@pytest.fixture()
def world(monkeypatch, tmp_path):
    # Long enough for a dozen monthly rebalances on top of the 252-day windows,
    # so the multi-date blocks -- calendar-aligned deltas, industry centring,
    # the per-date median fill -- are actually exercised by the canary.
    dates = pd.bdate_range("2018-01-01", periods=620)
    panel, market = _mean_reversion_panel(dates, n_assets=8)
    ff3_path = tmp_path / "ff5_daily.csv"
    lines = ["header", ",Mkt-RF,SMB,HML,RMW,CMA,RF"]
    for date, mkt in zip(dates, market):
        lines.append(f"{date:%Y%m%d},{mkt * 100:.6f},0,0,0,0,0")
    ff3_path.write_text("\n".join(lines), encoding="utf-8")
    mom_path = tmp_path / "mom_daily.csv"
    mom_path.write_text("\n".join(["header", ",Mom"] + [f"{d:%Y%m%d},0" for d in dates]),
                        encoding="utf-8")

    cfg = replace(
        feats_mod.FCFG,
        # Two horizons and several MACD lags so the horizon spreads and the
        # one-month accelerations exist; those are delta columns, and the old
        # fixture could not build any.
        return_horizons=(63, 126),
        short_return_horizons=(),
        vol_span=20,
        macd_pairs=((8, 24),),
        macd_lags=(0, 21, 63),
        momentum_feature_type="ff3_residual",
        residual_momentum_lookback_days=100,
        residual_momentum_min_obs=50,
        enable_mean_reversion_features=True,
        mean_reversion_residual_windows=(5, 21),
        mean_reversion_residual_beta_lookback_days=100,
        mean_reversion_residual_beta_min_obs=50,
        mean_reversion_include_path_features=True,
        mean_reversion_include_overnight_intraday=True,
        mean_reversion_include_trend_anchors=True,
        enable_max_feature=True,
        enable_sigma_feature=True,
        enable_kaufman_er_feature=True,
        enable_risk_style_features=True,
        risk_feature_windows=(63,),
        enable_size_liquidity_features=True,
        enable_seasonality_features=True,
        enable_fundamental_features=True,
        enable_dynamic_delta_features=True,
        enable_aux_fundamental_features=False,
        enable_aux_analyst_features=False,
        include_sector_onehot=False,
        no_gauss_features=(),
        # The sweep configs drop six auxiliary characteristics; this synthetic
        # panel builds none of them, and an unmatched drop name raises by
        # design, so the drop list must be empty here.
        drop_features=(),
        output_rank_modes=("gaussian",),
        model_feature_mode="gaussian",
        winsor_lo=0.0,
        winsor_hi=1.0,
    )
    monkeypatch.setattr(feats_mod, "FCFG", cfg)
    monkeypatch.setattr(feats_mod, "FF_FACTORS_DAILY_FILE", ff3_path)
    monkeypatch.setattr(feats_mod, "FF_MOMENTUM_DAILY_FILE", mom_path)
    feats_mod.load_factors_daily.cache_clear()

    # A dozen monthly rebalances, the last of which is the date under test.
    month_ends = pd.DatetimeIndex(
        [d for d in pd.date_range(dates.min(), dates.max(), freq="BME") if d in set(dates)]
    )
    rb_dates = month_ends[-12:]
    tau = rb_dates[-1]
    names = pd.Index(sorted(panel["permno"].unique()))
    selectable = {d: names for d in rb_dates}
    return panel, dates, tau, selectable, rb_dates


def _build(panel, rb_dates, selectable):
    out = feats_mod.build_features(panel, pd.DatetimeIndex(rb_dates), selectable)
    out.attrs = {}
    return out.reindex(sorted(out.columns), axis=1)


# Numeric panel columns the feature surface actually reads. The old canary
# poisoned six columns; the intraday range, the share counts and the
# capitalisation went untested, so `close_location_21`, the issuance and
# turnover blocks and the size features were never covered by it.
_POISON = {
    "ret": 0.5,
    "adj_price": 3.0, "adj_open": 3.0, "adj_low": 3.0, "adj_high": 3.0,
    "dollar_vol": 10.0, "cshtrd": 10.0, "cshoc": 7.0, "mcap": 3.0,
}

# Poisoned as well, but NOT asserted to move the surface: with `adj_price` and
# `adj_open` present the build never reads the raw columns (features.py selects
# the total-return series and falls back to `price`/`open` only if the adjusted
# ones are missing). They stay in the forward-poison set so the fallback path is
# covered, but claiming they prove anything about causality would be false --
# which is what `test_each_poisoned_column_is_one_the_surface_actually_reads`
# exists to prevent, and what it caught here.
_POISON_UNREAD = {"price": 3.0, "open": 3.0}


def _poison(frame: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    out = frame.copy()
    for col, factor in {**_POISON, **_POISON_UNREAD}.items():
        if col not in out.columns:
            continue
        if col == "ret":
            out.loc[mask, col] = factor
        else:
            out.loc[mask, col] = out.loc[mask, col] * factor
    return out


def test_the_canary_covers_the_multi_date_blocks(world):
    """Guard against a vacuous canary: the delta columns must actually exist."""
    panel, dates, tau, selectable, rb_dates = world
    surface = _build(panel, rb_dates, selectable)
    assert len(rb_dates) >= 12, "the delta block needs a multi-date grid"
    cols = [c for c in surface.columns
            if "spread" in c or "accel" in c or "_chg_" in c or "transition" in c]
    assert cols, ("the fixture builds no calendar-aligned difference columns, so "
                  "the canary cannot see that block")


def test_future_data_cannot_reach_features_at_tau(world):
    panel, dates, tau, selectable, rb_dates = world
    baseline = _build(panel, rb_dates, selectable)

    future = panel["date"] > tau
    assert future.any(), "fixture must contain rows after tau"
    mutated = _build(_poison(panel, future), rb_dates, selectable)
    pd.testing.assert_frame_equal(baseline, mutated)


def test_future_data_cannot_reach_an_earlier_rebalance_either(world):
    """The multi-date path: poisoning after an EARLY tau must not move that row.

    A cross-date leak -- a delta built on the wrong axis, a fill or a centring
    that pools dates -- shows up here and is invisible to a single-tau canary.
    """
    panel, dates, tau, selectable, rb_dates = world
    baseline = _build(panel, rb_dates, selectable)

    early = rb_dates[3]
    mutated = _build(_poison(panel, panel["date"] > early), rb_dates, selectable)
    pd.testing.assert_frame_equal(
        baseline.loc[baseline.index.get_level_values("rebalance_date") <= early],
        mutated.loc[mutated.index.get_level_values("rebalance_date") <= early],
    )


def test_past_data_does_reach_features_at_tau(world):
    """Sensitivity control: without this, an inert canary passes vacuously."""
    panel, dates, tau, selectable, rb_dates = world
    baseline = _build(panel, rb_dates, selectable)

    past_day = dates[dates < tau][-10]
    poisoned = panel.copy()
    mask = poisoned["date"] == past_day
    assert mask.any()
    poisoned.loc[mask, "ret"] = 0.5

    mutated = _build(poisoned, rb_dates, selectable)
    assert not baseline.equals(mutated), "mutating pre-tau data must move the surface"


@pytest.mark.parametrize("col", sorted(_POISON))
def test_each_poisoned_column_is_one_the_surface_actually_reads(world, col):
    """Every column in the poison set must move the surface when altered BEFORE
    tau. A column the build ignores would make its own canary vacuous."""
    panel, dates, tau, selectable, rb_dates = world
    if col not in panel.columns:
        pytest.skip(f"{col} absent from the fixture panel")
    baseline = _build(panel, rb_dates, selectable)

    past = panel["date"] < tau
    poisoned = panel.copy()
    if col == "ret":
        poisoned.loc[past, col] = 0.25
    else:
        poisoned.loc[past, col] = poisoned.loc[past, col] * 2.5
    mutated = _build(poisoned, rb_dates, selectable)
    assert not baseline.equals(mutated), (
        f"poisoning {col} before tau changed nothing; the surface never reads it "
        "and its presence in the canary proves nothing")

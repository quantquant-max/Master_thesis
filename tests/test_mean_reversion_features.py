from dataclasses import replace

import numpy as np
import pandas as pd

from src import features as feats_mod


def _mean_reversion_panel(dates: pd.DatetimeIndex, n_assets: int = 6) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(42)
    market = rng.normal(0.0002, 0.01, size=len(dates))
    rows = []
    for asset_idx in range(n_assets):
        permno = 1000 + asset_idx
        beta = 0.8 + 0.08 * asset_idx
        residual = (
            0.008 * np.sin(np.arange(len(dates)) / (4.0 + asset_idx))
            + rng.normal(0.0, 0.006 + asset_idx * 0.0005, size=len(dates))
        )
        rets = beta * market + residual
        prices = 50.0 * np.cumprod(1.0 + rets)
        prev_close = np.r_[prices[0] / (1.0 + rets[0]), prices[:-1]]
        overnight = 0.25 * rets
        opens = prev_close * (1.0 + overnight)
        shares = 50_000_000.0 + asset_idx * 1_000_000.0
        volume_base = 400_000.0 + asset_idx * 60_000.0
        volume = volume_base * (1.0 + 0.25 * np.sin(np.arange(len(dates)) / 7.0 + asset_idx))

        for date, price, open_price, ret, cshtrd in zip(dates, prices, opens, rets, volume):
            rows.append({
                "date": date,
                "permno": permno,
                "price": float(price),
                "open": float(open_price),
                "adj_price": float(price),
                "adj_open": float(open_price),
                "adj_low": float(min(price, open_price) * 0.995),
                "adj_high": float(max(price, open_price) * 1.005),
                "open_imputed": False,
                "ret": float(ret),
                "mcap": float(price * shares),
                "dollar_vol": float(price * cshtrd),
                "cshoc": float(shares),
                "cshtrd": float(cshtrd),
                "del_flg": False,
                "del_reason": np.nan,
                "siccd": 7370,
                "sector": "BusEq",
                "industry_code": 4510 + asset_idx % 2,
            })
    return pd.DataFrame(rows), market


def test_mean_reversion_expert_features_are_available_and_finite(monkeypatch, tmp_path):
    dates = pd.bdate_range("2020-01-01", periods=180)
    panel, market = _mean_reversion_panel(dates)
    ff3_path = tmp_path / "ff5_daily.csv"
    ff3_lines = ["header", ",Mkt-RF,SMB,HML,RMW,CMA,RF"]
    for date, mkt in zip(dates, market):
        ff3_lines.append(f"{date:%Y%m%d},{mkt * 100:.6f},0,0,0,0,0")
    ff3_path.write_text("\n".join(ff3_lines), encoding="utf-8")
    mom_path = tmp_path / "mom_daily.csv"
    mom_path.write_text("\n".join(["header", ",Mom"] + [f"{d:%Y%m%d},0" for d in dates]),
                        encoding="utf-8")

    cfg = replace(
        feats_mod.FCFG,
        return_horizons=(63,),
        short_return_horizons=(),
        vol_span=20,
        macd_pairs=(),
        macd_lags=(),
        momentum_feature_type="raw",
        enable_mean_reversion_features=True,
        mean_reversion_residual_windows=(5, 10, 21),
        mean_reversion_residual_beta_lookback_days=60,
        mean_reversion_residual_beta_min_obs=30,
        mean_reversion_include_path_features=True,
        mean_reversion_include_overnight_intraday=True,
        mean_reversion_include_trend_anchors=True,
        enable_max_feature=False,
        enable_sigma_feature=True,
        enable_kaufman_er_feature=False,
        enable_risk_style_features=True,
        risk_feature_windows=(63,),
        enable_size_liquidity_features=True,
        enable_seasonality_features=False,
        enable_fundamental_features=False,
        enable_aux_fundamental_features=False,
        enable_aux_analyst_features=False,
        include_sector_onehot=False,
        no_gauss_features=(),
        # The sweep configs drop six auxiliary characteristics; this synthetic
        # panel builds none of them, and an unmatched drop name raises by
        # design, so the drop list must be empty here.
        drop_features=(),
        # The gaussian rank frame is no longer built unconditionally; request
        # it explicitly since this test asserts the g_ columns.
        output_rank_modes=("gaussian",),
        model_feature_mode="gaussian",
    )
    monkeypatch.setattr(feats_mod, "FCFG", cfg)
    monkeypatch.setattr(feats_mod, "FF_FACTORS_DAILY_FILE", ff3_path)
    monkeypatch.setattr(feats_mod, "FF_MOMENTUM_DAILY_FILE", mom_path)
    feats_mod.load_factors_daily.cache_clear()

    tau = dates[-1]
    selectable = {tau: pd.Index(sorted(panel["permno"].unique()))}
    features = feats_mod.build_features(panel, pd.DatetimeIndex([tau]), selectable)

    expected = {
        "resid_cum_5",
        "resid_cum_10",
        "resid_cum_21",
        "resid_z_5_60",
        "resid_z_10_60",
        "resid_z_21_60",
        "resid_worst_1d_21",
        "resid_best_1d_21",
        "resid_downside_vol_21",
        "resid_autocorr1_21",
        "resid_sign_flip_rate_21",
        "log_adv20",
        "log_mcap",
        "turnover_21",
        "turnover_shock_5_63",
        "adv_shock_5_63",
        "amihud_21",
        "amihud_z_21_252",
        "close_location_21",
        "drawdown_from_21d_high",
        "bounce_from_21d_low",
        "days_since_21d_low",
        "overnight_ret_5",
        "overnight_ret_21",
        "intraday_ret_5",
        "intraday_ret_21",
        "ret_63",
        "nret_63",
        "idio_vol_63",
        "downside_beta_63",
        "ret_skew_63",
        "crash_min_63",
        "drawdown_from_63d_high",
        "dist_to_ma_200",
        "ma_50_to_200",
        "sigma_an_63",
    }

    assert not features.empty
    assert expected.issubset(features.columns)
    assert {f"g_{col}" for col in expected}.issubset(features.columns)
    assert np.isfinite(features.loc[:, sorted(expected)].to_numpy(dtype=np.float64, copy=False)).all()
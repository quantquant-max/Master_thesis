from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import labels
from src.config import BACKTEST, effective_execution_lag_days, effective_return_convention


def _panel() -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    dates = pd.bdate_range("2020-01-01", periods=40)
    rows = [
        {
            "date": date,
            "permno": 1000,
            "price": 100.0,
            "open": 100.0,
            "ret": 0.0,
            "mcap": 1e9,
            "dollar_vol": 1e7,
            "del_flg": False,
            "del_reason": np.nan,
        }
        for date in dates
    ]
    return pd.DataFrame(rows), dates


def test_gross_and_realistic_execution_policies() -> None:
    gross = replace(BACKTEST, apply_tx_costs=False, gross_execution_lag_days=0, net_execution_lag_days=1)
    net = replace(BACKTEST, apply_tx_costs=True, gross_execution_lag_days=0, net_execution_lag_days=1)
    assert effective_execution_lag_days(gross) == 0
    assert effective_execution_lag_days(net) == 1
    assert effective_return_convention(net, "close_to_close") == "open_to_close"


def test_realistic_return_excludes_signal_to_open_gap() -> None:
    panel, dates = _panel()
    rebalance = dates[10]
    panel.loc[panel["date"].eq(rebalance), "price"] = 100.0
    panel.loc[panel["date"].eq(dates[11]), "open"] = 110.0
    panel.loc[panel["date"].eq(dates[15]), "price"] = 121.0

    result = labels.forward_returns(
        panel,
        pd.DatetimeIndex([rebalance, dates[15]]),
        execution_lag_days=1,
        return_convention="open_to_close",
    )
    assert result.loc[(rebalance, 1000), "fwd_ret"] == pytest.approx(0.10)
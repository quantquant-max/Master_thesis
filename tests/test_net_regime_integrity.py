"""Every reported book is charged the whole stack, entry convention included.

The net basis is not one number but a chain: forward returns built under a
config whose `apply_tx_costs` is True, so the label enters at the next open
after a one-day lag; a risk cache built under the same config, so the quoted
half-spread and ADV panels exist at all; and a portfolio run under it, so the
spread, impact, borrow and financing blocks fire. Break any link and the result
is still a plausible-looking series -- smaller costs, a better Sharpe ratio, no
exception, no build failure.

That is not hypothetical. `long_only_comparison.py` built both its forward
returns and its cache under the default config, where `apply_tx_costs` is
False. The leg it produced entered close-to-close at zero lag and paid a flat
two-basis-point commission, because `build_backtest_cache` assembles the
half-spread and ADV panels only when costs are on and `_execution_costs` falls
through to the commission floor when they are absent. It read as a long book
that cost 129 basis points a year against the combined book's 805, and it was
compared against that book for a chapter.

These guards are on the artefacts rather than on the code, because the artefacts
are what the manuscript quotes. Every run directory the thesis reports must
carry all three regimes, must show a strictly positive entry-convention term,
and must show a charged stack of a size only the full engine produces.
"""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "reports" / "runs"
PPY = 12.0

# The three regimes `evaluation.evaluate_specification` writes for every cell.
REGIMES = ("pnl_gross", "entry", "pnl_net")

# A book charged only the commission floor lands near 100 bp at this gross
# exposure; the full stack on the dollar-neutral book runs 700-800. The floor is
# set well below any observed value and well above what a bare commission gives.
MIN_CHARGED_BPS = 300.0


def _runs():
    pytest.importorskip("pandas")
    if not RUNS.exists():
        pytest.skip("no run directories; run the sweep")
    dirs = sorted(d for d in RUNS.iterdir()
                  if d.is_dir() and (d / "evaluation_series.parquet").exists())
    if not dirs:
        pytest.skip("no evaluation_series.parquet under outputs/reports/runs")
    return dirs


def _series(d):
    import pandas as pd
    return pd.read_parquet(d / "evaluation_series.parquet")


@pytest.mark.parametrize("run", _runs(), ids=lambda d: d.name)
def test_every_run_carries_all_three_regimes(run):
    """`entry` is the intermediate book: next-open execution, costs off. Without
    it the gross-to-net distance can only be split by subtraction and the
    entry-convention term is a residual rather than a measurement."""
    ev = _series(run)
    missing = [c for c in REGIMES if c not in ev.columns]
    assert not missing, f"{run.name} missing regime column(s): {missing}"


@pytest.mark.parametrize("run", _runs(), ids=lambda d: d.name)
def test_entry_convention_is_actually_applied(run):
    """The regression guard. If the net forward returns were built under a
    config with `apply_tx_costs` False, the net book shares the gross book's
    contemporaneous convention and this term collapses to zero."""
    ev = _series(run)
    g, e = ev["pnl_gross"].dropna(), ev["entry"].dropna()
    bps = float((g - e).mean() * PPY * 1e4)
    assert bps > 0.0, (
        f"{run.name}: entry-convention term is {bps:.1f} bp. The net book is "
        "being entered on the gross close-to-close convention, so waiting a day "
        "to trade on the signal costs nothing")


@pytest.mark.parametrize("run", _runs(), ids=lambda d: d.name)
def test_charged_stack_is_the_full_engine_not_a_commission_floor(run):
    """`build_backtest_cache` assembles the half-spread and ADV panels only when
    `cfg.apply_tx_costs` is True. Built under a gross config both are None,
    `_execution_costs` charges `tx_cost_bps` on traded notional and nothing
    else, and impact, borrow and financing never fire."""
    ev = _series(run)
    e, n = ev["entry"].dropna(), ev["pnl_net"].dropna()
    bps = float((e - n).mean() * PPY * 1e4)
    assert bps > MIN_CHARGED_BPS, (
        f"{run.name}: charged stack is {bps:.1f} bp, below the {MIN_CHARGED_BPS:.0f} "
        "bp floor. The risk cache was probably built under a config with costs "
        "off, leaving no quoted spread and no ADV panel")


@pytest.mark.parametrize("run", _runs(), ids=lambda d: d.name)
def test_the_regimes_are_ordered(run):
    """Waiting to trade cannot pay, and charging costs cannot pay. A violation
    means the three series are not what their names say."""
    ev = _series(run)
    g = float(ev["pnl_gross"].dropna().mean())
    e = float(ev["entry"].dropna().mean())
    n = float(ev["pnl_net"].dropna().mean())
    assert g > e > n, (
        f"{run.name}: mean returns are not gross > entry > net "
        f"({g:.6f}, {e:.6f}, {n:.6f})")


def test_the_net_config_actually_switches_the_convention():
    """The mechanism the guards above detect the failure of, asserted directly:
    `apply_tx_costs` is what selects the executable convention and the lag."""
    import sys
    from dataclasses import replace
    sys.path.insert(0, str(ROOT))
    from src.config import (BACKTEST, effective_return_convention,
                            effective_execution_lag_days)
    from src import evaluation as ev_mod
    from src.labels import LABELS

    gross = replace(BACKTEST, apply_tx_costs=False)
    net = replace(BACKTEST, **ev_mod.REALISTIC)
    assert net.apply_tx_costs, "the REALISTIC overrides no longer switch costs on"

    g_conv = effective_return_convention(gross, LABELS.return_convention)
    n_conv = effective_return_convention(net, LABELS.return_convention)
    assert g_conv != n_conv, (
        f"gross and net share the return convention ({g_conv}), so there is no "
        "entry-convention term for the manuscript to report")
    assert effective_execution_lag_days(net) >= 1, (
        "the net regime executes at zero lag: the book trades on the same close "
        "it ranks on")
    for knob in ("impact_coef_sigma", "financing_spread_bps_yr", "borrow_cost_bps_yr"):
        assert float(getattr(net, knob)) > 0, f"{knob} is off in the net config"

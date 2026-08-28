"""The comparison ch6's hedge classification never makes: is the long-short book
better than the SAME long leg run alone, net of costs, at matched volatility?

The long leg is run through `run_portfolio(side="long")`, so it is priced by the
engine that prices the two-sided book: the same next-open entry convention, the
same quoted-spread and impact charges, the same drifted-book turnover, the same
terminal unwind, and the same financing rule. Borrow never fires because nothing
is shorted. Reported on the excess basis of `metrics.excess_return`, since a
one-sided book has a capital outlay and its Sharpe ratio is only defined once
the risk-free term is taken out.

Leverage is the whole of the question, so both ends are measured rather than
argued. `_vol_scaled_weights` hands a one-sided book the FULL gross cap, so a
long leg struck at the book's own cap of four runs at roughly four times its
volatility and draws a debit balance of three units, on which the financing
spread is charged. Delevered to a gross of one there is no debit balance and no
financing. The entry convention and the spread are linear in notional, but impact
grows with the three-halves power of what is traded, so the two rows differ by
more than the financing kink and neither converts into the other by rescaling.
On the percentile RankNet cell impact is 182 bp a year at gross four against 21 at
gross one. The cost figures in basis points are only comparable with the combined
book's at a stated exposure.

Output:
    outputs/reports/longonly_compare.parquet
"""
import sys, pathlib, warnings, logging, time
import numpy as np, pandas as pd
from dataclasses import replace

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "reports"
RUNS = OUT / "runs"

from src import backtest as bt
from src import evaluation as ev_mod
from src import factor_regression as fr
from src import metrics as mt
from src.config import BACKTEST
from src.data_loader import load_all
from src.labels import forward_returns_for_backtest

log = logging.getLogger("longonly")

NEURAL = ["ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine"]
def cell(o, a): return f"repr_xgb_ranknet__x_{a}" if o == "xgb" else f"repr_mlp_{o}__x_{a}"
CELLS = [(o, a, cell(o, a)) for o in NEURAL + ["xgb"] for a in ("pct", "int")]
PPY = 12.0

# The book's own gross ceiling, and a genuinely unlevered book. Only the
# financing term separates them; see the module docstring.
CAPS = (float(BACKTEST.gross_leverage_cap), 1.0)


def sr(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / x.std(ddof=1) * np.sqrt(PPY)) if len(x) > 1 else np.nan


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    t0 = time.time()
    panel, rdates, _sel = load_all(use_cache=True)

    score_map, all_dates = {}, set()
    for _o, _a, name in CELLS:
        p = RUNS / name / "scores.parquet"
        if p.exists():
            s = pd.read_parquet(p)["score"]
            score_map[name] = s
            all_dates |= set(s.index.get_level_values("rebalance_date").unique())
    eval_dates = pd.DatetimeIndex(sorted(all_dates))

    # Both regimes exactly as run_backtest builds them: the gross book on the
    # contemporaneous convention, the net book on the executable next-open one.
    # `rdates` is the full grid and defines every label's exit date.
    gross_cfg = replace(BACKTEST, apply_tx_costs=False)
    net_cfg = replace(BACKTEST, **ev_mod.REALISTIC)
    fwd_gross = forward_returns_for_backtest(panel, rdates, gross_cfg, emit_dates=eval_dates)
    log.info("building net forward returns ...")
    fwd_net = forward_returns_for_backtest(panel, rdates, net_cfg, emit_dates=eval_dates)
    permnos = pd.Index(sorted({p for s in score_map.values()
                               for p in s.index.get_level_values("permno").unique()}))
    # Under the net config, so the ADV and half-spread snapshots the cost engine
    # reads are actually assembled; a gross cache leaves both None and the leg
    # would silently pay the commission floor alone.
    cache = bt.build_backtest_cache(panel, eval_dates, cfg=net_cfg, permnos=permnos)
    rf = fr.risk_free_by_rebalance(eval_dates, grid=rdates)
    if rf is None:
        log.warning("no Ken French cache: the excess basis is unavailable and the "
                    "leg figures will not match the reported ones")

    rows = []
    for obj, arm, name in CELLS:
        if name not in score_map:
            continue
        sc = score_map[name]
        ev = pd.read_parquet(RUNS / name / "evaluation_series.parquet")
        # Dollar-neutral: net investment is zero, so the raw series already is
        # the excess series (metrics.excess_return).
        ls_g, ls_n = ev["pnl_gross"].dropna(), ev["pnl_net"].dropna()
        row = dict(cell=name, objective=obj, arm=arm,
                   ls_gross_sr=sr(ls_g), ls_net_sr=sr(ls_n),
                   ls_vol=float(ls_g.std(ddof=1) * np.sqrt(PPY)),
                   ls_cost_bps=float((ls_g - ls_n).mean() * PPY * 1e4),
                   # The book's own entry-convention term, so the two sides of
                   # ch6's comparison are decomposed the same way.
                   ls_entry_bps=float((ls_g - ev["entry"].dropna()).mean() * PPY * 1e4),
                   ls_mkt_beta=float(fr.factor_regression(ls_n, grid=rdates).get("Mkt-RF_beta", np.nan)))
        for cap in CAPS:
            tag = f"g{cap:g}".replace(".", "")
            g_res = bt.run_portfolio(panel, sc, fwd_gross, cfg=replace(gross_cfg, gross_leverage_cap=cap),
                                     risk_cache=cache, side="long")
            n_res = bt.run_portfolio(panel, sc, fwd_net, cfg=replace(net_cfg, gross_leverage_cap=cap),
                                     risk_cache=cache, side="long")
            G, N = g_res.pnl.dropna(), n_res.pnl.dropna()
            rf_g = rf.reindex(G.index) if rf is not None else None
            rf_n = rf.reindex(N.index) if rf is not None else None
            row.update({
                f"lo_{tag}_gross_sr": sr(mt.excess_return(G, rf_g, cap)),
                f"lo_{tag}_net_sr": sr(mt.excess_return(N, rf_n, cap)),
                f"lo_{tag}_vol": float(G.std(ddof=1) * np.sqrt(PPY)),
                f"lo_{tag}_cost_bps": float(n_res.costs.mean() * PPY * 1e4),
                f"lo_{tag}_entry_bps": float((G.mean() - (N.mean() + n_res.costs.mean())) * PPY * 1e4),
                # Market loading of the leg as actually held and costed, not of
                # the costless diagnostic rescaled: ch6 reads it against the
                # combined book's to say the two are different products.
                f"lo_{tag}_mkt_beta": float(fr.factor_regression(N, grid=rdates).get("Mkt-RF_beta", np.nan)),
            })
        row["n"] = int(len(N))
        rows.append(row)
        log.info("%-32s LO net SR g%g %+.3f | g1 %+.3f | LS net SR %+.3f",
                 name, CAPS[0], row[f"lo_g{CAPS[0]:g}".replace('.', '') + "_net_sr"],
                 row["lo_g1_net_sr"], row["ls_net_sr"])

    R = pd.DataFrame(rows)
    for cap in CAPS:
        tag = f"g{cap:g}".replace(".", "")
        R[f"net_gap_{tag}"] = R.ls_net_sr - R[f"lo_{tag}_net_sr"]
        R[f"gross_gap_{tag}"] = R.ls_gross_sr - R[f"lo_{tag}_gross_sr"]
    R.to_parquet(OUT / "longonly_compare.parquet")

    pd.set_option("display.width", 250)
    print("\n=== LONG-ONLY (side='long', excess basis) vs LONG-SHORT, net of the same stack ===")
    for cap in CAPS:
        tag = f"g{cap:g}".replace(".", "")
        note = (f"the book's own ceiling: debit balance {cap - 1:g}, financing charged"
                if cap > 1 else "unlevered: no debit balance, no financing")
        print(f"\n--- long leg at gross {cap:g} ({note}) ---")
        print(R[["cell", f"lo_{tag}_gross_sr", "ls_gross_sr", f"gross_gap_{tag}",
                 f"lo_{tag}_net_sr", "ls_net_sr", f"net_gap_{tag}",
                 f"lo_{tag}_cost_bps", f"lo_{tag}_entry_bps", "ls_cost_bps",
                 f"lo_{tag}_vol"]].round(3).to_string(index=False))
        print("GROSS: long-short beats long-only in %d of %d cells"
              % ((R[f"gross_gap_{tag}"] > 0).sum(), len(R)))
        print("NET  : long-short beats long-only in %d of %d cells"
              % ((R[f"net_gap_{tag}"] > 0).sum(), len(R)))
        print("mean net gap (LS - LO) %+.3f | range %+.3f to %+.3f"
              % (R[f"net_gap_{tag}"].mean(), R[f"net_gap_{tag}"].min(), R[f"net_gap_{tag}"].max()))
        print("mean LO cost %.0f bps (entry %.0f) vs LS %.0f bps | LO vol %.3f vs LS %.3f"
              % (R[f"lo_{tag}_cost_bps"].mean(), R[f"lo_{tag}_entry_bps"].mean(),
                 R.ls_cost_bps.mean(), R[f"lo_{tag}_vol"].mean(), R.ls_vol.mean()))
    log.info("done in %.0fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

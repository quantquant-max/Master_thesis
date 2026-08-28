"""2025 episode forensics across all twelve sweep specifications.

Census matches build_chapter_tables.family_books exactly: (5 neural + xgb) x {pct,int}.
For each cell, replays the frozen scores through the production selection/weighting
and retains per-name short-side contributions, then measures:
  A  selection skill by leg, universe-relative (strips leverage, sizing, costs)
  B  short-book liquidity profile (ADV percentile, HTB-proxy share)
  C  concentration of the loss (worst-5 share of losing months)
  D  right tail of shorted-name returns
  E  episode six-factor alpha
Writes one tidy frame to all12_episode.parquet plus a printed digest.
"""
import sys, pathlib, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "reports"
RUNS = OUT / "runs"

from src.data_loader import load_panel
from src.labels import forward_returns_for_backtest
from src.backtest import build_backtest_cache, _select_long_short, _portfolio_weights
from src.config import BACKTEST
from src.factor_regression import load_ff_factors, _forward_bins, _resample_weekly

NEURAL = ["ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine"]
ARMS = ["pct", "int"]
def cell(o, a): return f"repr_xgb_ranknet__x_{a}" if o == "xgb" else f"repr_mlp_{o}__x_{a}"
CELLS = [(o, a, cell(o, a)) for o in NEURAL + ["xgb"] for a in ARMS]
EP0, EP1 = pd.Timestamp("2024-09-01"), pd.Timestamp("2025-08-31")

panel = load_panel()
print(f"panel {panel.shape}", flush=True)
liq = panel[["date", "permno", "dollar_vol"]].set_index(["date", "permno"]).sort_index()

recs, monthly, names_ep = [], [], []
for obj, arm, name in CELLS:
    p = RUNS / name / "scores.parquet"
    if not p.exists():
        print(f"MISSING {name}", flush=True); continue
    sc = pd.read_parquet(p)["score"]
    rd = sc.index.get_level_values("rebalance_date").unique().sort_values()
    fwd = forward_returns_for_backtest(panel, rd)
    cache = build_backtest_cache(panel, sc.index.get_level_values("rebalance_date"),
                                 cfg=BACKTEST, permnos=sc.index.get_level_values("permno"))
    rows, short_rows = [], []
    for tau, s_tau in sc.groupby(level="rebalance_date"):
        s_tau = s_tau.droplevel(0)
        if tau not in fwd.index.get_level_values(0):
            continue
        f = fwd.loc[tau]["fwd_ret"]
        common = s_tau.index.intersection(f.index)
        if len(common) < 2 * BACKTEST.min_side_names:
            continue
        s, f = s_tau.loc[common], f.loc[common]
        try:
            sec = cache.sector.loc[tau].reindex(s.index).fillna("Other")
            s = s - s.groupby(sec, observed=True).transform("mean")
        except KeyError:
            pass
        sig = _select_long_short(s, BACKTEST)
        uni = f.mean()
        lo, sh = sig[sig == 1].index, sig[sig == -1].index
        if len(lo) == 0 or len(sh) == 0:
            continue
        rows.append({"rebalance_date": tau, "uni_mean": uni,
                     "long_mean": f.reindex(lo).mean(), "short_mean": f.reindex(sh).mean()})
        try:
            sa = cache.sigma_an.loc[tau].reindex(common)
        except KeyError:
            sa = pd.Series(np.nan, index=common)
        w = _portfolio_weights(sig.where(sig == -1, 0), sa, BACKTEST)
        held = w[w != 0]
        if held.empty:
            continue
        short_rows.append(pd.DataFrame({
            "rebalance_date": tau, "permno": held.index,
            "fwd_ret": f.reindex(held.index).values,
            "contrib": (held * f.reindex(held.index)).values}))
    M = pd.DataFrame(rows).set_index("rebalance_date")
    M["ep"] = (M.index >= EP0) & (M.index <= EP1)
    M["long_x"] = M.long_mean - M.uni_mean
    M["short_x"] = M.short_mean - M.uni_mean
    M["spread"] = M.long_mean - M.short_mean
    M["cell"] = name; M["objective"] = obj; M["arm"] = arm
    monthly.append(M.reset_index())

    S = pd.concat(short_rows, ignore_index=True)
    S["ep"] = (S.rebalance_date >= EP0) & (S.rebalance_date <= EP1)
    ep, hi = S[S.ep], S[~S.ep]
    adv = liq.reindex(pd.MultiIndex.from_arrays(
        [ep.rebalance_date, ep.permno])).dollar_vol.values
    advh = liq.reindex(pd.MultiIndex.from_arrays(
        [hi.rebalance_date, hi.permno])).dollar_vol.values

    def worst5(d):
        g = d[d.groupby("rebalance_date").contrib.transform("sum") < 0]
        if g.empty: return np.nan
        return np.nanmedian(g.groupby("rebalance_date").apply(
            lambda x: x.nsmallest(5, "contrib").contrib.sum() / x.contrib.sum()).values)

    e_ep, e_hi = M[M.ep], M[~M.ep]
    t_short = ((e_ep.short_x.mean() - e_hi.short_x.mean()) /
               np.sqrt(e_ep.short_x.var(ddof=1)/len(e_ep) + e_hi.short_x.var(ddof=1)/len(e_hi)))
    t_long = ((e_ep.long_x.mean() - e_hi.long_x.mean()) /
              np.sqrt(e_ep.long_x.var(ddof=1)/len(e_ep) + e_hi.long_x.var(ddof=1)/len(e_hi)))
    recs.append(dict(
        cell=name, objective=obj, arm=arm,
        short_x_hist=e_hi.short_x.mean(), short_x_ep=e_ep.short_x.mean(), t_short=t_short,
        long_x_hist=e_hi.long_x.mean(), long_x_ep=e_ep.long_x.mean(), t_long=t_long,
        spread_hist=e_hi.spread.mean(), spread_ep=e_ep.spread.mean(),
        spread_pos_hist=(e_hi.spread > 0).mean(), spread_pos_ep=(e_ep.spread > 0).mean(),
        ep_short_pnl=ep.contrib.sum(),
        adv_med_ep=np.nanmedian(adv), adv_med_hist=np.nanmedian(advh),
        htb_share_ep=np.nanmean(adv < 20e6), htb_share_hist=np.nanmean(advh < 20e6),
        worst5_ep=worst5(ep), worst5_hist=worst5(hi),
        up25_ep=(ep.fwd_ret > .25).mean(), up25_hist=(hi.fwd_ret > .25).mean(),
        up50_ep=(ep.fwd_ret > .50).mean(), up50_hist=(hi.fwd_ret > .50).mean()))
    ne = ep.groupby("permno").contrib.sum().nsmallest(15)
    names_ep.append(pd.DataFrame({"cell": name, "permno": ne.index, "contrib": ne.values}))
    print(f"done {name}", flush=True)

R = pd.DataFrame(recs); R.to_parquet(OUT / "all12_episode.parquet")
MM = pd.concat(monthly, ignore_index=True); MM.to_parquet(OUT / "all12_monthly.parquet")
pd.concat(names_ep, ignore_index=True).to_parquet(OUT / "all12_worst_names.parquet")

# ---- episode six-factor alpha on each cell's gross book -------------------
books = {}
for obj, arm, name in CELLS:
    p = RUNS / name / "evaluation_series.parquet"
    if p.exists():
        books[name] = pd.read_parquet(p)["pnl_gross"]
B = pd.DataFrame(books).sort_index()
F = _resample_weekly(load_ff_factors(use_cache=True, allow_download=False),
                     _forward_bins(pd.DatetimeIndex(B.index), pd.DatetimeIndex(B.index)))
FACS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]
F = F.reindex(B.index)
def ols(y, X, lag=1):
    X = np.column_stack([np.ones(len(X)), X]); y = np.asarray(y, float)
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    XtX = np.linalg.inv(X.T @ X); S_ = (X*e[:, None]).T @ (X*e[:, None])
    for l in range(1, lag+1):
        w = 1 - l/(lag+1.0); A = (X[l:]*e[l:, None]).T @ (X[:-l]*e[:-l, None])
        S_ += w*(A + A.T)
    V = XtX @ S_ @ XtX
    return b, b/np.sqrt(np.diag(V))
msk = (F.index >= EP0) & (F.index <= EP1)
alphas = []
for c in B.columns:
    y = B[c].reindex(F.index); sel = msk & y.notna() & F[FACS].notna().all(axis=1)
    b, t = ols(y[sel], F.loc[sel, FACS].to_numpy(), 1)
    alphas.append(dict(cell=c, n=int(sel.sum()), alpha_ann=b[0]*12, t_alpha=t[0],
                       **{f: b[i+1] for i, f in enumerate(FACS)}))
A = pd.DataFrame(alphas); A.to_parquet(OUT / "all12_episode_alpha.parquet")

pd.set_option("display.width", 250)
print("\n=== A) SELECTION SKILL, universe-relative (%/mo) ===")
print(R[["cell", "short_x_hist", "short_x_ep", "t_short", "long_x_hist", "long_x_ep", "t_long"]]
      .assign(**{c: R[c]*100 for c in ["short_x_hist", "short_x_ep", "long_x_hist", "long_x_ep"]})
      .round(2).to_string(index=False))
print("\n=== B) RAW SELECTION SPREAD (%/mo) and share of months positive ===")
print(R[["cell", "spread_hist", "spread_ep", "spread_pos_hist", "spread_pos_ep"]]
      .assign(spread_hist=R.spread_hist*100, spread_ep=R.spread_ep*100,
              spread_pos_hist=R.spread_pos_hist*100, spread_pos_ep=R.spread_pos_ep*100)
      .round(1).to_string(index=False))
print("\n=== C) SHORT-BOOK LIQUIDITY  (median ADV $M ; share below $20M HTB proxy %) ===")
print(R.assign(adv_med_ep=R.adv_med_ep/1e6, adv_med_hist=R.adv_med_hist/1e6,
               htb_share_ep=R.htb_share_ep*100, htb_share_hist=R.htb_share_hist*100)
      [["cell", "adv_med_hist", "adv_med_ep", "htb_share_hist", "htb_share_ep"]]
      .round(1).to_string(index=False))
print("\n=== D) CONCENTRATION (worst-5 share of a losing month, %) and RIGHT TAIL (%) ===")
print(R.assign(**{c: R[c]*100 for c in ["worst5_hist", "worst5_ep", "up25_hist", "up25_ep",
                                        "up50_hist", "up50_ep"]})
      [["cell", "worst5_hist", "worst5_ep", "up25_hist", "up25_ep", "up50_hist", "up50_ep"]]
      .round(1).to_string(index=False))
print("\n=== E) EPISODE SIX-FACTOR ALPHA on the gross book ===")
print(A.assign(alpha_ann=A.alpha_ann*100).round(2).to_string(index=False))
print("\n=== realised factor returns over the episode (cumulative %) ===")
print({f: round(((1+F.loc[msk, f]).prod()-1)*100, 1) for f in FACS})
print("\nSAVED all12_*.parquet")

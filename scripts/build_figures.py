"""Manuscript figures, generated from the stored run artefacts.

Every figure here is produced from files under outputs/reports/, so a new sweep
regenerates the whole set without hand editing. Nothing is transcribed by hand
into the LaTeX source; the chapters reference the PDFs by name.

House conventions, chosen so the figures survive greyscale printing and a viva
projector: serif type matching the body text, one idea per panel, markers and
line styles that differ as well as colours, no gridlines heavier than the data,
and no colour used as the sole carrier of meaning.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import earned_month, on_earned_month   # noqa: E402
REP = ROOT / "outputs" / "reports"
RUNS = REP / "runs"
FIG = ROOT / "thesis" / "master_thesis" / "figures"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("figures")

NEURAL = ["ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine"]
ARMS = ["pct", "int"]
ARM_LAB = {"pct": "Percentile", "int": "Inverse-normal"}
OBJ_LAB = {"ranknet": "RankNet", "lambdarankic": "LambdaRankIC", "margin": "Margin ranking",
           "soft_spearman": "Soft-Spearman", "rankcosine": "RankCosine", "xgb": "XGBoost"}
STYLE = {"pct": ("#444444", "o", "-"), "int": ("#1a1a1a", "s", "--")}

# The dissociation figure is the one place all three arms appear together, so
# it carries its own labels and a third line style. Dash patterns differ as
# well as greys, since the middle arm sits close to the inverse-normal one.
DISS_ARMS = ["pct", "pct_scaled", "int"]
DISS_LAB = {"pct": "Percentile", "pct_scaled": "Scale-matched",
            "int": "Inverse-normal"}
DISS_STYLE = {"pct": ("#8a8a8a", "-"), "pct_scaled": ("#555555", "-."),
              "int": ("#1a1a1a", "--")}
# Scatter counterpart: same greys, distinct marker per arm, since a scatter
# carries no line style to tell the three arms apart.
SCAT_STYLE = {"pct": ("#8a8a8a", "o"), "pct_scaled": ("#555555", "^"),
              "int": ("#1a1a1a", "s")}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.2,
    "figure.dpi": 160,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def cell(obj: str, arm: str) -> str:
    return f"repr_xgb_ranknet__x_{arm}" if obj == "xgb" else f"repr_mlp_{obj}__x_{arm}"


def load_series() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    g, n, ic = {}, {}, {}
    for obj in NEURAL + ["xgb"]:
        for arm in ARMS:
            p = RUNS / cell(obj, arm) / "evaluation_series.parquet"
            if not p.exists():
                continue
            s = pd.read_parquet(p)
            g[(obj, arm)] = s["pnl_gross"]
            n[(obj, arm)] = s["pnl_net"]
            ic[(obj, arm)] = s["rank_ic"]
    f = lambda d: pd.DataFrame(d).sort_index()
    G, N, IC = f(g), f(n), f(ic)
    # Restrict to the dates EVERY specification covers, exactly as
    # `build_chapter_tables.family_books` does. Without this the family book is
    # a skipna mean, so on a date one cell is missing it quietly becomes an
    # eleven-book average -- and since the table applies the restriction and the
    # figure did not, the two could locate different drawdown episodes from the
    # same runs.
    if not G.empty:
        common = G.dropna(how="any").index.intersection(N.dropna(how="any").index)
        if len(common) < len(G.index):
            gaps = G.index.difference(common)
            log.warning("books disagree on %d date(s) (%s to %s); figures use the "
                        "%d dates all %d specifications cover",
                        len(gaps), f"{gaps.min():%Y-%m}", f"{gaps.max():%Y-%m}",
                        len(common), G.shape[1])
        G, N, IC = G.loc[common], N.loc[common], IC.reindex(common)
    return G, N, IC


def load_legs() -> dict[str, pd.DataFrame]:
    """Per-leg monthly contributions, gross and net, on the common date index.

    `evaluation_series.parquet` stores each leg as a STANDALONE book: a separate
    portfolio carrying the full gross notional of the combined one, so the two
    average to it rather than summing to it. `src.evaluation._additive_legs`
    warns that the standalone form must not be used for attribution, and a
    contribution is what this figure is about, so each series is halved here to
    the additive form of \\Cref{tab:legs}. The two then sum to the book month by
    month, which is the property that makes the panels readable together.
    """
    out: dict[str, dict] = {k: {} for k in ("long_gross", "short_gross",
                                            "long_net", "short_net")}
    for obj in NEURAL:
        for arm in ARMS:
            p = RUNS / cell(obj, arm) / "evaluation_series.parquet"
            if not p.exists():
                continue
            s = pd.read_parquet(p)
            need = ["leg_long|gross", "leg_short|gross", "leg_long|net", "leg_short|net"]
            if any(c not in s.columns for c in need):
                log.warning("%s has no leg series; re-run replay_evaluation.py",
                            cell(obj, arm))
                continue
            for key, col in zip(out, need):
                out[key][(obj, arm)] = s[col] / 2.0
    frames = {k: pd.DataFrame(v).sort_index() for k, v in out.items()}
    stacked = [f for f in frames.values() if not f.empty]
    if stacked:
        common = stacked[0].dropna(how="any").index
        for f in stacked[1:]:
            common = common.intersection(f.dropna(how="any").index)
        frames = {k: f.loc[common] for k, f in frames.items()}
    return frames


NBIN = 10


def load_deciles() -> dict[str, pd.DataFrame]:
    """Equal-weighted forward return of all ten bins of the sorted cross-section.

    The book trades the two extreme bins; this forms the eight in between so a
    monotone ordering can be told apart from a signal that only separates its
    tails. Built from the frozen scores rather than from a stored series,
    because the run records the traded tails alone.

    Faithfulness is the constraint. `src.backtest` demeans scores within sector
    BEFORE selecting, so binning raw scores would sort on a different variable
    than the one the thesis trades; the same demeaning is applied here. The
    construction was checked against production: equal-weighted
    $2 \\times (D_{10} - D_{1})$ reproduces the stored `equal|0.1000|gross`
    series to within 0.008 in any month, the residual being tie-breaking and
    dropped non-finite scores. The factor of two is the book's per-side
    notional, so these bin portfolios are UNLEVERED and their levels are not
    comparable with the other equity charts.
    """
    from src.config import CACHE_DIR
    ppath = CACHE_DIR / "panel.parquet"
    fpath = CACHE_DIR / "fwd.parquet"
    if not ppath.exists() or not fpath.exists():
        log.warning("panel or fwd cache absent; skipping the decile spread")
        return {}
    fwd = pd.read_parquet(fpath)

    probe = RUNS / cell(NEURAL[0], ARMS[0]) / "scores.parquet"
    if not probe.exists():
        return {}
    dates = pd.read_parquet(probe).index.get_level_values(0).unique()
    p = pd.read_parquet(ppath, columns=["date", "permno", "sector"])
    p = p[p["date"].isin(dates)].dropna(subset=["sector"])
    sec = (p.rename(columns={"date": "rebalance_date"})
             .drop_duplicates(["rebalance_date", "permno"], keep="last")
             .set_index(["rebalance_date", "permno"])["sector"].sort_index())
    del p

    def bins_for(scores: pd.Series) -> pd.DataFrame:
        rows = {}
        for tau, s in scores.groupby(level="rebalance_date"):
            s = s.droplevel(0)
            if tau not in fwd.index.get_level_values(0):
                continue
            f = fwd.loc[tau]["fwd_ret"]
            common = s.index.intersection(f.index)
            if len(common) < 2 * NBIN:
                continue
            s_v, f_v = s.loc[common], f.loc[common]
            try:
                sec_tau = sec.loc[tau].reindex(common).fillna("Other")
            except KeyError:
                sec_tau = pd.Series("Other", index=common)
            s_v = s_v - s_v.groupby(sec_tau, observed=True).transform("mean")
            # Rank-based bins keep the counts equal; qcut on the raw score
            # would not when the score distribution is lumpy.
            r = s_v.rank(method="first").to_numpy()
            b = np.minimum((r - 1) // (len(common) / NBIN), NBIN - 1).astype(int)
            rows[tau] = f_v.groupby(b).mean()
        out = pd.DataFrame.from_dict(rows, orient="index").sort_index()
        out.columns = [f"D{c + 1}" for c in out.columns]
        return out

    per_arm: dict[str, pd.DataFrame] = {}
    for arm in ARMS:
        frames = []
        for obj in NEURAL:
            sp = RUNS / cell(obj, arm) / "scores.parquet"
            if sp.exists():
                frames.append(bins_for(pd.read_parquet(sp)["score"]))
        if frames:
            per_arm[arm] = sum(frames) / len(frames)
    return per_arm


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    log.info("wrote %s.pdf", name)


# ---------------------------------------------------------------------------
def fig_forest(inf: dict) -> None:
    """Per-objective paired Sharpe differences (shape contrast), gross and net."""
    # Explicit row positions: five objectives, then a pooled row.
    rows_shape = [0, -1, -2, -3, -4]
    y_pool_shape = -5.3
    ticks = rows_shape + [y_pool_shape]
    labs = [OBJ_LAB[o] for o in NEURAL] + ["Pooled"]

    # Each row carries the total contrast and, offset above and below it, the two
    # steps of the decomposition. The per-objective split appears in no table --
    # tab:controls reports it pooled only -- so this figure is where a reader can
    # see whether the scale step dominates the shape step objective by objective.
    OFF = 0.26
    STEP_STYLE = {"scale": ("#8a8a8a", "^", +OFF, "Scale (pct to s.m.)"),
                  "shape_matched": ("#555555", "D", -OFF, "Shape (s.m. to int)")}

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), sharex=True)
    for ax, regime in zip(axes, ["gross", "net"]):
        sec = inf["representation"][regime]["secondary"]
        pooled = inf["representation"][regime]["primary"]
        steps = inf["controls"]["placebo"][regime]
        colour = "#1a1a1a"
        for y, obj in zip(rows_shape, NEURAL):
            for key, (c, mk, off, _) in STEP_STYLE.items():
                s = steps[key]["contrasts"].get(obj)
                if s is None:
                    continue
                e, se = s["delta_sharpe"], s["se"]
                ax.plot([e - 1.96 * se, e + 1.96 * se], [y + off, y + off],
                        color=c, lw=0.9, solid_capstyle="butt", zorder=2)
                ax.plot([e], [y + off], marker=mk, color=c, ms=3.4,
                        mec="white", mew=0.4, zorder=3)
            d = sec["shape"][obj]
            e, se = d["delta_sharpe"], d["se"]
            ax.plot([e - 1.96 * se, e + 1.96 * se], [y, y], color=colour, lw=1.2,
                    solid_capstyle="butt", zorder=4)
            ax.plot([e], [y], marker="o", color=colour, ms=4, mec="white",
                    mew=0.5, zorder=5)
        for key, (c, mk, off, _) in STEP_STYLE.items():
            q = steps[key]["pooled"]
            ax.plot([q["ci_low"], q["ci_high"]],
                    [y_pool_shape + off, y_pool_shape + off], color=c, lw=1.6,
                    solid_capstyle="butt", zorder=2)
            ax.plot([q["delta_sharpe"]], [y_pool_shape + off], marker=mk, color=c,
                    ms=3.8, mec="white", mew=0.4, zorder=3)
        p = pooled["pooled_shape"]
        ax.plot([p["ci_low"], p["ci_high"]], [y_pool_shape, y_pool_shape],
                color=colour, lw=3.0, solid_capstyle="butt", zorder=4)
        ax.plot([p["delta_sharpe"]], [y_pool_shape], marker="|", color="white",
                ms=8, mew=1.5, zorder=5)
        ax.axvline(0, color="#999999", lw=0.8, zorder=0)
        ax.set_yticks(ticks)
        # Only the left panel carries the row names; repeating them in the right
        # panel crowds the gutter and adds nothing.
        if ax is axes[0]:
            ax.set_yticklabels(labs)
            for t, pos in zip(ax.get_yticklabels(), ticks):
                if pos == y_pool_shape:
                    t.set_fontweight("bold")
        else:
            ax.set_yticklabels([])
        # The heavy marker is the TOTAL contrast, inverse-normal minus percentile.
        # The stored inference JSON keys it as "shape", which is not what the bar
        # shows; the two lighter rows are the actual scale and shape steps, read
        # from the controls block.
        ax.set_xlabel("Paired Sharpe difference")
        ax.set_title(f"{regime.capitalize()} of costs")
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(y_pool_shape - 1.0, 1.0)
    handles = [Line2D([], [], color="#1a1a1a", marker="o", ms=4, lw=1.2,
                      label=r"Total $\Delta^{\rm repr}$")]
    handles += [Line2D([], [], color=c, marker=mk, ms=3.4, lw=0.9, label=lab)
                for c, mk, _, lab in STEP_STYLE.values()]
    # Below the panels rather than inside one of them: at "lower left" the box
    # was drawn straight over the pooled intervals, which are the widest bars on
    # the chart and the ones the reader is most likely to be reading off.
    # Room is reserved under the axes first; anchoring into the default margin
    # just laid the legend over the two x-axis labels.
    fig.subplots_adjust(bottom=0.30)
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=3,
               fontsize=7, handlelength=1.8, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_rep_forest")


def scaled_cells() -> pd.DataFrame:
    """Headline rank IC, gross Sharpe and gross volatility for the scale-matched arm.

    Read from the run artefacts rather than from `table_levels`/`table_ranking`,
    which were aggregated over the two base arms only. The fields are the ones
    those parquets are themselves built from, so the five cells returned here sit
    on exactly the same basis as the twelve already plotted: `IC_mean` is the mean
    of the per-date rank IC, and Sharpe and volatility are the raw gross figures
    of the headline inverse-volatility decile grid cell.
    """
    out = []
    for o in NEURAL:
        d = RUNS / f"repr_mlp_{o}__x_pct_scaled"
        sp, sj = d / "evaluation_series.parquet", d / "summary.json"
        if not (sp.exists() and sj.exists()):
            log.warning("no scale-matched artefacts for %s; cell omitted", o)
            continue
        g = json.loads(sj.read_text())["evaluation"]["grid"]["inverse_vol|0.1000"]["gross"]
        out.append({"objective": o, "arm": "pct_scaled",
                    "IC_mean": float(pd.read_parquet(sp)["rank_ic"].mean()),
                    "sharpe": float(g["raw_Sharpe"]),
                    "vol_ann": float(g["raw_Volatility"])})
    return pd.DataFrame(out)


def fig_criteria(rank: pd.DataFrame, lev: pd.DataFrame) -> None:
    """Ranking quality against portfolio quality: the non-equivalence, drawn."""
    h = lev[(lev.scheme == "inverse_vol") & (lev.width == 0.10) & (lev.regime == "gross")]
    m = rank.merge(h[["objective", "arm", "sharpe", "vol_ann"]], on=["objective", "arm"])
    m = pd.concat([m, scaled_cells()], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    for ax, (xk, xl) in zip(axes, [("IC_mean", "Rank IC (full cross-section)"),
                                   ("vol_ann", "Annualised volatility")]):
        for arm in DISS_ARMS:
            s = m[m.arm == arm]
            if s.empty:
                continue
            c, mk = SCAT_STYLE[arm]
            ax.scatter(s[xk], s.sharpe, c=c, marker=mk, s=26, label=DISS_LAB[arm],
                       zorder=3, edgecolors="white", linewidths=0.4)
        r = np.corrcoef(m[xk], m.sharpe)[0, 1]
        ax.set_xlabel(xl)
        ax.set_ylabel("Gross Sharpe ratio")
        ax.set_title(f"$\\rho = {r:+.2f}$")
    axes[0].legend(frameon=False, loc="upper left")
    save(fig, "fig_criteria_scatter")


def load_scaled_series() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gross and net monthly series for the scale-matched arm, by objective.

    Kept out of `load_series` deliberately. That function's cell set defines the
    common-date restriction and the family book behind the drawdown episode, which
    must continue to match `build_chapter_tables.family_books`; adding five cells
    there would silently redate the episode.
    """
    g, n = {}, {}
    for o in NEURAL:
        p = RUNS / f"repr_mlp_{o}__x_pct_scaled" / "evaluation_series.parquet"
        if not p.exists():
            log.warning("no scale-matched series for %s; equity curve will thin", o)
            continue
        s = pd.read_parquet(p)
        g[o], n[o] = s["pnl_gross"], s["pnl_net"]
    return pd.DataFrame(g).sort_index(), pd.DataFrame(n).sort_index()


def fig_equity(G: pd.DataFrame, N: pd.DataFrame) -> None:
    """Cumulative log equity by arm, averaged across the five neural objectives."""
    Gs, Ns = load_scaled_series()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    for ax, (M, S, lab) in zip(axes, [(G, Gs, "Gross of costs"),
                                      (N, Ns, "Net of costs")]):
        for arm in DISS_ARMS:
            if arm == "pct_scaled":
                cols = [o for o in NEURAL if o in S.columns]
                if not cols:
                    continue
                r = S[cols].mean(axis=1).reindex(M.index).dropna()
            else:
                cols = [(o, arm) for o in NEURAL if (o, arm) in M.columns]
                r = M[cols].mean(axis=1)
            c, ls = DISS_STYLE[arm]
            ax.plot(r.index, np.log((1 + r).cumprod()), color=c, ls=ls,
                    label=DISS_LAB[arm])
        ax.axhline(0, color="#bbbbbb", lw=0.7, zorder=0)
        ax.set_title(lab)
        ax.set_xlabel("")
    axes[0].set_ylabel("Cumulative log return")
    axes[0].legend(frameon=False, loc="upper left")
    save(fig, "fig_rep_equity")


def fig_legs_equity(L: dict[str, pd.DataFrame]) -> None:
    """Cumulative log contribution of each leg, by arm, gross and net.

    Same construction as `fig_equity`: pooled across the five neural objectives,
    two panels sharing a vertical scale. The legs occupy disjoint regions of the
    axis, so they are labelled on the curves and the legend carries the arms
    alone, which keeps the arm encoding identical to every other equity chart.
    """
    if any(f.empty for f in L.values()):
        log.warning("leg series unavailable; skipping fig_legs_equity")
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1), sharey=True)
    for ax, regime, lab in zip(axes, ("gross", "net"),
                               ("Gross of costs", "Net of costs")):
        for arm in ARMS:
            c, _, ls = STYLE[arm]
            for side in ("long", "short"):
                M = L[f"{side}_{regime}"]
                cols = [(o, arm) for o in NEURAL if (o, arm) in M.columns]
                if not cols:
                    continue
                r = M[cols].mean(axis=1)
                ax.plot(r.index, np.log((1 + r).cumprod()), color=c, ls=ls,
                        lw=1.1, label=ARM_LAB[arm] if side == "long" else None)
        ax.axhline(0, color="#bbbbbb", lw=0.7, zorder=0)
        ax.set_title(lab)
        ax.set_xlabel("")
    # Label the legs on the curves rather than in the legend: with four lines in
    # two well-separated bands, a four-entry legend is harder to read than two.
    # The legend sits bottom-left, the one corner neither band passes through.
    for side, dy in (("long", 9), ("short", -14)):
        ref = L[f"{side}_gross"].mean(axis=1)
        i = int(0.22 * len(ref))
        axes[0].annotate(f"{side.capitalize()} leg",
                         (ref.index[i], np.log((1 + ref).cumprod()).iloc[i]),
                         textcoords="offset points", xytext=(0, dy), fontsize=7.5,
                         ha="center")
    axes[0].set_ylabel("Cumulative log contribution")
    axes[0].legend(frameon=False, loc="lower left", fontsize=7.5)
    save(fig, "fig_legs_equity")


def fig_decile_spread(DEC: dict[str, pd.DataFrame]) -> None:
    """Cumulative log return of all ten bins, one panel per representation arm.

    Ten lines need a third encoding beyond the two the arm convention uses, so
    the bins run on a light-to-dark ramp that survives greyscale printing, with
    the two traded bins labelled. Gross and unlevered.
    """
    if not DEC:
        log.warning("no decile series; skipping fig_decile_spread")
        return
    arms = [a for a in ARMS if a in DEC]
    fig, axes = plt.subplots(1, len(arms), figsize=(6.6, 3.1), sharey=True,
                             squeeze=False)
    ramp = plt.get_cmap("Greys")
    for ax, arm in zip(axes[0], arms):
        D = DEC[arm]
        for i in range(1, NBIN + 1):
            col = f"D{i}"
            if col not in D.columns:
                continue
            r = D[col].dropna()
            ax.plot(r.index, np.log((1 + r).cumprod()),
                    color=ramp(0.22 + 0.78 * (i - 1) / (NBIN - 1)), lw=0.9)
        ax.axhline(0, color="#bbbbbb", lw=0.7, zorder=0)
        ax.set_title(ARM_LAB[arm])
        # Bare bin names: these lines are long-only bin portfolios, so calling
        # the bottom one "short" would suggest the plotted series is the short
        # leg, which is its negation and carries the book's leverage besides.
        for col, dy in (("D10", 4), ("D1", -10)):
            if col in D.columns:
                y = np.log((1 + D[col].dropna()).cumprod())
                ax.annotate(col, (y.index[-1], y.iloc[-1]), fontsize=7.5,
                            textcoords="offset points", xytext=(-4, dy), ha="right")
    axes[0][0].set_ylabel("Cumulative log return")
    save(fig, "fig_decile_spread")


def load_dissociation() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly rank IC and gross book return for all three arms, common dates.

    Separate from `load_series` because that one carries the two base arms and
    feeds the figures calibrated for a two-arm comparison. The dissociation is
    a statement about the scale step, so it needs the middle arm as well.
    """
    ic, g = {}, {}
    for obj in NEURAL:
        for arm in DISS_ARMS:
            p = RUNS / f"repr_mlp_{obj}__x_{arm}" / "evaluation_series.parquet"
            if not p.exists():
                log.warning("no series for %s|%s; dissociation figure will thin", obj, arm)
                continue
            s = pd.read_parquet(p)
            ic[(obj, arm)] = s["rank_ic"]
            g[(obj, arm)] = s["pnl_gross"]
    IC, G = pd.DataFrame(ic).sort_index(), pd.DataFrame(g).sort_index()
    if IC.empty or G.empty:
        return IC, G
    common = IC.dropna(how="any").index.intersection(G.dropna(how="any").index)
    return IC.loc[common], G.loc[common]


def fig_ic_dispersion(IC: pd.DataFrame, G: pd.DataFrame, window: int = 24) -> dict:
    """The double dissociation through the sample: IC dispersion and book vol.

    Both panels average a per-objective rolling statistic across the five
    objectives, which is the pooling operator used everywhere else. Taking the
    statistic of the family book instead would net offsetting objective-level
    moves and understate both series.
    """
    if IC.empty or G.empty:
        log.warning("no dissociation series; skipping fig_ic_dispersion")
        return {}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    sd, vol = {}, {}
    for arm in DISS_ARMS:
        cols = [(o, arm) for o in NEURAL if (o, arm) in IC.columns]
        if not cols:
            continue
        c, ls = DISS_STYLE[arm]
        sd[arm] = pd.concat([IC[k].rolling(window).std() for k in cols],
                            axis=1).mean(axis=1)
        vol[arm] = pd.concat([G[k].rolling(window).std() * np.sqrt(12) for k in cols],
                             axis=1).mean(axis=1)
        axes[0].plot(sd[arm].index, sd[arm], color=c, ls=ls, label=DISS_LAB[arm])
        axes[1].plot(vol[arm].index, 100.0 * vol[arm], color=c, ls=ls,
                     label=DISS_LAB[arm])
    axes[0].set_ylabel(f"Rank IC, {window}-month SD")
    axes[1].set_ylabel("Book volatility, annualised (%)")
    axes[0].legend(frameon=False, loc="upper left")
    save(fig, "fig_ic_dispersion")

    # The caption asserts a persistent gap but not a synchronised one, and the
    # prose quotes both halves. Emitted as macros for the same reason the
    # exploratory counts are: a literal in the text goes stale on the next run.
    out = {}
    if {"pct", "pct_scaled", "int"} <= set(sd):
        gi = (sd["pct"] - (sd["pct_scaled"] + sd["int"]) / 2).dropna()
        gv = (vol["pct"] - (vol["pct_scaled"] + vol["int"]) / 2).dropna()
        j = gi.index.intersection(gv.index)
        out = {"ic_gap_positive_share": float((gi > 0).mean()),
               "vol_gap_positive_share": float((gv > 0).mean()),
               "gap_correlation": float(gi[j].corr(gv[j]))}
        log.info("dissociation: IC gap positive %.0f%% of months, vol gap %.0f%%, "
                 "gaps correlate %.2f", 100 * out["ic_gap_positive_share"],
                 100 * out["vol_gap_positive_share"], out["gap_correlation"])
        tex = ROOT / "thesis" / "master_thesis" / "tables"
        tex.mkdir(parents=True, exist_ok=True)
        (tex / "dissociation_macros.tex").write_text("\n".join([
            rf"\newcommand{{\DissICShare}}{{{100*out['ic_gap_positive_share']:.0f}\%}}",
            rf"\newcommand{{\DissVolShare}}{{{100*out['vol_gap_positive_share']:.0f}\%}}",
            rf"\newcommand{{\DissGapCorr}}{{{out['gap_correlation']:.2f}}}",
        ]) + "\n", encoding="utf-8")
    return out


def fig_rolling_ic(IC: pd.DataFrame) -> None:
    """Rolling 24-month mean rank IC by arm."""
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    for arm in ARMS:
        cols = [(o, arm) for o in NEURAL if (o, arm) in IC.columns]
        r = IC[cols].mean(axis=1).rolling(24).mean()
        c, _, ls = STYLE[arm]
        ax.plot(r.index, r, color=c, ls=ls, label=ARM_LAB[arm])
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_ylabel("Rank IC, 24-month mean")
    # The series peaks in the first few years, directly under an upper-left box.
    ax.legend(frameon=False, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.01), borderaxespad=0.0)
    save(fig, "fig_ic_rolling")


def fig_width(lev: pd.DataFrame) -> None:
    """Sharpe and turnover against the traded fraction."""
    d = lev[(lev.scheme == "inverse_vol") & (lev.objective.isin(NEURAL))]
    # Ticks follow the grid. Hard-coding them left the quintile plotted but
    # unlabelled on all three panels the moment a wider fraction was added.
    ticks = sorted(w * 100 for w in d.width.unique())
    tick_labels = [f"{t:g}" for t in ticks]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), layout="constrained")
    for ax, (reg, lab) in zip(axes[:2], [("gross", "Gross Sharpe"), ("net", "Net Sharpe")]):
        for arm in ARMS:
            s = d[(d.arm == arm) & (d.regime == reg)].groupby("width").sharpe.mean()
            c, mk, ls = STYLE[arm]
            ax.plot(s.index * 100, s.values, color=c, ls=ls, marker=mk, ms=4,
                    label=ARM_LAB[arm])
        ax.set_xlabel("Traded fraction per side (%)")
        ax.set_ylabel(lab)
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels)
    for arm in ARMS:
        s = d[(d.arm == arm) & (d.regime == "gross")].groupby("width").turnover.mean()
        c, mk, ls = STYLE[arm]
        axes[2].plot(s.index * 100, s.values, color=c, ls=ls, marker=mk, ms=4)
    axes[2].set_xlabel("Traded fraction per side (%)")
    axes[2].set_ylabel("Turnover (one-side, monthly)")
    axes[2].set_xscale("log")
    axes[2].set_xticks(ticks)
    axes[2].set_xticklabels(tick_labels)
    # Above the panels, not inside: the lower-left placement sat on the two
    # curves where they converge at the narrowest fraction, so the legend's own
    # line and marker samples read as two extra data points in the plot area.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=len(ARMS),
               loc="outside upper center")
    save(fig, "fig_width_frontier")


def fig_cost_bridge(cb: pd.DataFrame) -> None:
    """Waterfall from gross to net annualised return at the headline width.

    Restricted to the inverse-normal arm, which is the specification carried
    forward and the one \\Cref{tab:net-bridge} prices. Without the arm filter
    this averaged both arms and drew a 2032 -> 1026 bps bridge on the page where
    the table and the surrounding prose both say 2214 -> 1205.
    """
    d = cb[(cb.scheme == "inverse_vol") & (cb.width == 0.10)
           & (cb.arm == "int") & (cb.objective.isin(NEURAL))].mean(numeric_only=True)
    # The entry step is drawn FIRST and measured, not inferred: it is the
    # distance from the gross book to an intermediate book that enters at the
    # next open and pays nothing. The four charged components are then levied on
    # that book, and the steps close on the net bar exactly.
    entry = d.entry_effect_ann if "entry_effect_ann" in d.index else d.entry_convention_residual_ann
    steps = [("Gross", d.gross_ret_ann, "#3a3a3a"),
             ("Entry", -entry, "#c0c0c0"),
             ("Spread", -d.cost_spread_ann, "#8a8a8a"),
             ("Financing", -d.cost_financing_ann, "#8a8a8a"),
             ("Borrow", -d.cost_borrow_ann, "#8a8a8a"),
             ("Impact", -d.cost_impact_ann, "#8a8a8a"),
             ("Net", d.net_ret_ann, "#3a3a3a")]
    closes = abs((d.gross_ret_ann - d.cost_total_ann - entry) - d.net_ret_ann)
    if closes > 1e-9:
        log.error("cost bridge does not close: reconciliation error %.3e", closes)
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    run = 0.0
    for i, (lab, v, c) in enumerate(steps):
        if lab in ("Gross", "Net"):
            ax.bar(i, v, color=c, width=0.62)
            ax.text(i, v + 0.006, f"{v*100:.1f}", ha="center", fontsize=7.5)
            run = v
        else:
            ax.bar(i, v, bottom=run, color=c, width=0.62)
            ax.text(i, run + v - 0.010, f"{v*100:.1f}", ha="center", fontsize=7.5)
            run += v
        if 0 < i < len(steps) - 1:
            ax.plot([i - 0.31, i + 0.31], [run, run], color="#cccccc", lw=0.6, zorder=0)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([s[0] for s in steps])
    ax.set_ylabel("Annualised return")
    # Ticks are pinned to a five-point grid. The default locator placed them at
    # 2.5-point increments, which the integer formatter below rendered as
    # 0, 2, 5, 8, 10, 12, 15, 18, 20 -- a sequence no linear axis can carry.
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(lambda v, p: f"{v*100:.0f}%")
    save(fig, "fig_cost_bridge")


def fig_subperiods(sub: pd.DataFrame) -> None:
    """Sharpe by subperiod and arm, with the HAC standard error."""
    d = sub[sub.objective.isin(NEURAL)]
    periods = ["pre_2010", "2010s", "2020s"]
    plab = {"pre_2010": "2003–2009", "2010s": "2010–2019", "2020s": "2020–2025"}
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    w = 0.26
    for j, arm in enumerate(ARMS):
        m = [d[(d.arm == arm) & (d.subperiod == p)].Sharpe.mean() for p in periods]
        e = [d[(d.arm == arm) & (d.subperiod == p)].Sharpe_NW_SE.mean() /
             np.sqrt(len(NEURAL)) for p in periods]
        c, _, _ = STYLE[arm]
        x = np.arange(len(periods)) + (j - 1) * w
        ax.bar(x, m, width=w, color=c, label=ARM_LAB[arm])
        ax.errorbar(x, m, yerr=e, fmt="none", ecolor="#000000", elinewidth=0.7, capsize=2)
    ax.set_xticks(np.arange(len(periods)))
    ax.set_xticklabels([plab[p] for p in periods])
    ax.set_ylabel("Gross Sharpe ratio")
    ax.axhline(0, color="#999999", lw=0.8)
    # Above the axes, not inside: the default upper-left placement sat on the
    # error bar of the first percentile bar, which is the tallest thing in that
    # corner.
    ax.legend(frameon=False, ncol=3, loc="lower center",
              bbox_to_anchor=(0.5, 1.01), borderaxespad=0.0)
    save(fig, "fig_subperiods")


def fig_drawdown(G: pd.DataFrame, N: pd.DataFrame) -> dict:
    """Equity and drawdown paths for every specification, episode shaded."""
    out = {}
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.35, 1]})
    for j, (M, lab) in enumerate([(G, "Gross of costs"), (N, "Net of costs")]):
        # Re-stamp on the month each return was EARNED before anything is
        # plotted or dated: a return stamped at tau is earned over
        # (tau, next_tau], so drawing against the stamp puts the whole equity
        # path, the shaded episode and the annotated dates one month early.
        M = on_earned_month(M)
        fam = M.mean(axis=1)
        cf = (1 + fam).cumprod()
        dd_f = cf / cf.cummax() - 1
        tr = dd_f.idxmin()
        pk = cf.loc[:tr].idxmax()
        rec = dd_f.loc[tr:]
        back = rec[rec >= -1e-9]
        # The episode starts with the return AFTER the peak, so the first row
        # of the slice is the last winning month and is not part of it.
        cor = M.loc[pk:tr].iloc[1:].corr().values
        cfs = M.corr().values
        iu = np.triu_indices_from(cor, 1)
        out[lab.split()[0].lower()] = {
            "peak": str(pk.date()), "trough": str(tr.date()),
            "depth": float(dd_f.min()), "months": int(len(cf.loc[pk:tr]) - 1),
            "recovered": str(back.index[0].date()) if len(back) else None,
            "corr_episode": float(cor[iu].mean()), "corr_full": float(cfs[iu].mean()),
        }
        # A three-month episode is too narrow to read as a shaded band, so the
        # boundaries are also drawn as rules.
        for ax in (axes[0, j], axes[1, j]):
            ax.axvspan(pk, tr, color="#000000", alpha=0.08, lw=0)
            for b in (pk, tr):
                ax.axvline(b, color="#555555", lw=0.6, ls=(0, (3, 2)))
        for col in M.columns:
            c = (1 + M[col]).cumprod()
            axes[0, j].plot(c.index, np.log(c), color="#999999", lw=0.5, alpha=0.55)
            axes[1, j].plot(c.index, (c / c.cummax() - 1) * 100, color="#999999",
                            lw=0.5, alpha=0.55)
        axes[0, j].plot(cf.index, np.log(cf), color="#111111", lw=1.4)
        axes[1, j].plot(dd_f.index, dd_f * 100, color="#111111", lw=1.4)
        axes[0, j].set_title(lab)
        axes[1, j].set_xlabel("")
        axes[0, j].axhline(0, color="#bbbbbb", lw=0.7, zorder=0)
        axes[1, j].annotate(
            f"{pk:%Y-%m} to {tr:%Y-%m}\n{dd_f.min()*100:.1f}%, {len(cf.loc[pk:tr]) - 1} months",
            xy=(tr, dd_f.min() * 100), xycoords="data",
            xytext=(0.03, 0.10), textcoords="axes fraction", fontsize=7.2,
            arrowprops=dict(arrowstyle="-", lw=0.6, color="#555555",
                            shrinkA=0, shrinkB=2))
    axes[0, 0].set_ylabel("Cumulative log return")
    axes[1, 0].set_ylabel("Drawdown (%)")
    save(fig, "fig_drawdown")
    return out


def main() -> int:
    inf = json.loads((REP / "results_inference.json").read_text())
    lev = pd.read_parquet(REP / "table_levels.parquet")
    rank = pd.read_parquet(REP / "table_ranking.parquet")
    cb = pd.read_parquet(REP / "table_cost_bridge.parquet")
    sub = pd.read_parquet(REP / "table_subperiods.parquet")
    G, N, IC = load_series()
    L = load_legs()
    DEC = load_deciles()
    log.info("series loaded: %d cells, %d dates", G.shape[1], G.shape[0])

    fig_forest(inf)
    fig_criteria(rank, lev)
    fig_equity(G, N)
    fig_legs_equity(L)
    fig_decile_spread(DEC)
    fig_rolling_ic(IC)
    dIC, dG = load_dissociation()
    fig_ic_dispersion(dIC, dG)
    fig_width(lev)
    fig_cost_bridge(cb)
    fig_subperiods(sub)
    dd = fig_drawdown(G, N)

    # `build_chapter_tables` is the sole producer of drawdown_episode.json: it
    # runs first in the chain and its census is enumerated rather than globbed.
    # Writing a second copy here meant whichever script ran last silently won,
    # and the table and the figure could name different episodes. Cross-check
    # instead, so a divergence is reported rather than overwritten.
    ref_path = REP / "drawdown_episode.json"
    if not ref_path.exists():
        log.warning("%s not found: run scripts/build_chapter_tables.py first, "
                    "it is the producer of the episode record", ref_path.name)
    else:
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        for regime in ("gross", "net"):
            a, b = ref.get(regime, {}), dd.get(regime, {})
            for key in ("peak", "trough"):
                if a.get(key) and b.get(key) and str(a[key])[:7] != str(b[key])[:7]:
                    log.warning("drawdown episode disagrees with the table: "
                                "%s %s is %s there and %s here",
                                regime, key, a[key], b[key])
    print(json.dumps(dd, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

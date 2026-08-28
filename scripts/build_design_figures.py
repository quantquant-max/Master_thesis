"""Design figures: the rank encodings and the walk-forward schedule.

These two figures describe the research design rather than its results, so
unlike `build_figures.py` they depend on no sweep output. Both are generated
from the repository's own code -- the encodings through `src.rank_transforms`
and the schedule through `src.splits.walk_forward_purged` -- so neither can
drift from what the pipeline actually did. Running a new sweep does not change
either one; changing a transform or a split parameter does.

Two consequences of that choice are worth stating. The encoding panels use a
synthetic cross-section of `UNIVERSE.top_n` distinct values, because the
percentile rank of a cross-section with no ties is fully determined by its size
and carries no information from the panel itself. The schedule needs a
rebalance calendar, which is rebuilt here from the Ken French daily file rather
than from the licensed price panel; the reconstruction is then checked against
the fold boundaries recorded by the definitive run, and the script fails rather
than draws if the two disagree.

House conventions follow `build_figures.py`: serif type matching the body text,
one idea per panel, greys and line styles that survive greyscale printing, and
no colour used as the sole carrier of meaning.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt              # noqa: E402
from matplotlib.patches import Patch         # noqa: E402
import numpy as np                           # noqa: E402
import pandas as pd                          # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import SPLITS, UNIVERSE         # noqa: E402
from src.ff_factors import read_ken_french_csv  # noqa: E402
from src.rank_transforms import _MODE_FUNCS     # noqa: E402
from src.splits import walk_forward_purged      # noqa: E402

REP = ROOT / "outputs" / "reports"
RUNS = REP / "runs"
FIG = ROOT / "thesis" / "master_thesis" / "figures"
FF_DAILY = ROOT.parent / "Data" / "F-F_Research_Data_5_Factors_2x3_daily.csv"

# Any cell of the definitive sweep carries the same fold geometry; the schedule
# is a property of the protocol, not of the arm. This one is the reference cell
# of Chapter 5 and is the natural place to read it from.
REF_CELL = "repr_mlp_ranknet__x_pct"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("design-figures")

# Greys are shared with `build_figures.py` so an arm keeps its shade across
# every figure in the manuscript: the percentile arm is the light one, the
# scale-matched arm the middle one, the inverse-normal arm the dark one.
ARM = ("centered01", "centered_scaled", "normal_score")
ARM_LAB = {"centered01": r"Percentile  $c_i = u_i - 1/2$",
           "centered_scaled": r"Scale-matched  $\zeta_i = \sqrt{12}\,c_i$",
           "normal_score": r"Inverse-normal  $z_i = \Phi^{-1}(u_i)$"}
ARM_SHORT = {"centered01": "Percentile", "centered_scaled": "Scale-matched",
             "normal_score": "Inverse-normal"}
ARM_STYLE = {"centered01": ("#8a8a8a", "-"), "centered_scaled": ("#555555", "-."),
             "normal_score": ("#1a1a1a", "--")}

# Split roles, ordered as they occur in time. Greys darken along the sequence so
# the reading order of a fold row is the reading order of the shades.
SPLIT_STYLE = {"train": "#c9c9c9", "val": "#7d7d7d", "test": "#1a1a1a"}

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


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    log.info("wrote %s.pdf", name)


# ---------------------------------------------------------------------------
# Figure 1: the three encodings
# ---------------------------------------------------------------------------
def encode(n: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The three arms applied to one tie-free cross-section of `n` names.

    The values fed in are the integers 0..n-1, which matters only in that they
    are distinct: `_rank_uniform_1d` maps any tie-free cross-section of size n
    to the same grid u_i = i/(n+1), so the encodings below are the exact ones
    the pipeline computes on a real date with no ties. Ties compress the grid
    locally, which is the channel discussed in the missing-data section; the
    idealisation here is the no-tie case.
    """
    src = pd.Series(np.arange(n, dtype=float))
    u = _MODE_FUNCS["uniform01"](src).to_numpy(dtype=float)
    return u, {m: _MODE_FUNCS[m](src).to_numpy(dtype=float) for m in ARM}


def fig_encodings(n: int = int(UNIVERSE.top_n)) -> dict:
    u, enc = encode(n)
    sd = {m: float(v.std(ddof=0)) for m, v in enc.items()}

    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.2))

    # Panel A -- the maps themselves. Every curve is strictly increasing, which
    # is the premise the whole contrast rests on: the three arms cannot differ
    # in the ordering they present, only in the spacing.
    for m in ARM:
        col, ls = ARM_STYLE[m]
        ax[0].plot(u, enc[m], color=col, linestyle=ls, label=ARM_LAB[m])
    ax[0].axhline(0.0, color="#dddddd", lw=0.6, zorder=0)
    ax[0].set_xlabel(r"Percentile rank $u_i$")
    ax[0].set_ylabel("Encoded feature value")
    ax[0].set_title("A. The three maps", loc="left")
    ax[0].set_xlim(0, 1)
    ax[0].set_ylim(-3.4, 4.6)
    ax[0].legend(loc="upper left", frameon=False, handlelength=2.3,
                 borderaxespad=0.2, labelspacing=0.4, fontsize=7.6)

    # Panel B -- the marginal each map induces. These are drawn exactly rather
    # than histogrammed: a tie-free cross-section of n names has percentile
    # ranks on a regular grid, so the two linear arms are uniform on their
    # realised support and the third is the standard normal truncated to its
    # own. A histogram of n = 1000 draws would carry bin noise the marginals do
    # not have, and would read as an estimate of something already exact.
    for m in ARM:
        col, ls = ARM_STYLE[m]
        v0, v1 = float(enc[m].min()), float(enc[m].max())
        if m == "normal_score":
            g = np.linspace(v0, v1, 400)
            d = np.exp(-0.5 * g ** 2) / np.sqrt(2.0 * np.pi)
        else:
            g = np.array([v0, v0, v1, v1])
            d = np.array([0.0, 1.0 / (v1 - v0), 1.0 / (v1 - v0), 0.0])
        ax[1].plot(g, d, color=col, linestyle=ls,
                   label=f"{ARM_SHORT[m]}   sd {sd[m]:.3f}")
    ax[1].set_xlabel("Encoded feature value")
    ax[1].set_ylabel("Density")
    ax[1].set_title("B. The marginal it induces", loc="left")
    ax[1].set_xlim(-3.6, 3.6)
    ax[1].set_ylim(0, 1.28)
    ax[1].legend(loc="upper left", frameon=False, handlelength=2.3,
                 borderaxespad=0.2, labelspacing=0.4, fontsize=7.6)

    # Panel C -- what is left once scale is taken out. Spacing is divided by the
    # arm's own standard deviation, so the constant sqrt(12) cancels and the
    # percentile and scale-matched arms fall on the same flat line at one. The
    # single curve is therefore the shape step alone, which is the quantity the
    # decomposition of Chapter 5 attributes the second half of the contrast to.
    mid = (u[:-1] + u[1:]) / 2.0
    rel = {m: np.diff(enc[m]) / sd[m] for m in ARM}
    ratio = rel["normal_score"] / rel["centered01"]
    ax[2].fill_between(mid, ratio, 1.0, where=ratio < 1.0, color="#e6e6e6",
                       linewidth=0, zorder=0)
    ax[2].axhline(1.0, color="#8a8a8a", lw=1.2, linestyle="-", zorder=2,
                  label="Percentile and scale-matched")
    ax[2].plot(mid, ratio, color="#1a1a1a", linestyle="--", zorder=3,
               label="Inverse-normal")
    ax[2].set_yscale("log")
    ax[2].set_xlim(0, 1)
    ax[2].set_ylim(0.45, 220)
    ax[2].set_xlabel(r"Percentile rank $u_i$")
    ax[2].set_ylabel("Spacing relative to percentile arm")
    ax[2].set_title("C. Shape, with scale divided out", loc="left")
    ax[2].legend(loc="upper center", frameon=False, handlelength=2.3,
                 borderaxespad=0.2, labelspacing=0.4, fontsize=7.6)

    # The crossings bound the compressed middle; the decile edges are the names
    # the headline book actually trades, and they fall outside it.
    half = len(ratio) // 2
    lo = float(np.interp(1.0, ratio[:half][::-1], mid[:half][::-1]))
    med = float(np.interp(0.5, mid, ratio))
    dec = float(np.interp(0.9, mid, ratio))
    for edge in (0.1, 0.9):
        ax[2].axvline(edge, color="#aaaaaa", lw=0.7, linestyle=":", zorder=1)
    ax[2].annotate(f"{100 * (1 - med):.0f}% compressed", xy=(0.5, 0.60),
                   ha="center", va="center", fontsize=7.4, color="#333333")
    ax[2].annotate(f"${dec:.1f}\\times$ at the\ndecile edge", xy=(0.9, dec),
                   xytext=(0.70, 7.0), ha="center", fontsize=7.4, color="#333333",
                   arrowprops=dict(arrowstyle="-", lw=0.6, color="#777777"))

    fig.tight_layout(w_pad=1.8)
    save(fig, "fig_encodings")

    return {
        "n": n,
        "sd": {ARM_SHORT[m]: round(sd[m], 4) for m in ARM},
        "support": {ARM_SHORT[m]: [round(float(enc[m].min()), 4),
                                   round(float(enc[m].max()), 4)] for m in ARM},
        "median_compression_pct": round(100 * (1 - med), 1),
        "crossover_u": [round(lo, 4), round(1 - lo, 4)],
        "stretch_at_decile_edge": round(dec, 2),
        "stretch_at_extreme_pair": round(float(ratio[-1]), 1),
    }


# ---------------------------------------------------------------------------
# Figure 2: the purged walk-forward schedule
# ---------------------------------------------------------------------------
def rebalance_calendar() -> pd.DatetimeIndex:
    """The monthly rebalance grid, rebuilt without the licensed price panel.

    `data_loader.build_rebalance_dates` takes the last trading day on or before
    each business month end of the panel. The trading calendar is the NYSE one
    and the Ken French daily file carries it in full, so the grid can be rebuilt
    from a public source. The panel's own end date is not public, so the tail is
    cut at the first rebalance after the last evaluated one -- `walk_forward_purged`
    drops its final date as unscoreable, which restores exactly the calendar the
    run saw. `verify_schedule` then checks the result against the stored folds.
    """
    ff = read_ken_french_csv(str(FF_DAILY), "FF5 daily")
    days = pd.DatetimeIndex(np.sort(pd.DatetimeIndex(ff.index).unique()))
    ends = pd.date_range(days.min(), days.max(), freq=UNIVERSE.rebalance_freq)
    pos = days.searchsorted(ends, side="right") - 1
    grid = days[np.unique(pos[pos >= 0])]

    ev = pd.read_parquet(RUNS / REF_CELL / "evaluation_series.parquet")
    last_scored = pd.DatetimeIndex(ev.index).max()
    after = grid[grid > last_scored]
    if len(after) == 0:
        raise RuntimeError("the public calendar ends before the last evaluated rebalance")
    keep = (grid >= pd.Timestamp(SPLITS.history_start)) & (grid <= after[0])
    return grid[keep]


def verify_schedule(folds: list) -> None:
    """Fail rather than draw if the rebuilt geometry is not the run's geometry."""
    d = RUNS / REF_CELL / "_checkpoint" / "fold_metrics"
    stored = [json.loads(p.read_text(encoding="utf-8"))
              for p in sorted(d.glob("fold_*.json"))]
    if not stored:
        raise RuntimeError(f"no stored fold metrics under {d}")
    if len(stored) != len(folds):
        raise RuntimeError(f"rebuilt {len(folds)} folds, the run recorded {len(stored)}")
    for f, s in zip(folds, stored):
        got = (str(f.test_idx.min().date()), str(f.test_idx.max().date()))
        want = (s["test_start"], s["test_end"])
        if got != want:
            raise RuntimeError(f"fold {f.k}: rebuilt test block {got} != recorded {want}")
    log.info("schedule verified against %d stored folds", len(stored))


def fig_wfcv(rb: pd.DatetimeIndex, folds: list) -> dict:
    fig = plt.figure(figsize=(9.6, 4.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.5, 0.7], hspace=0.30)
    ax, az = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    def span(a, idx, y, h, key):
        """One block, drawn from its first rebalance to its last.

        Blocks are drawn edge to edge on the rebalance grid rather than bar to
        bar, so the white gap between two blocks is the purge itself and not an
        artefact of the drawing.
        """
        x0, x1 = idx.min(), idx.max()
        a.barh(y, (x1 - x0).days, left=x0, height=h,
               color=SPLIT_STYLE[key], edgecolor="none", zorder=2)

    for f in folds:
        for idx, key in ((f.train_idx, "train"), (f.val_idx, "val"), (f.test_idx, "test")):
            span(ax, idx, f.k, 0.66, key)

    ax.set_ylim(len(folds) - 0.4, -0.9)           # fold 0 at the top, time reads down
    ax.set_yticks(range(0, len(folds), 2))
    ax.set_ylabel("Fold")
    ax.set_xlim(rb.min() - pd.Timedelta(days=150), rb.max() + pd.Timedelta(days=150))
    ax.set_title("A. Twenty-three folds. Training expands, and the test blocks tile "
                 "the evaluation sample without overlap", loc="left")
    ax.axvline(folds[0].test_idx.min(), color="#666666", lw=0.8, linestyle=":", zorder=1)
    ax.annotate("evaluation begins " + str(folds[0].test_idx.min().date()),
                xy=(folds[0].test_idx.min(), -0.55), fontsize=7.4,
                ha="left", va="center", color="#444444",
                xytext=(5, 0), textcoords="offset points")
    # Upper right is the one region the staircase leaves empty, so the key sits
    # there rather than over the last folds.
    ax.legend(handles=[Patch(facecolor=SPLIT_STYLE[k], label=v) for k, v in
                       (("train", "Training"), ("val", "Validation"), ("test", "Test"))],
              loc="upper right", frameon=False, ncol=1, borderaxespad=0.8,
              handlelength=1.7, labelspacing=0.45)

    # Panel B. The purge is one rebalance at each boundary, which is under a
    # third of one percent of the axis above and cannot be seen there. The last
    # fold is redrawn on its own scale with the grid marked, so the dropped
    # month reads as a dropped month rather than as a hairline.
    f = folds[-1]
    lo = f.train_idx.max() - pd.DateOffset(months=5)
    hi = f.test_idx.min() + pd.DateOffset(months=4)
    for idx, key in ((f.train_idx, "train"), (f.val_idx, "val"), (f.test_idx, "test")):
        span(az, idx, 0, 0.40, key)
    shown = rb[(rb >= lo) & (rb <= hi)]
    az.plot(shown, np.zeros(len(shown)), linestyle="none", marker="|",
            markersize=4.5, color="#ffffff", zorder=3)

    used = f.train_idx.union(f.val_idx).union(f.test_idx)
    for d in rb[(rb >= lo) & (rb <= hi) & ~rb.isin(used)]:
        az.plot([d], [0], marker="x", markersize=6, color="#1a1a1a",
                markeredgewidth=1.2, zorder=4)
        az.annotate("purged", xy=(d, 0.26), fontsize=7.4, ha="center",
                    va="bottom", color="#1a1a1a")
    # The training block runs off the left edge of this window by more than
    # twenty-five years; say so, rather than let the cut read as its start.
    az.annotate(f"training continues back to {f.train_idx.min().year}",
                xy=(lo, -0.36), xytext=(15, 0), textcoords="offset points",
                fontsize=7.4, ha="left", va="center", color="#3a3a3a",
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#3a3a3a",
                                shrinkA=0, shrinkB=2))
    az.set_ylim(-0.78, 0.72)
    az.set_yticks([])
    az.set_xlim(lo, hi)
    az.set_title(f"B. Fold {f.k} on its own scale. One rebalance is dropped at each "
                 "boundary, so no label window crosses it", loc="left")
    az.spines["left"].set_visible(False)

    save(fig, "fig_wfcv_schedule")

    return {
        "folds": len(folds),
        "test_months_total": int(sum(len(f.test_idx) for f in folds)),
        "evaluation_span": [str(folds[0].test_idx.min().date()),
                            str(folds[-1].test_idx.max().date())],
        "train_months": [int(min(len(f.train_idx) for f in folds)),
                         int(max(len(f.train_idx) for f in folds))],
        "val_months": int(SPLITS.val_periods),
        "test_block_months": int(SPLITS.test_periods),
        "final_block_months": int(len(folds[-1].test_idx)),
        "embargo_days": int(SPLITS.embargo_days),
    }


# ---------------------------------------------------------------------------
def main() -> int:
    enc_stats = fig_encodings()

    rb = rebalance_calendar()
    folds = list(walk_forward_purged(rb))
    verify_schedule(folds)
    wf_stats = fig_wfcv(rb, folds)

    print(json.dumps({"encodings": enc_stats, "schedule": wf_stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

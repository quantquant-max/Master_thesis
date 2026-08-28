"""Ordering-quality table: how well does each model ORDER the cross-section?

Deliberately separate from every performance table in the study. The question
here is whether the representation arm changes the quality of the ordering the
model produces, measured on the score vector alone, independently of whether
that ordering translates into economic performance. The two need not agree --
that non-equivalence is the thesis of eq. (criteria-chain) -- so mixing them in
one table would beg the question.

Six statistics per cell, spanning the cross-section and the two traded tails:

  full-sample rank IC        Spearman over the whole cross-section, the statistic
                             the applied literature selects models on.
  IC within top decile       Spearman among the k names the model puts long.
  IC within bottom decile    the same for the short side. Both answer "does the
                             model order the names it actually selects?", which
                             the full-sample IC cannot, since it is dominated by
                             the eight deciles never traded.
  (NDCG is computed and stored, but not reported: it is position-discounted and
   the equally weighted book does not pay for ordering within the tail.)
  precision / recall @ k     membership overlap of predicted and realised tails.
                             With equal-sized predicted and realised sets these
                             coincide by construction; both are printed so the
                             coincidence is visible rather than surprising.

Reads frozen scores; no model is refit. The panel is not needed -- only scores
and forward returns -- so this runs in seconds.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import metrics as mt          # noqa: E402
from src.config import CACHE_DIR       # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ordering")

RUNS = ROOT / "outputs" / "reports" / "runs"
OUT = ROOT / "outputs" / "reports"
OBJECTIVES = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine", "xgb")
ARMS = ("pct", "int")
K = 100


def cell_name(obj: str, arm: str) -> str:
    return (f"repr_xgb_ranknet__x_{arm}" if obj == "xgb" else f"repr_mlp_{obj}__x_{arm}")


def main() -> int:
    fwd = pd.read_parquet(CACHE_DIR / "fwd.parquet")
    rows = []
    for obj in OBJECTIVES:
        for arm in ARMS:
            name = cell_name(obj, arm)
            sp = RUNS / name / "scores.parquet"
            if not sp.exists():
                log.warning("missing %s", name)
                continue
            s = pd.read_parquet(sp)
            scores = s["score"] if "score" in s.columns else s.iloc[:, 0]

            ic = mt.rank_ic_by_date(scores, fwd)
            tail_ic = mt.tail_conditional_ic(scores, fwd, k=K)
            rank = mt.ranking_summary(scores, fwd, k=K)
            cls = mt.tail_classification(scores, fwd, k=K)

            rows.append({
                "objective": obj, "arm": arm,
                "IC_mean": float(ic.mean()),
                "IC_t": float(ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))),
                "ICIR": float(ic.mean() / ic.std(ddof=1)),
                "IC_top": tail_ic["IC_within_long"], "IC_top_t": tail_ic["IC_within_long_t"],
                "IC_bot": tail_ic["IC_within_short"], "IC_bot_t": tail_ic["IC_within_short_t"],
                "NDCG_top": rank["NDCG@k_long"], "NDCG_bot": rank["NDCG@k_short"],
                "prec_top": cls["precision_long"], "rec_top": cls["recall_long"],
                "prec_bot": cls["precision_short"], "rec_bot": cls["recall_short"],
                "KendallTau": rank["KendallTau"],
            })
            log.info("  %-14s %-8s IC=%.4f  IC_top=%+.4f  IC_bot=%+.4f  prec_top=%.3f",
                     obj, arm, rows[-1]["IC_mean"], rows[-1]["IC_top"],
                     rows[-1]["IC_bot"], rows[-1]["prec_top"])

    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "table_ordering_quality.parquet", index=False)
    df.to_csv(OUT / "table_ordering_quality.csv", index=False)
    log.info("wrote table_ordering_quality (%s)", df.shape)

    # ---- arm-level summary: does the representation change the ordering? ----
    neural = df[df.objective != "xgb"]
    # NDCG is stored in the parquet but not summarised: it is position-discounted
    # and an equally weighted fractile book pays for tail membership, not for the
    # ordering within the tail, so it is not a criterion this study reports.
    piv = neural.groupby("arm")[["IC_mean", "IC_top", "IC_bot",
                                 "prec_top", "prec_bot",
                                 "KendallTau"]].mean()
    piv = piv.reindex(["pct", "int"])
    print("\n=== mean over the five neural objectives, by arm ===")
    print(piv.round(4).to_string())
    print("\n=== shape contrast (int - pct), per objective ===")
    w = neural.pivot(index="objective", columns="arm")
    cols = ["IC_mean", "IC_top", "IC_bot", "prec_top", "prec_bot"]
    d = pd.DataFrame({c: w[(c, "int")] - w[(c, "pct")] for c in cols})
    print(d.round(4).to_string())
    print("\nmean shape contrast:")
    print(d.mean().round(4).to_string())

    print("\n=== precision == recall check (equal-sized sets) ===")
    bad = df[(df.prec_top - df.rec_top).abs() > 1e-9]
    print("cells where precision != recall:", len(bad))

    (OUT / "ordering_quality_summary.json").write_text(
        json.dumps({"by_arm": piv.to_dict(), "shape_contrast": d.to_dict(),
                    "shape_contrast_mean": d.mean().to_dict(), "k": K},
                   indent=2, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

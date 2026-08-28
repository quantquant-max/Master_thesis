"""Reconcile the delisting policy against the vendor archive and the panel.

Three read-only checks, exit non-zero on any failure:

1. VENDOR MEASUREMENT -- reproduces the numbers ch3 quotes (the mean measured
   delisting return by ``DelActionType`` across every event in the archive).
   This is the empirical basis of the carve-out: mergers and exchange
   transfers settle near zero while dropped securities lose double digits, so
   the policy keys on the action. A failure here means the archive changed
   and the manuscript paragraph must be re-measured, not that the code broke.
2. POLICY WIRING -- the configured carve-out actions partition the panel's
   delisted securities into a carved-out group and a charged group, and the
   realised returns order the two groups the way the policy assumes.
3. FLAG COVERAGE -- every security carrying a delisting action also carries a
   ``del_flg`` row (the fallback that moves the flag to the last observation
   when no daily row lands on ``DelistingDt``; its absence once orphaned 55
   securities' terminal returns).

The policy itself is unit-tested in
``tests/test_delisting_policy.py``; this script exists so an auditor can
regenerate the manuscript's measured numbers from the raw archive.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import DATA_FILE, LABELS  # noqa: E402

CACHE = ROOT / "outputs" / "cache"

# The numbers ch3 prints (sec. "Label and return conventions" region), at the
# manuscript's own rounding. A mismatch is a MANUSCRIPT defect: the archive
# was refreshed and the paragraph must be re-measured.
MS_N_EVENTS = 21_363
MS_MEAN_BY_ACTION_PCT = {"MER": 0.9, "GEX": 1.1, "GDR": -13.7}
# "roughly one event in twenty" carries no measured DelRet
MS_UNPAID_BAND = (0.03, 0.07)

_failures: list[str] = []


def check(ok: bool, message: str) -> None:
    tag = "ok  " if ok else "FAIL"
    print(f"  [{tag}] {message}")
    if not ok:
        _failures.append(message)


def vendor_events() -> pd.DataFrame:
    """One row per delisting event in the raw archive.

    The vendor joins the delisting block onto EVERY daily row of a delisted
    security, so the block must be collapsed per PERMNO before counting.
    """
    cols = ["PERMNO", "DelActionType", "DelRet", "DelistingDt"]
    df = pd.read_parquet(DATA_FILE, columns=cols)
    df = df[df["DelistingDt"].notna()]
    ev = (df.sort_values("PERMNO")
            .groupby("PERMNO", sort=False)
            .agg(action=("DelActionType", "first"), del_ret=("DelRet", "first")))
    ev["action"] = ev["action"].astype(str).str.strip().str.upper()
    return ev


def section_1_vendor() -> None:
    print("=" * 74)
    print("1. VENDOR MEASUREMENT (provenance of the ch3 delisting paragraph)")
    print("=" * 74)
    ev = vendor_events()
    n = len(ev)
    unpaid = ev["del_ret"].isna()
    print(f"delisting events in archive : {n:,}")
    print(f"without a measured DelRet   : {int(unpaid.sum()):,} ({unpaid.mean():.2%})")
    print(f"\n{'action':<8}{'n':>8}{'mean DelRet':>14}{'P(<-50%)':>10}")
    stats = {}
    for action, grp in ev.groupby("action"):
        paid = grp["del_ret"].dropna()
        if len(paid) == 0:
            continue
        stats[action] = paid.mean() * 100.0
        print(f"{action:<8}{len(grp):>8,}{paid.mean():>13.2%}"
              f"{(paid < -0.50).mean():>10.1%}")

    check(n == MS_N_EVENTS,
          f"event count {n:,} == manuscript {MS_N_EVENTS:,}")
    for action, quoted in MS_MEAN_BY_ACTION_PCT.items():
        measured = stats.get(action)
        shown = f"{measured:+.2f}%" if measured is not None else "ABSENT"
        ok = measured is not None and round(measured, 1) == quoted
        check(ok, f"mean DelRet {action} {shown} rounds to "
                  f"manuscript {quoted:+.1f}%")
    lo, hi = MS_UNPAID_BAND
    check(lo <= float(unpaid.mean()) <= hi,
          f"unpaid share {unpaid.mean():.2%} within 'one in twenty' band")


def section_2_wiring() -> None:
    print("\n" + "=" * 74)
    print("2. POLICY WIRING (config carve-out against the panel)")
    print("=" * 74)
    carve = tuple(LABELS.delisting_acquisition_actions)
    print(f"configured carve-out actions : {carve}")
    print(f"carved-out terminal return   : {LABELS.delisting_acquisition_ret:+.0%}")
    print(f"charged terminal return      : {LABELS.delisting_performance_ret:+.0%}"
          f"  (applies only to events without a measured DelRet)")

    panel = pd.read_parquet(CACHE / "panel.parquet",
                            columns=["permno", "del_action", "del_flg", "del_ret"])
    per_sec = (panel.dropna(subset=["del_action"])
                    .groupby("permno", sort=False)
                    .agg(action=("del_action", "first"),
                         del_ret=("del_ret", "first"),
                         flagged=("del_flg", "any")))
    per_sec["action"] = per_sec["action"].astype(str).str.strip().str.upper()
    # The panel encodes "never delisted" as an EMPTY action string, not NaN;
    # an empty action is a living security, not an event.
    per_sec = per_sec[per_sec["action"] != ""]
    carved = per_sec[per_sec["action"].isin(carve)]
    charged = per_sec[~per_sec["action"].isin(carve)]
    print(f"\ndelisted securities in panel : {len(per_sec):,}")
    print(f"  carved out (settle at last price) : {len(carved):,}"
          f"  measured mean DelRet {carved['del_ret'].dropna().mean():+.2%}")
    print(f"  charged when unpaid               : {len(charged):,}"
          f"  measured mean DelRet {charged['del_ret'].dropna().mean():+.2%}")
    print(f"  charged and unpaid (the -30% set) : "
          f"{int(charged['del_ret'].isna().sum()):,}")

    check(len(carve) > 0 and set(carve) <= set(per_sec["action"].unique()),
          "carve-out actions all observed in the panel")
    check(len(carved) + len(charged) == len(per_sec),
          "carved + charged partition the delisted set")
    a, b = carved["del_ret"].dropna().mean(), charged["del_ret"].dropna().mean()
    check(a > b, f"carved group's realised mean ({a:+.2%}) exceeds the charged "
                 f"group's ({b:+.2%}) -- the ordering the carve-out assumes")
    check(int(charged["del_ret"].isna().sum()) > 0,
          "the Shumway charge has a non-empty set to act on")


def section_3_flag_coverage() -> None:
    print("\n" + "=" * 74)
    print("3. FLAG COVERAGE (the fallback that repaired the 55 orphans)")
    print("=" * 74)
    panel = pd.read_parquet(CACHE / "panel.parquet",
                            columns=["permno", "del_action", "del_flg"])
    sub = panel.dropna(subset=["del_action"])
    # Empty action string = never delisted (see section 2); exclude.
    sub = sub[sub["del_action"].astype(str).str.strip() != ""]
    per_sec = sub.groupby("permno", sort=False)["del_flg"].any()
    orphans = int((~per_sec).sum())
    print(f"securities with an action and no del_flg row : {orphans}")
    check(orphans == 0, "every delisted security carries a del_flg row")


def main() -> int:
    section_1_vendor()
    section_2_wiring()
    section_3_flag_coverage()
    print("\n" + "=" * 74)
    if _failures:
        print(f"RESULT: {len(_failures)} CHECK(S) FAILED")
        for m in _failures:
            print(f"  - {m}")
        return 1
    print("RESULT: all checks pass; the ch3 numbers reproduce from the archive")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

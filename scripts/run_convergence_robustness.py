"""Run the convergence-matched robustness cells.

The primary sweep trains every MLP cell for a fixed ten epochs; these cells
train the same objectives on every representation arm to each cell's own
validation optimum under the one-SE rule (see
generate_convergence_robustness_configs.py). Comparing the contrast at the two
operating points is what retires the "the budget favoured one arm" objection in
both directions.

The grid is every objective on every arm, the scale-control arm included. The
control has to reach the placebo because the headline contrast decomposes into
a scale term and a shape term at matched scale, and it is the scale term whose
proposed mechanism is input magnitude interacting with the training budget:
covering only the total would leave the majority component undefended. It has
to reach all five objectives because they differ in gradient magnitude, so
convergence speed is not a property two pairwise cells can stand in for.

Cells are ordered arm-major so each arm's feature cache is built once and
amortised over all five objectives; `outputs/cache` is a single slot, so an
arm switch costs a rebuild.

Completed cells are skipped with --skip-existing, which is how this driver is
invoked from run_thesis.py: an auditor re-running the chain trains only what is
missing and reproduces the same grid.

Run:  python scripts/run_convergence_robustness.py [--only ranknet] [--arms int pct]
      [--skip-existing]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "experiments" / "convergence_robustness"
RUNS = ROOT / "outputs" / "reports" / "runs"

# Arm-major so each feature-cache build is amortised over all five objectives.
ARMS = ("int", "pct", "pct_scaled")
OBJECTIVES = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine")


def plan(arms, objectives):
    return [
        (f"cm_mlp_{obj}__x_{arm}", f"cm_mlp_{obj}__x_{arm}")
        for arm in arms
        for obj in objectives
    ]


def hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:d}h{(s % 3600) // 60:02d}m{s % 60:02d}s"


def run_cell(stem: str, run_name: str) -> tuple[int, float]:
    cfg = CONFIG_DIR / f"{stem}.yaml"
    if not cfg.exists():
        raise FileNotFoundError(
            f"missing config: {cfg} (run generate_convergence_robustness_configs.py first)")

    env = dict(os.environ)
    env["LMOM_CONFIG"] = str(cfg)
    env["PYTHONUNBUFFERED"] = "1"

    log_path = ROOT / "outputs" / "reports" / f"_cmrob_{run_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            [sys.executable, "run_backtest.py", "--run-name", run_name],
            cwd=str(ROOT), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            fh.write(line + "\n")
            fh.flush()
            if any(k in line for k in ("ERROR", "Traceback", "fold ", "WARNING")):
                print(f"  | {line}", flush=True)
        code = proc.wait()
    return code, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(OBJECTIVES))
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip cells whose summary.json already exists")
    args = ap.parse_args()

    # The placebo arm is all-or-nothing and its configs exist only when the
    # generator ran with --placebo. Drop an absent arm from the DEFAULT plan
    # rather than failing a legitimate non-placebo reproduction; an arm named
    # explicitly on the command line is still a hard error if its configs are
    # missing, because that is a request the driver cannot honour silently.
    if args.arms is None:
        arms, dropped = [], []
        for arm in ARMS:
            if any((CONFIG_DIR / f"cm_mlp_{obj}__x_{arm}.yaml").exists()
                   for obj in args.only):
                arms.append(arm)
            else:
                dropped.append(arm)
        if dropped:
            print(f"no configs for arm(s) {', '.join(dropped)}; excluded from the plan "
                  f"(run generate_convergence_robustness_configs.py --placebo to add them)\n")
    else:
        arms = args.arms

    cells = plan(arms, args.only)
    print(f"planned cells ({len(cells)}):")
    for stem, name in cells:
        print(f"   {name}")
    print()

    ok, failures, skipped = [], [], []
    consecutive = 0
    stopped_early = False
    for i, (stem, run_name) in enumerate(cells, 1):
        if args.skip_existing and (RUNS / run_name / "summary.json").exists():
            print(f"[{i}/{len(cells)}] {run_name}  -- already complete, skipping")
            skipped.append(run_name)
            continue
        print(f"[{i}/{len(cells)}] {run_name}  ...", flush=True)
        code, elapsed = run_cell(stem, run_name)
        if code == 0:
            ok.append(run_name)
            consecutive = 0
            print(f"[OK]   {run_name}  ({hms(elapsed)})", flush=True)
        else:
            failures.append(run_name)
            consecutive += 1
            print(f"[FAIL] {run_name}  exit={code}  ({hms(elapsed)}) -- see "
                  f"outputs/reports/_cmrob_{run_name}.log", flush=True)
            # Two consecutive failures means a systemic fault, not a bad cell.
            if consecutive >= 2:
                print("two consecutive failures; stopping", flush=True)
                stopped_early = True
                break

    not_run = len(cells) - len(ok) - len(failures) - len(skipped)
    print()
    print(f"done: {len(ok)} succeeded, {len(failures)} failed, "
          f"{len(skipped)} skipped, {not_run} not run (of {len(cells)} planned)")
    if failures:
        print("failed:", ", ".join(failures))
    if stopped_early:
        print("stopped early after consecutive failures; remaining cells not attempted")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

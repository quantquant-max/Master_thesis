"""Run the six linear-benchmark cells under the thesis walk-forward protocol.

Cells are ordered by representation arm, not by estimator. The feature cache is
keyed on the arm's transform, so visiting both estimators while an arm's cache is
warm costs three rebuilds instead of six. Nothing else about the ordering
matters: each cell is independent and writes its own run directory.

Run:  python scripts/run_linear_benchmark.py [--only lin_ols] [--arms int pct]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "experiments" / "representation_sweep"
RUNS = ROOT / "outputs" / "reports" / "runs"

# Arm-major so each feature-cache build is amortised over both estimators.
ARMS = ("int", "pct")
ESTIMATORS = ("lin_ols", "lin_enet")


def plan(arms, estimators):
    return [
        (f"{est}__x_{arm}", f"repr_{est}__x_{arm}")
        for arm in arms
        for est in estimators
    ]


def hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:d}h{(s % 3600) // 60:02d}m{s % 60:02d}s"


def run_cell(stem: str, run_name: str) -> tuple[int, float]:
    cfg = CONFIG_DIR / f"{stem}.yaml"
    if not cfg.exists():
        raise FileNotFoundError(f"missing config: {cfg}")

    env = dict(os.environ)
    env["LMOM_CONFIG"] = str(cfg)
    env["PYTHONUNBUFFERED"] = "1"

    log_path = ROOT / "outputs" / "reports" / f"_linear_{run_name}.log"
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
            if any(k in line for k in ("ERROR", "Traceback", "fold ", "selected alpha",
                                       "rank ", "WARNING")):
                print(f"  | {line}", flush=True)
        code = proc.wait()
    return code, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(ESTIMATORS))
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip cells whose summary.json already exists")
    args = ap.parse_args()

    cells = plan(args.arms, args.only)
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
                  f"outputs/reports/_linear_{run_name}.log", flush=True)
            # Two consecutive failures means a systemic fault, not a bad cell.
            if consecutive >= 2:
                print("two consecutive failures; stopping", flush=True)
                stopped_early = True
                break

    # Report attempted/succeeded/failed/not-run separately. Deriving "succeeded"
    # by subtracting failures from the plan counts cells that never ran as
    # successes, which is exactly the reassurance a sweep report must not give.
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

"""Driver for the 12-cell representation sweep.

Runs every cell of the sweep in ONE command, in the order that minimises
recomputation, then aggregates. A reviewer reproduces every number in the
thesis with:

    python scripts/run_sweep.py
    # (aggregation runs automatically at the end; --no-aggregate to skip)

Ordering matters for runtime, not for results. The feature cache is keyed by
the feature configuration, and the two representation arms are exactly two
distinct feature specifications (pct -> gaussian; int -> normal_score).
Running cells grouped by arm therefore builds the feature surface twice
instead of twelve times. The panel itself is built once and shared by both
arms.

The driver is restartable: a cell whose run directory already holds a
`summary.json` written under the current data source is skipped, so an
interrupted sweep resumes where it stopped rather than from the beginning.
An incomplete directory from a crashed attempt is removed and re-run, which
keeps run names stable (no `_2` suffixes accumulating across restarts).

A cell is only skipped when re-running it today would reproduce the same
specification. Completion alone is not enough: the identity `run_backtest.py`
stamps into each `metadata.json` (`config_hash`, `cache_signature_hash`, and
whether the cell was a `--fast` smoke test) is recomputed from the current
config and must match. Without that comparison, resuming an interrupted sweep
after a config or generator change keeps the finished cells under the old
protocol and trains the remainder under the new one, so the paired arm
contrast silently compares books trained under two different rules -- exactly
the mixing `run_backtest.py` refuses for fold-level `--resume`. A mismatch
aborts the sweep and names the offending cells rather than re-running them
unprompted, because the remedy costs hours of GPU time and is the operator's
call to make.

Progress is mirrored to `outputs/reports/sweep_progress.json` while the sweep
runs, so its state can be inspected from another shell without touching the
console.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "experiments" / "representation_sweep"
RUNS = ROOT / "outputs" / "reports" / "runs"
PROGRESS = ROOT / "outputs" / "reports" / "sweep_progress.json"
CONSOLE_LOG = ROOT / "outputs" / "reports" / "sweep_console.log"
LOCK = ROOT / "outputs" / "reports" / ".sweep.lock"

# Canonical order: the five objectives share a feature cache within an arm, and
# the XGBoost placebo closes each arm because it is the cheapest cell.
OBJECTIVES = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine")
ARMS = ("int", "pct")
# Optional scale-placebo arm (see generate_representation_sweep.py --placebo).
# Not in the default plan: run it explicitly with `--arms pct_scaled` (or list
# all three). No tree control exists for it -- trees are invariant to monotone
# transforms, so the placebo XGB cell would duplicate the pct one.
PLACEBO_ARM = "pct_scaled"


def cells(arms=ARMS):
    """(config_stem, run_name) for every cell, grouped by representation arm."""
    out = []
    for arm in arms:
        for obj in OBJECTIVES:
            out.append((f"mlp_{obj}__x_{arm}", f"repr_mlp_{obj}__x_{arm}"))
        if arm != PLACEBO_ARM:
            out.append((f"xgb_ranknet__x_{arm}", f"repr_xgb_ranknet__x_{arm}"))
    return out


@contextlib.contextmanager
def single_instance():
    """Refuse to start while another driver is running.

    Every cell writes the SAME feature/label/forward-return cache, so two
    concurrent drivers would interleave writes to one set of parquets while
    each holds its own multi-GB copy of the daily panel. The lock is an
    OS-level advisory lock on an open handle, so it is released automatically
    if the driver is killed -- a stale lock file can never block a later run.

    Note for anyone reading the process list: on Windows the venv's
    `python.exe` is a redirector that spawns the base interpreter as a child
    and waits, so ONE sweep shows up as two `run_sweep.py` processes (and two
    `run_backtest.py` processes) under different interpreter paths. That is
    normal; the child runs against the venv's site-packages.
    """
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    handle = open(LOCK, "a+", encoding="utf-8")
    try:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise SystemExit(
                    f"another sweep is already running (lock held on {LOCK}).\n"
                    "Stop it before starting a second one -- concurrent drivers "
                    "corrupt the shared feature cache and exhaust memory."
                )
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise SystemExit(f"another sweep is already running (lock held on {LOCK}).")
        (LOCK.with_suffix(".lock.info")).write_text(
            json.dumps({"pid": os.getpid(), "python": sys.executable,
                        "started_utc": datetime.now(timezone.utc).isoformat()}, indent=2),
            encoding="utf-8")
        yield
    finally:
        with contextlib.suppress(Exception):
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def _interpreter_banner() -> str:
    """The interpreter actually running the cells, and whether it has CUDA.

    Recorded because a sweep launched from a shell without the venv on PATH
    silently ran on a different interpreter with a different torch build.
    """
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
        torch_desc = f"torch {torch.__version__} -> {gpu}"
    except Exception as exc:                      # pragma: no cover - env probe
        torch_desc = f"torch unavailable ({exc})"
    return f"python {sys.version.split()[0]} at {sys.executable}\n{torch_desc}"


def _is_complete(run_dir: Path) -> bool:
    """A cell counts as done when it wrote a summary under the CRSP source.

    Answers "did this cell finish", not "did it finish under the specification
    about to be run" -- that second question is `_spec_mismatches`, and both
    must pass before a cell is skipped.
    """
    summary = run_dir / "summary.json"
    meta = run_dir / "metadata.json"
    if not (summary.exists() and meta.exists()):
        return False
    try:
        source = json.loads(meta.read_text(encoding="utf-8")).get(
            "resolved_config", {}).get("paths", {}).get("data_source")
    except Exception:
        return False
    return source == "crsp_parquet"


IDENTITY_KEYS = ("config_hash", "cache_signature_hash")
_IDENTITY_MARKER = "CELL_IDENTITY "


def _cell_identity(cfg: Path) -> dict[str, str]:
    """The identity hashes `run_backtest.py` would stamp for this cell today.

    Computed in a fresh interpreter, and deliberately by calling run_backtest's
    own functions rather than reimplementing them: `src.config` resolves
    LMOM_CONFIG once at import, so one process holds exactly one cell
    specification, and any reimplementation here would drift from the hashes
    actually written into metadata.json. Costs about a second per cell and runs
    only for cells that are candidates for skipping.
    """
    # The two digests cannot see the training and evaluation code: `config_hash`
    # covers the resolved configuration and `cache_signature_hash` the cache
    # BUILDER modules, but a change to backtest.py, model_mlp.py or
    # run_backtest.py itself moves every score the cell produces while leaving
    # both untouched -- which is the protocol mixing this guard exists to
    # refuse. `code_hashes` closes that gap: one AST hash per module a cell's
    # output can depend on, docstrings stripped, so a comment cannot mark a
    # finished cell stale and a real edit still does.
    #
    # `source_hashes` is carried too, byte-exact, for cells written before
    # `code_hashes` existed. Only `.py` entries are compared there:
    # `_source_hashes` also stamps every configs/**/*.yaml, and the generator
    # rewrites all of those on each run, so including them would flag every
    # completed cell whenever any unrelated arm is regenerated.
    probe = (
        "import json, run_backtest as rb\n"
        "src = {k: v for k, v in rb._source_hashes().items() if k.endswith('.py')}\n"
        "print('" + _IDENTITY_MARKER + "' + json.dumps({"
        "'config_hash': rb._json_hash(rb._resolved_config()),"
        "'cache_signature_hash': rb._json_hash(rb._cache_signature()),"
        "'code_hashes': rb._code_hashes(),"
        "'source_hashes': src}))\n"
    )
    env = dict(os.environ)
    env["LMOM_CONFIG"] = str(cfg)
    proc = subprocess.run(
        [sys.executable, "-c", probe], cwd=str(ROOT), env=env,
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if proc.returncode == 0:
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(_IDENTITY_MARKER):
                return json.loads(line[len(_IDENTITY_MARKER):])
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
    raise SystemExit(
        f"cannot resolve the specification of {cfg.name} (exit {proc.returncode}), "
        "so its finished run cannot be verified as current.\n  "
        + "\n  ".join(tail)
    )


def _spec_mismatches(run_dir: Path, cfg: Path, *, fast: bool) -> list[str]:
    """Why a finished cell does NOT match the specification about to be run.

    Empty list means the stored run is current and may be skipped.
    """
    try:
        meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    except Exception as exc:
        return [f"metadata.json unreadable ({exc})"]

    # Checked first because it is free and already decisive: --fast cells are
    # single-seed smoke tests explicitly not fit for thesis numbers, so keeping
    # them inside a full-ensemble sweep is the cheapest way to publish the
    # wrong estimator.
    old_fast = (meta.get("args") or {}).get("fast")
    if old_fast is not None and bool(old_fast) != bool(fast):
        return [f"--fast: recorded {bool(old_fast)}, this sweep {bool(fast)}"]

    # Two directories for one cell is itself an unresolved provenance state:
    # run_backtest suffixes a colliding run to `<name>_2`, this guard reads the
    # canonical name, and aggregate_sweep resolves the SAME cell to the highest
    # suffix. Verifying one directory while a consumer reads another proves
    # nothing, so refuse instead of picking a winner.
    siblings = sorted(p.name for p in run_dir.parent.glob(f"{run_dir.name}_*")
                      if p.is_dir() and p.name[len(run_dir.name) + 1:].isdigit())
    if siblings:
        return [f"a re-run of this cell also exists ({', '.join(siblings)}); "
                f"reporting scripts disagree about which directory is the cell"]

    if not cfg.exists():
        return [f"config no longer exists: {cfg}"]
    identity = _cell_identity(cfg)
    out = []
    # Prefer the AST digest, which ignores comments and covers only the modules
    # a cell's output can depend on. Cells written before it exists fall back to
    # the byte hashes, restricted to the same module set so a reporting-only
    # edit cannot condemn them either.
    old_code, new_code = meta.get("code_hashes") or {}, identity.get("code_hashes") or {}
    if old_code and new_code:
        moved = sorted(k for k in set(old_code) | set(new_code)
                       if old_code.get(k) != new_code.get(k))
        label = "pipeline code changed since the run"
    else:
        scope = set(new_code)
        old_src = meta.get("source_hashes") or {}
        new_src = identity.get("source_hashes") or {}
        keys = {k for k in set(old_src) | set(new_src) if k.endswith(".py")}
        if scope:
            keys &= scope
        moved = sorted(k for k in keys if old_src.get(k) != new_src.get(k))
        label = ("pipeline files changed since the run (byte comparison: this cell "
                 "predates the code digest)")
    if moved:
        shown = ", ".join(moved[:4]) + (f" (+{len(moved) - 4} more)" if len(moved) > 4 else "")
        out.append(f"{label}: {shown}")
    for key in IDENTITY_KEYS:
        old, new = meta.get(key), identity[key]
        if old is None:
            out.append(f"{key}: absent from metadata.json (run predates the identity stamp)")
        elif old != new:
            out.append(f"{key}: recorded {old}, current config {new}")
    return out


def _non_finite_scores(run_dir: Path) -> dict | None:
    """The cell's non-finite score report, or None when every score is finite.

    A NaN score is never benign: the model diverged, a seed poisoned the
    rank-sum ensemble, or a feature row arrived empty. The portfolio cannot
    rank such a name, so it is dropped from selection and the traded
    cross-section silently shrinks. run_backtest records the count; the sweep
    is where an operator will actually see it.
    """
    try:
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    report = summary.get("score_finiteness") or {}
    return report if int(report.get("n_non_finite", 0) or 0) > 0 else None


def _write_progress(state: dict) -> None:
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:d}h{(s % 3600) // 60:02d}m{s % 60:02d}s"


def run_cell(stem: str, run_name: str, args, log_fh) -> tuple[int, float]:
    """Run one cell to completion, echoing its output to console and log."""
    cfg = CONFIG_DIR / f"{stem}.yaml"
    if not cfg.exists():
        raise FileNotFoundError(f"missing sweep config: {cfg}")

    env = dict(os.environ)
    env["LMOM_CONFIG"] = str(cfg)
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [sys.executable, "run_backtest.py", "--run-name", run_name]
    if args.fast:
        cmd.append("--fast")

    t0 = time.time()
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\n")
        print(f"  | {line}", flush=True)
        log_fh.write(line + "\n")
        log_fh.flush()
    code = proc.wait()
    return code, time.time() - t0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", nargs="*", default=list(ARMS),
                   choices=list(ARMS) + [PLACEBO_ARM],
                   help="restrict to these representation arms (default: int, pct; "
                        "pass pct_scaled explicitly to run the scale-placebo cells)")
    p.add_argument("--fast", action="store_true",
                   help="single-seed cells; for smoke-testing the plumbing, NOT for thesis numbers")
    p.add_argument("--force", action="store_true",
                   help="re-run cells that already completed")
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan and exit")
    p.add_argument("--no-aggregate", action="store_true",
                   help="skip scripts/aggregate_sweep.py at the end")
    args = p.parse_args()

    plan = cells(tuple(args.arms))
    plan_names = {r for _, r in plan}
    # `--arms` restricts what is TRAINED, never what is verified. The cells left
    # out of the plan do not sit idle: aggregate_sweep -- which this driver
    # launches itself when the arms are the default pair -- resolves the placebo
    # cells off disk and publishes the scale and shape-matched contrasts from
    # them, and build_result_tables reads them by name. Verifying only the
    # planned cells would leave exactly those books mixable, which is the
    # failure this guard exists to refuse. So the census is every cell any
    # consumer can reach.
    census = cells((*ARMS, PLACEBO_ARM)) if not args.force else []
    finished = [(s, r) for s, r in census if _is_complete(RUNS / r)]
    if finished:
        print(f"verifying {len(finished)} completed cell(s) against the current "
              f"specification ...", flush=True)
    stale = []
    for stem, run_name in finished:
        why = _spec_mismatches(RUNS / run_name, CONFIG_DIR / f"{stem}.yaml", fast=args.fast)
        if why:
            stale.append((run_name, why, run_name in plan_names))
    finished_names = {r for _, r in finished}
    todo = [(s, r) for s, r in plan if r not in finished_names]
    done_already = len(plan_names & finished_names) - sum(1 for _, _, in_plan in stale if in_plan)

    print("=" * 78)
    print(f"REPRESENTATION SWEEP  |  {len(plan)} cells, {len(todo)} to run"
          + (f", {done_already} already complete" if done_already else "")
          + (f", {len(stale)} STALE" if stale else ""))
    print(f"arms: {', '.join(args.arms)}   mode: {'FAST (1 seed)' if args.fast else 'full ensemble'}")
    print(_interpreter_banner())
    print("=" * 78)
    stale_names = {r for r, _, _ in stale}
    for i, (stem, run_name) in enumerate(plan, 1):
        mark = "STALE" if run_name in stale_names else " done" if (stem, run_name) not in todo else "     "
        print(f"  [{mark}] {i:2d}. {run_name}")
    print("=" * 78, flush=True)

    if stale:
        # Mixing needs BOTH halves: some cell trained under today's code while
        # another is reused from an older one. With nothing left to train there
        # is no second protocol to mix in -- every reported book comes from the
        # stored set, and the paired contrast stays internally consistent. The
        # drift is still real and still printed; it is a provenance fact about
        # the artefacts, not a reason to refuse a sweep that will train nothing.
        would_mix = bool(todo)
        banner = "!" if would_mix else "-"
        print(banner * 78)
        if would_mix:
            print("ABORTING: finished cells were produced under a different specification,")
            print(f"and {len(todo)} cell(s) would be trained under the current one.")
        else:
            print("NOTE: every finished cell predates the current code. Nothing will be")
            print("trained, so no second protocol enters the sweep and the stored set is")
            print("used as it stands.")
        for run_name, why, in_plan in stale:
            # Out-of-plan offenders are named explicitly: they are invisible in
            # the listing above, and an operator who deletes only the cells they
            # can see would hit the same abort again.
            print(f"  {run_name}" + ("" if in_plan else "   [outside --arms, but read by the reporting layer]"))
            for reason in why:
                print(f"      - {reason}")
        print("")
        if would_mix:
            print("Skipping them would mix protocols inside one sweep: the paired arm")
            print("contrast would compare books trained under two different rules, and")
            print("nothing downstream can detect it afterwards.")
            print("Re-run the listed cells (delete their run directories under")
            print(f"{RUNS}), or re-run every cell with --force.")
            print("!" * 78, flush=True)
            return 1
        print("To rebuild them under the current code instead, delete their run")
        print(f"directories under {RUNS}, or re-run every cell with --force.")
        print(banner * 78, flush=True)

    if args.dry_run:
        return 0
    if not todo:
        print("nothing to do.")
        return 0

    with single_instance():
        return _execute(todo, args)


def _execute(todo, args) -> int:
    CONSOLE_LOG.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    state = {
        "started_utc": started.isoformat(),
        "fast": args.fast,
        "arms": list(args.arms),
        "total": len(todo),
        "completed": [],
        "failed": [],
        "current": None,
    }
    _write_progress(state)

    # Every cell shares one panel, one feature cache and one configuration, so
    # two consecutive failures mean a systemic fault (bad cache, missing file,
    # exhausted memory) rather than a cell-specific one. Marching through the
    # remaining sixteen re-runs the same failure for hours and buries the first
    # traceback, so stop and surface it instead.
    ABORT_AFTER_CONSECUTIVE_FAILURES = 2
    consecutive_failures = 0

    t_sweep = time.time()
    with CONSOLE_LOG.open("a", encoding="utf-8") as log_fh:
        log_fh.write(f"\n\n===== sweep started {started.isoformat()} =====\n")
        for i, (stem, run_name) in enumerate(todo, 1):
            run_dir = RUNS / run_name
            if run_dir.exists() and not _is_complete(run_dir):
                # Leftovers from a crashed attempt: clear them so the cell keeps
                # its canonical name instead of landing in `<name>_2`.
                print(f"  (removing incomplete {run_dir.name} from an earlier attempt)")
                shutil.rmtree(run_dir)
            elif run_dir.exists() and args.force:
                shutil.rmtree(run_dir)

            head = f"[{i}/{len(todo)}] {run_name}"
            print(f"\n{'-' * 78}\n{head}   started {datetime.now().strftime('%H:%M:%S')}\n{'-' * 78}",
                  flush=True)
            log_fh.write(f"\n----- {head} -----\n")

            state["current"] = run_name
            _write_progress(state)

            code, elapsed = run_cell(stem, run_name, args, log_fh)

            if code == 0 and _is_complete(run_dir):
                bad = _non_finite_scores(run_dir)
                print(f"[OK]   {run_name}  ({_hms(elapsed)})", flush=True)
                entry = {"cell": run_name, "seconds": round(elapsed, 1)}
                if bad:
                    # Loud at the cell boundary as well as in the run log: the
                    # per-cell log is millions of lines and a warning inside it
                    # is invisible in practice.
                    msg = (f"[WARN] {run_name}: {bad['n_non_finite']} NON-FINITE SCORE(S) "
                           f"across {bad.get('n_dates_affected', 0)} rebalance date(s) "
                           f"(worst {bad.get('worst_date')}: {bad.get('worst_date_count')}). "
                           f"Those names could not be ranked and were excluded from "
                           f"selection; the cross-section for those dates is smaller "
                           f"than intended.")
                    print(msg, flush=True)
                    log_fh.write(msg + "\n")
                    entry["non_finite_scores"] = bad
                    state.setdefault("nan_score_cells", []).append(run_name)
                state["completed"].append(entry)
                consecutive_failures = 0
            else:
                why = f"exit code {code}" if code else "no summary.json written"
                print(f"[FAIL] {run_name}  ({_hms(elapsed)}) -- {why}", flush=True)
                state["failed"].append({"cell": run_name, "seconds": round(elapsed, 1), "why": why})
                consecutive_failures += 1
            state["current"] = None
            state["elapsed_total"] = round(time.time() - t_sweep, 1)
            _write_progress(state)

            if consecutive_failures >= ABORT_AFTER_CONSECUTIVE_FAILURES:
                msg = (f"aborting: {consecutive_failures} consecutive failures "
                       f"({len(todo) - i} cells not attempted). "
                       f"The fault is shared, not cell-specific -- see the traceback above.")
                print("\n" + "!" * 78 + f"\n{msg}\n" + "!" * 78, flush=True)
                log_fh.write(msg + "\n")
                state["aborted"] = msg
                state["not_attempted"] = [r for _, r in todo[i:]]
                _write_progress(state)
                break

    total = time.time() - t_sweep
    print("\n" + "=" * 78)
    print(f"SWEEP FINISHED in {_hms(total)}  |  {len(state['completed'])} ok, {len(state['failed'])} failed")
    for f in state["failed"]:
        print(f"   FAILED: {f['cell']} ({f['why']})")
    nan_cells = state.get("nan_score_cells") or []
    if nan_cells:
        # Repeated at the very end because a warning printed hours earlier, in
        # the middle of a cell, will not be seen.
        print("!" * 78)
        print(f"NON-FINITE SCORES in {len(nan_cells)} cell(s): {', '.join(nan_cells)}")
        print("Those name-dates could not be ranked and were excluded from selection,")
        print("so the traded cross-section is smaller than intended on the affected")
        print("dates. See `score_finiteness` in each cell's summary.json. Do not")
        print("publish these cells before establishing why the scores were not finite.")
        print("!" * 78)
    print("=" * 78, flush=True)

    if state["failed"]:
        print("aggregation skipped: not every cell completed.", flush=True)
        return 1

    if not args.no_aggregate and set(args.arms) == set(ARMS) and not args.fast:
        print("\nrunning scripts/aggregate_sweep.py ...", flush=True)
        rc = subprocess.call([sys.executable, "scripts/aggregate_sweep.py"], cwd=str(ROOT))
        if rc != 0:
            print(f"aggregation failed (exit {rc})", flush=True)
            return rc
    elif args.fast:
        print("\naggregation skipped: --fast cells are not thesis numbers.", flush=True)

    state["finished_utc"] = datetime.now(timezone.utc).isoformat()
    _write_progress(state)
    return 0


if __name__ == "__main__":
    sys.exit(main())

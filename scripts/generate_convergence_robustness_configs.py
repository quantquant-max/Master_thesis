"""Generate the convergence-matched robustness configs.

The primary protocol trains every MLP cell for a fixed ten epochs, which makes
cells exactly comparable but leaves the operating point arbitrary: under a
scale difference between representation arms there is no neutral budget. This
robustness spec answers the complementary question -- what happens when each
cell trains to its OWN validation optimum? -- for every objective on every arm:

    cm_mlp_{ranknet, lambdarankic, margin, soft_spearman, rankcosine}__x_{pct, int}

and, with ``--placebo``, the scale-control arm as well:

    cm_mlp_{...}__x_pct_scaled

The full grid matters because the headline contrast decomposes into a scale
term and a shape term at matched scale, and the scale term is the one whose
proposed mechanism IS input magnitude interacting with the training budget.
A control that covers the total but not that component leaves the majority of
the effect undefended against the under-training objection. Covering all five
objectives rather than a pairwise pair matters for the same reason: the
objectives differ in gradient magnitude (``lambdarank_ic`` sums over sampled
pairs and is orders of magnitude larger than the averaged losses), so
convergence speed is not a property the two pairwise cells can stand in for.

The stopping rule is the one-SE rule, not a raw argmin: the probe records the
validation Rank-IC curve with per-epoch standard errors, and the selected
round is the LONGEST epoch statistically indistinguishable from the optimum
(see `model_mlp.one_se_epoch`). That guards against the validation noise that
makes a third of raw argmins land on epoch 1-2. There is no floor, so the
selection binds.

If the contrast survives at both operating points (fixed budget AND
convergence-matched), the objection that the budget favoured one arm is dead
in both directions. If it flips, the effect is an optimisation artifact.

Each config is derived from the corresponding sweep cell and differs from it
only inside ``model.mlp``: ``training_schedule`` flips to
``convergence_matched``, ``fixed_epochs`` is removed, and the probe bounds
(``epochs``, ``patience``) are restored. This is asserted, not assumed.

The placebo arm is all-or-nothing and mirrors the sweep generator: its sweep
templates only exist when that generator ran with ``--placebo``, so passing the
flag here without having passed it there is a hard error rather than a silent
partial grid.

Run:  python scripts/generate_convergence_robustness_configs.py [--placebo]
Then: python scripts/run_convergence_robustness.py
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SWEEP_DIR = ROOT / "configs" / "experiments" / "representation_sweep"
OUT_DIR = ROOT / "configs" / "experiments" / "convergence_robustness"

OBJECTIVES = ("ranknet", "lambdarankic", "margin", "soft_spearman", "rankcosine")
ARMS = ("pct", "int")
PLACEBO_ARM = "pct_scaled"

# Probe bounds. The ceiling is permissive (the largest round ever selected in
# the observed sweeps was 40) and patience matches the retired probe protocol.
PROBE_EPOCHS = 60
PROBE_PATIENCE = 10

# The exact set of model.mlp keys allowed to differ from the sweep template.
CHANGED_KEYS = {"training_schedule", "fixed_epochs", "epochs", "patience"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--placebo", action="store_true",
                        help="also emit the scale-control arm (pct_scaled); requires "
                             "the sweep generator to have run with --placebo")
    args = parser.parse_args()

    arms = ARMS + ((PLACEBO_ARM,) if args.placebo else ())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in OUT_DIR.glob("*.yaml"):
        path.unlink()

    written = []
    for obj in OBJECTIVES:
        for arm in arms:
            template_path = SWEEP_DIR / f"mlp_{obj}__x_{arm}.yaml"
            if not template_path.exists():
                raise FileNotFoundError(
                    f"missing sweep template: {template_path}"
                    + (" -- the placebo arm is all-or-nothing; run "
                       "generate_representation_sweep.py --placebo first"
                       if arm == PLACEBO_ARM else ""))
            base = yaml.safe_load(template_path.read_text(encoding="utf-8"))

            cfg = copy.deepcopy(base)
            mlp = cfg["model"]["mlp"]
            mlp["training_schedule"] = "convergence_matched"
            mlp.pop("fixed_epochs", None)
            mlp["epochs"] = PROBE_EPOCHS
            mlp["patience"] = PROBE_PATIENCE

            out = OUT_DIR / f"cm_mlp_{obj}__x_{arm}.yaml"
            out.write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
            written.append(out)

            # Assert the docstring's claim: identical to the sweep cell except
            # the declared model.mlp keys.
            got = yaml.safe_load(out.read_text(encoding="utf-8"))
            for section in set(base) | set(got):
                if section == "model":
                    continue
                if base.get(section) != got.get(section):
                    raise AssertionError(f"{out.name}: section {section!r} drifted from template")
            base_model = {k: v for k, v in base["model"].items() if k != "mlp"}
            got_model = {k: v for k, v in got["model"].items() if k != "mlp"}
            if base_model != got_model:
                raise AssertionError(f"{out.name}: model block drifted outside mlp")
            diff = {k for k in set(base["model"]["mlp"]) | set(got["model"]["mlp"])
                    if base["model"]["mlp"].get(k) != got["model"]["mlp"].get(k)}
            if not diff <= CHANGED_KEYS:
                raise AssertionError(
                    f"{out.name}: unexpected model.mlp drift {sorted(diff - CHANGED_KEYS)}")

    for p in written:
        print(f"wrote {p.relative_to(ROOT)}")
    print(f"\n{len(written)} configs ({len(OBJECTIVES)} objectives x {len(arms)} arms); "
          f"each differs from its sweep cell only in model.mlp {sorted(CHANGED_KEYS)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

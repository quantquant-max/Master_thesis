"""Generate the linear-benchmark sweep configs from the neural templates.

The linear benchmark is only interpretable if it differs from the neural cells
in the model block and nowhere else. Deriving each config from the corresponding
``mlp_ranknet__x_<arm>.yaml`` and replacing exactly one top-level key guarantees
that: the universe, label, feature surface, splits, backtest rules and paths are
copied rather than restated, so they cannot drift apart from the cells the
benchmark is meant to anchor.

Run:  python scripts/generate_linear_benchmark_configs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "experiments" / "representation_sweep"
ARMS = ("pct", "int")

#: Penalty path for the elastic net. Spans four orders of magnitude so the
#: selected value is interior rather than pinned at an endpoint; the selection
#: is made on validation Rank IC, the criterion the tree benchmark already uses.
ALPHAS = [1.0e-5, 3.0e-5, 1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2]

ESTIMATORS = {
    "lin_ols": {
        "estimator": "ols",
        "target_rank_mode": "gaussian",
    },
    "lin_enet": {
        "estimator": "elastic_net",
        "target_rank_mode": "gaussian",
        "alphas": ALPHAS,
        "l1_ratio": 0.5,
        "max_iter": 5000,
        # 1e-3 on a standardised design: the model is scored by the ORDERING of
        # its predictions, and coefficient moves below this tolerance do not
        # reorder a thousand-name cross-section. A tighter 1e-4 costs a large
        # multiple of the runtime on a design this collinear and buys nothing
        # the rank IC can see.
        "tol": 1.0e-3,
    },
}


def main() -> int:
    written = []
    for arm in ARMS:
        template = CONFIG_DIR / f"mlp_ranknet__x_{arm}.yaml"
        if not template.exists():
            raise FileNotFoundError(f"missing template: {template}")
        base = yaml.safe_load(template.read_text(encoding="utf-8"))

        for stem, linear_params in ESTIMATORS.items():
            cfg = dict(base)
            # Replace the model block wholesale. Seeds collapse to one because
            # the estimator is deterministic -- carrying five would imply a
            # dispersion that does not exist and would cost five identical fits.
            cfg["model"] = {
                "ensemble_method": "score",
                "kind": "linear",
                "linear": dict(linear_params),
                "seeds": [0],
            }
            out = CONFIG_DIR / f"{stem}__x_{arm}.yaml"
            out.write_text(
                yaml.safe_dump(cfg, sort_keys=True, default_flow_style=False),
                encoding="utf-8",
            )
            written.append(out)

    # Assert the invariant the module docstring claims: model is the only
    # top-level key that differs from the template.
    for arm in ARMS:
        base = yaml.safe_load(
            (CONFIG_DIR / f"mlp_ranknet__x_{arm}.yaml").read_text(encoding="utf-8")
        )
        for stem in ESTIMATORS:
            got = yaml.safe_load(
                (CONFIG_DIR / f"{stem}__x_{arm}.yaml").read_text(encoding="utf-8")
            )
            differing = {k for k in set(base) | set(got) if base.get(k) != got.get(k)}
            if differing != {"model"}:
                raise AssertionError(
                    f"{stem}__x_{arm}.yaml differs from its template in "
                    f"{sorted(differing)}; expected {{'model'}} only"
                )

    for p in written:
        print(f"wrote {p.relative_to(ROOT)}")
    print(f"\n{len(written)} configs; verified to differ from their templates "
          f"in the model block alone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

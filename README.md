# Neural Learning-to-Rank Thesis Repository

This repository contains the executable pipeline for the master's thesis
**Ranks into Returns: Neural Learning-to-Rank for Equity Selection under
Real-World Frictions** (HEC Lausanne). It holds exactly the code,
configuration, and manuscript that produce the reported results.

The empirical design is a controlled feature-representation experiment on one
fixed MLP surface. Every characteristic is reduced to its within-date rank; the
treatment is the numerical encoding of that rank:

- `pct` — centred percentile ranks
- `int` — inverse-normal (normal-score) ranks
- `pct_scaled` — the scale-control arm: percentile shape at inverse-normal
  scale (×√12), which splits the headline contrast into a scale term and a
  shape term at matched scale

**Config naming caveat:** inside the YAML configs the centred percentile is
the mode string `gaussian` — a legacy name (`src/rank_transforms.py`); the
inverse-normal encoding is the explicit `normal_score`, and the scale-matched
arm is `centered_scaled`. So the `pct` arm's config reads
`model_feature_mode: gaussian`, and `target_rank_mode: gaussian` in every
arm means the target is the centred percentile. Do not rename the mode —
it participates in config hashes, cache identity, and the feature cache's
column prefixes.

Five neural ranking objectives are trained under both arms (RankNet,
LambdaRankIC, margin ranking, Soft-Spearman, RankCosine), alongside two control
families per arm that are invariant, or nearly so, to the encoding: an XGBoost
`rank:pairwise` ranker and two linear anchors (OLS and elastic net) on the same
144 characteristics. Uniform sampled pairs (budget 32,768) and full-query
listwise training are fixed throughout; the training target is the centred
percentile encoding in every cell, so the contrast runs through the feature
channel alone.

The primary endpoint is the pooled paired difference in annualised Sharpe ratio
between the arms (the shape contrast), tested with Ledoit–Wolf HAC delta-method
standard errors and a studentised circular block bootstrap that resamples
months once across all objectives. Per-objective contrasts are secondary,
Romano–Wolf stepdown adjusted. Exploratory families are Benjamini–Hochberg
labelled as such.

## Repository layout

```text
configs/
  active.yaml           Default config = the headline sweep cell (LambdaRankIC, int arm)
  templates/            Self-contained base templates consumed by the generator
  experiments/representation_sweep/   16 generated cell configs, 21 with --placebo
  experiments/convergence_robustness/ 10 generated CM configs, 15 with --placebo
src/                    Data, features, labels, splits, models, losses, backtest,
                        evaluation, metrics, statistical inference
scripts/                Config generation + verification, sweep drivers, replay,
                        aggregation, tables, figures
tests/                  Test suite (ingestion, losses, costs, inference, guards)
thesis/master_thesis/   LaTeX source, generated tables and figures
data/                   Input manifest + bridge provenance record (the bridge
                        parquet itself is rebuilt locally, not shipped)
outputs/                Runtime caches (untracked) and the frozen reporting
                        tier (tracked): run directories + cross-run reports
artifacts/              SHA256SUMS.txt -- the provenance freeze the
                        repository validator re-verifies; CODE_PROVENANCE.txt
                        -- whether the shipped code produced the shipped cells
```

## Environment

From PowerShell in the repository root:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

CUDA is required by the frozen configs (`gpu.enabled: on`). Set it to `auto` or
`off` only for a deliberate non-identical CPU run. MiKTeX (or any distribution
providing `pdflatex` and `bibtex`) is required only to rebuild the manuscript.

Raw input locations are documented in [data/README.md](data/README.md). The
configs resolve the private `Desktop/Data` directory without copying licensed
data into the repository.

## Validate the design

```powershell
& .\.venv\Scripts\python.exe .\scripts\generate_representation_sweep.py --placebo
& .\.venv\Scripts\python.exe .\scripts\generate_linear_benchmark_configs.py
& .\.venv\Scripts\python.exe .\scripts\generate_convergence_robustness_configs.py --placebo
& .\.venv\Scripts\python.exe .\scripts\verify_representation_sweep.py
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe .\scripts\_validate_repository.py
```

`--placebo` is required on both generators. Omitting it is a deliberate
reduction to the 16-cell sweep: the representation generator *deletes* any
`pct_scaled` config it finds, and those five cells carry the scale-versus-shape
identification. The convergence-robustness generator derives its cells from the
sweep configs, so it must run after the representation generator and with the
same flag.

Generated cell configs must never be edited by hand. Change the templates or
the generator, regenerate, and rerun the verifier. The verifier asserts that
only the representation axis varies across cells, that every stamped invariant
(CRSP paths, execution conventions, pair budget, ensemble method) is present,
and that the linear cells differ from their neural template in the model block
alone.

`pytest -q` checks the code and, through the economic gate in
`tests/test_run_artifacts.py`, the shipped run artifacts — the run
directories now ship, so the gate asserts on a fresh clone too. It skips
only when `outputs/reports/runs/` has been emptied for a from-scratch
retrain; re-run it once training has repopulated the runs:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q .\tests\test_run_artifacts.py
```

## Full reproduction

One command reproduces everything the manuscript reports:

```powershell
& .\.venv\Scripts\python.exe .\scripts\run_thesis.py
```

The modes live in [configs/sweep.yaml](configs/sweep.yaml) — whether the
scale-control cells, the convergence-matched robustness cells, and the linear
anchors are included, whether completed cells are skipped, and whether the
reporting layer runs at the end. `--dry-run` prints the plan without executing
it.

The chain is thirty steps: regenerate + verify every cell config; check the
data-side invariants before anything trains on the panel (panel integrity and
the return cross-check through an independent DuckDB implementation, the
delisting policy against the vendor archive, pre-imputation feature quality);
train all enabled cell families (each through its own restartable driver —
completed cells are skipped, crashed leftovers cleared, cells grouped by
representation arm so the feature cache is built once per arm); then the full
reporting layer:
cross-run aggregation and paired inference, replayed evaluation surfaces
(every width × scheme × gross/entry/net cell and both legs), the gross-to-net
cost bridge, leg decomposition, capacity analysis, ordering tables, seed
uncertainty, every chapter table, and every figure. Any failing step stops
the chain with a non-zero exit.

Every MLP cell trains on the fixed 10-epoch schedule (the budget is the rule;
nothing is selected). The convergence-robustness family re-runs all five
objectives on all three arms, each cell trained to its own validation optimum
under a one-SE rule, so the contrast and its scale and shape components are
each measured at a second operating point. The scale-control arm (percentile
shape at inverse-normal scale) is what makes that decomposition possible.

The individual drivers and reporting scripts remain runnable on their own
(`run_sweep.py`, `run_linear_benchmark.py`, `run_convergence_robustness.py`,
`aggregate_sweep.py`, `replay_evaluation.py`, `build_*.py`,
`seed_uncertainty.py`, `gen_feature_appendix.py`) — `run_thesis.py` only
sequences them. The manuscript is then compiled from
`thesis/master_thesis/main.tex` with `pdflatex` + `bibtex`.

## Cost model: trained gross, priced at replay

Every model is trained and scored **gross**, deliberately: the per-cell
backtest configs zero the charged-cost stack (`apply_tx_costs: false`,
`impact_coef_sigma: 0.0`, `financing_spread_bps_yr: 0.0`,
`hard_to_borrow_bps_yr: 0.0`), and the resolved config stamped into each
run's `metadata.json` therefore records zeros for those fields. Scores are
frozen once and every execution regime is a replay of the same frozen
scores, so a gross-versus-net difference is attributable to the cost stack
alone and never to a different fit.

The charged stack lives in the replay layer: `replay_evaluation.py` prices
the frozen scores through `src/evaluation.py`, whose parameterisation is the
module constants at the top of that file (`REALISTIC` and, for the
component-by-component bridge, `COST_COMPONENTS`) — volatility-scaled
square-root impact with κ = 0.5, the name's half quoted spread plus a 2 bp
commission floor, 50 bp general-collateral borrow with a 200 bp
hard-to-borrow premium below $20M ADV, and a 100 bp financing spread on
gross leverage above one. These mirror manuscript **Table 4.5 row for row**;
that table is the normative statement of the parameterisation, and the
calibration notes beside the constants cite the sources.

**Audit note:** reconciling a run's `metadata.json` against the net results
of chapters 7-8 will show zeroed cost fields beside nonzero charged costs.
That is the two-layer design above, not a discrepancy: the metadata records
the *training* configuration; the provenance of every net number is the
replay layer and Table 4.5. (Training with costs enabled is possible via
`backtest.apply_tx_costs`, but is deliberately not the thesis design — a
cost-aware fit would confound the representation contrast with the cost
response; cost-aware estimation is discussed as future work in chapter 9.)

## Output contract

Each training run writes one directory under `outputs/reports/runs/<cell>/`:
`scores.parquet`, `per_seed_scores.parquet`, `evaluation_series.parquet`,
`pnl.parquet`, `score_dispersion_by_date.parquet`, `summary.json`,
`metadata.json`, fold checkpoints, and the run log. Everything but the
per-seed bulk, the checkpoints, and the log is shipped (see
"Reproducibility boundaries"). Cross-run reports land in `outputs/reports/`
(`sweep_aggregate.json`, `results_inference.json`, tidy `table_*.parquet`) and
generated LaTeX assets in `thesis/master_thesis/tables/` and
`thesis/master_thesis/figures/`.

**Naming caveat for `results_inference.json`:** under `representation.*`,
the key `pooled_shape` and the per-objective `contrasts` hold the **total**
inverse-normal-minus-percentile contrast (+0.370 gross at the primary
endpoint) — "shape" there is a legacy name from before the decomposition
existed, and the embedded protocol string "1 pooled contrast (shape)" uses
it the same way. The decomposition's actual two steps live under
`controls.placebo.*`: `scale` (pct → scale-matched) and `shape_matched`
(scale-matched → int, the *shape step* the manuscript reports at +0.146
gross). Reading `pooled_shape` as the shape step makes the artifact appear
to disagree with the manuscript by a factor of 2.5; it does not. The same
two blocks in `summary.json` differ too: `evaluation.factor` is fitted on
the raw series and `factor_attribution` on the 15%-volatility-rescaled one
— identical t-statistics, coefficients scaled — and the manuscript quotes
the rescaled block.

## Reproducibility boundaries

The repository ships the pipeline **and** the frozen artifact tier it
produced. Everything under `outputs/reports/` that the manuscript's numbers
come from is tracked, and `artifacts/SHA256SUMS.txt` — written by
`scripts/_write_artifact_checksums.py` — records a SHA-256 for the runtime
code, every config, the test suite, the bridge provenance record, the
shipped reports tier, and the manuscript source with its generated tables,
figures, and `main.pdf`. `scripts/_validate_repository.py` re-verifies every
line, so "these are the artifacts the thesis cites" is checkable byte for
byte on a fresh clone, before any licensed input is available.

`artifacts/CODE_PROVENANCE.txt`, written by the same script, answers the
question the checksums cannot: whether the code shipping here is the code that
produced the shipped cells. Each run records a digest of the pipeline modules
it executed under -- the parsed AST with docstrings stripped, so a comment
cannot move it -- and the file reports, per cell, whether that digest still
matches. A cell recorded before the digest existed is listed as such rather
than claimed either way.

What ships per run directory (36 trained cells plus the evaluation-only
12-1 momentum benchmark under `outputs/reports/runs/`): `summary.json`,
`metadata.json`, `evaluation_series.parquet`, `scores.parquet`,
`pnl.parquet`, `score_dispersion_by_date.parquet`, and for the two XGBoost
cells the full `xgboost_diagnostics/` — fold importances and the per-seed
boosters the appendix C tree audit reads. Cross-run reports ship in full:
the inference and aggregation JSONs, the tidy `table_*` files, the 2025
episode forensics, the long-only comparison, ordering, capacity,
seed-uncertainty and feature-quality artifacts, and `sweep_console.log`,
the training console of the cited sweep.

Deliberately not shipped:

- `outputs/cache/` (~2.1 GB): every cache is derived from the licensed
  CRSP, Compustat, and IBES archives and is not redistributable. Caches are
  content-stamped — source-file stamps, config fields, and the SHA-256 of
  every builder module — and rebuild automatically on first use or any
  mismatch.
- `per_seed_scores.parquet` and the `_checkpoint/` fold state (~780 MB):
  regenerable only by retraining. Every analysis computed from them
  (`seed_uncertainty.json`, `seed_subset_*.parquet`) ships and is
  checksummed; when the per-seed vectors are absent,
  `scripts/seed_uncertainty.py` keeps those shipped artifacts with a logged
  note instead of failing the chain.
- Raw licensed data (see `data/README.md`), all logs except the sweep
  console, and transient lock/progress state.

An auditor has three levels, in increasing cost:

1. **Integrity, no data.** The "Validate the design" block above. With the
   freeze present the validator verifies every recorded checksum, and the
   test suite's economic gate asserts against the shipped run artifacts.
2. **Verification replay, data required.** `python scripts/run_thesis.py`
   with the default modes. `skip_existing: true` recognises the shipped run
   directories as complete, so training no-ops; the chain rebuilds the
   caches from the archives and re-executes the whole reporting layer from
   the frozen scores — every replayed evaluation surface, inference
   artifact, table, and figure. Hours, not GPU-days.
3. **Full retrain, data and CUDA required.** Delete `outputs/reports/runs/`
   and run the same command: every cell retrains from scratch and the
   per-seed tier reappears.

Further boundaries, for the record:

- Each run's `metadata.json` is stamped at training time and kept verbatim:
  it records the resolved config, the training machine's absolute paths and
  GPU/torch/CUDA identity, and the SHA-256 of the source tree as it then
  stood (the MANIFEST's post-run source-changes section enumerates the
  delta). Nothing reads those paths back at replay time, and rewriting
  stamped provenance would defeat its purpose. `--resume` refuses a run
  whose config or cache signature has changed.
- The data-audit pair `scripts/rebuild_cache.py` +
  `scripts/verify_rebuilt_pipeline.py` materialises the caches without
  training, then re-derives the panel's integrity invariants (return
  cross-check, opening-price provenance, delisting policy, universe size,
  feature surface) through an independent DuckDB implementation — the
  reason `duckdb` is pinned in `requirements.txt`.
  `scripts/validate_delisting_policy.py` reproduces chapter 3's
  delisting-return measurement and the carve-out policy wiring against the
  live panel. After a change to the traded-width grid alone,
  `scripts/refresh_width_grid.py` replays the frozen scores and rebuilds
  the width-indexed reports without retraining.
- `src/model_factory.py` is restricted to the three thesis families (MLP,
  XGBoost, linear); any other `model.kind` raises. Per-loss hyperparameter
  search is excluded by design: optimizer and architecture are held fixed
  across objectives.

## License

The code — `run_backtest.py`, `src/`, `scripts/`, `tests/`, `configs/` — is
released under the MIT License (see [LICENSE](LICENSE)). The manuscript and
its sources under `thesis/master_thesis/` and the frozen run artifacts under
`outputs/`, `artifacts/` and `data/` are copyright © 2026 Lucas Jaccard, all
rights reserved: provided for academic examination, citable, but not
redistributable. The private raw inputs (CRSP, Compustat, IBES, WRDS ratios)
are licensed data and are neither included nor covered by any of the above.

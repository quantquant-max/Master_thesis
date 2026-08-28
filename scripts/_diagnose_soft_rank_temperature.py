"""Diagnose the Soft-Spearman temperature.

The soft rank replaces the hard rank with a sum of sigmoids of pairwise score
differences. Too large a temperature leaves every pair in the near-linear region
of the sigmoid, so the soft rank collapses to an affine function of the score and
the objective drifts from Spearman towards Pearson. Too small a temperature
saturates the sigmoid and the gradient vanishes.

Three quantities are measured against the true rank on realistic cross-sections:
  fidelity   Spearman correlation between the soft rank and the true rank
  linearity  R^2 of a linear fit of the soft rank on the score (1.0 means the
             soft rank carries no rank information beyond the score itself)
  gradient   mean absolute gradient of the loss with respect to the scores
  surrogate  Spearman correlation between the soft loss and the true 1 - rho
             across score vectors of varying quality (the property that matters)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model_neural_common import soft_spearman_loss  # noqa: E402

# Appendix B quotes the tail-decile gradient shares from this diagnostic, so
# the run is persisted as an artifact rather than existing only as console
# output (the audit's L-1 finding: manuscript numbers with no file behind
# them). Everything below is synthetic and seeded -- no market data enters.
OUT_JSON = ROOT / "outputs" / "reports" / "soft_rank_temperature.json"

N = 1000
TEMPERATURES = (0.02, 0.05, 0.10, 0.25, 0.50, 1.00, 2.00)
N_DRAWS = 40
SEED = 20260803


def soft_rank(scores: torch.Tensor, tau: float) -> torch.Tensor:
    z = (scores - scores.mean()) / scores.std().clamp_min(1e-12)
    diff = z.unsqueeze(0) - z.unsqueeze(1)
    return 1.0 + torch.sigmoid(diff / tau).sum(dim=1)


def main() -> None:
    rng = np.random.default_rng(SEED)
    record: dict = {"n": N, "seed": SEED, "n_draws": N_DRAWS,
                    "metrics": [], "gradient_share_by_decile": []}
    print(f"cross-section size n = {N}\n")
    header = f"{'tau':>6} {'fidelity':>10} {'linearity':>10} {'grad':>12} {'surrogate':>11}"
    print(header)
    print("-" * len(header))

    # Target ranks: smaller value means better realized return, matching the module.
    truth = rng.standard_normal(N)
    target_ranks = torch.tensor(
        (-truth).argsort().argsort().astype(np.float64) + 1.0, dtype=torch.float32
    )

    for tau in TEMPERATURES:
        scores = torch.tensor(rng.standard_normal(N), dtype=torch.float32, requires_grad=True)

        r = soft_rank(scores.detach(), tau).numpy()
        true_rank = (-scores.detach().numpy()).argsort().argsort() + 1.0
        fidelity = abs(spearmanr(r, true_rank).statistic)

        s = scores.detach().numpy()
        linearity = float(np.corrcoef(r, s)[0, 1] ** 2)

        loss = soft_spearman_loss(scores, target_ranks, temperature=tau)
        loss.backward()
        grad = float(scores.grad.abs().mean())

        # Surrogate quality: does the soft loss track the true Spearman deficit?
        losses, deficits = [], []
        for _ in range(N_DRAWS):
            noise = rng.uniform(0.0, 3.0)
            candidate = -target_ranks.numpy() + rng.standard_normal(N) * noise * N / 6.0
            cand_t = torch.tensor(candidate, dtype=torch.float32)
            with torch.no_grad():
                losses.append(float(soft_spearman_loss(cand_t, target_ranks, temperature=tau)))
            deficits.append(1.0 - spearmanr(candidate, -target_ranks.numpy()).statistic)
        surrogate = spearmanr(losses, deficits).statistic

        print(f"{tau:>6.2f} {fidelity:>10.4f} {linearity:>10.4f} {grad:>12.3e} {surrogate:>11.4f}")
        record["metrics"].append({"tau": tau, "fidelity": float(fidelity),
                                  "linearity": linearity, "grad": grad,
                                  "surrogate": float(surrogate)})

    print("\nfidelity  : soft rank vs true rank (higher is better)")
    print("linearity : R^2 of soft rank on score; 1.0 means it degenerated to Pearson")
    print("grad      : mean |dloss/dscore|; too small means vanishing gradient")
    print("surrogate : soft loss vs true 1 - rho across candidates (higher is better)")

    # Where does the gradient go? For a decile strategy the economically relevant
    # question is whether the objective pushes on the traded tails or on the middle.
    print("\n\nshare of total |gradient| by predicted-score decile (1 = top decile)")
    buckets = 10
    head = f"{'tau':>6} " + " ".join(f"{i:>6}" for i in range(1, buckets + 1))
    print(head)
    print("-" * len(head))
    for tau in TEMPERATURES:
        scores = torch.tensor(rng.standard_normal(N), dtype=torch.float32, requires_grad=True)
        loss = soft_spearman_loss(scores, target_ranks, temperature=tau)
        loss.backward()
        g = scores.grad.abs().numpy()
        order = (-scores.detach().numpy()).argsort()
        shares = []
        for b in range(buckets):
            idx = order[b * N // buckets:(b + 1) * N // buckets]
            shares.append(g[idx].sum() / g.sum())
        print(f"{tau:>6.2f} " + " ".join(f"{s*100:>6.2f}" for s in shares))
        record["gradient_share_by_decile"].append(
            {"tau": tau, "shares": [float(s) for s in shares],
             "top_decile": float(shares[0]), "bottom_decile": float(shares[-1])})
    print("\nA flat profile spreads effort evenly across the cross-section.")
    print("A U-shaped profile concentrates it on the traded tails.")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

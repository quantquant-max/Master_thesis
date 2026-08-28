"""Where each representation arm places the first block on the activation curve.

\\Cref{sec:meth-2x2} argues that a common rescaling of the inputs is not neutral for
this architecture. The argument is about the network and not about the panel, so it can
be settled at initialisation from the architecture alone, with no fitted model and no
returns involved: build the scorer at the configured settings, push a tie-free
cross-section through the first block under each encoding, and measure how far that
block departs from an affine map.

The block is Linear -> GELU -> Dropout -> LayerNorm (``src/model_mlp._MLPScorer``). The
order matters. GELU is not positively homogeneous, so a rescaling of its argument is not
a rescaling of its value, and the normalisation that follows cannot undo it. The
departure statistic is the share of the variance of the post-activation unit that the
best affine function of its own pre-activation fails to explain, averaged over hidden
units: zero when the block is an affine map, rising as the activation bends.

Everything here is deterministic given the seed and the configured architecture.

Usage:  python scripts/build_activation_diagnostic.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model_mlp import _MLPScorer  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("activation")

TEX = ROOT / "thesis" / "master_thesis" / "tables"
CONFIG = ROOT / "configs" / "active.yaml"

N_NAMES = 1000
SEED = 0
# Input standard deviations swept in Panel A. The two encodings a modeller would choose
# between sit at 1/sqrt(12) and 1; the scale-matched arm sits at 1 by construction.
# 1/sqrt(12) and 2/sqrt(12) are the two centred-rank conventions in use
# (ch2: [-1/2,1/2] and [-1,1]); both are on the grid so the text's comparison
# between them can be read off the table instead of interpolated.
SD_GRID = (0.10, 1.0 / np.sqrt(12.0), 0.50, 2.0 / np.sqrt(12.0),
           1.00, np.sqrt(3.0), 3.00, 6.00)


def _mlp_config() -> dict:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return dict(cfg["model"]["mlp"])


def _cross_section(n: int, p: int, seed: int) -> np.ndarray:
    """A tie-free within-date uniform rank matrix, one independent order per column."""
    rng = np.random.default_rng(seed)
    return np.stack([(rng.permutation(n) + 1) / (n + 1) for _ in range(p)], axis=1)


def _encodings(u: np.ndarray) -> dict[str, np.ndarray]:
    from scipy.stats import norm
    c = u - 0.5
    return {"pct": c, "pct_scaled": np.sqrt(12.0) * c, "int": norm.ppf(u)}


def _build(cfg: dict, input_dim: int, activation: str | None = None) -> _MLPScorer:
    torch.manual_seed(SEED)
    return _MLPScorer(
        input_dim=input_dim,
        hidden_dims=tuple(int(v) for v in cfg["hidden_dims"]),
        dropout=float(cfg["dropout"]),
        activation=activation or str(cfg["activation"]),
        use_layer_norm=bool(cfg["use_layer_norm"]),
    ).eval()


def _affine_residual_share(pre: torch.Tensor, act: torch.nn.Module, stride: int = 4) -> float:
    """Mean over hidden units of 1 - R^2 from regressing the activation on its argument."""
    with torch.no_grad():
        post = act(pre)
        shares: list[float] = []
        for j in range(0, pre.shape[1], stride):
            x, y = pre[:, j], post[:, j]
            design = torch.stack([x, torch.ones_like(x)], dim=1)
            coef = torch.linalg.lstsq(design, y.unsqueeze(1)).solution
            resid = y - (design @ coef).squeeze(1)
            shares.append(float(resid.var() / y.var()))
    return float(np.mean(shares))


def main() -> None:
    cfg = _mlp_config()
    u = _cross_section(N_NAMES, 144, SEED)
    enc = _encodings(u)
    model = _build(cfg, u.shape[1])
    block = model.blocks[0]

    def pre(x: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            return block.fc(torch.tensor(x.astype(np.float32)))

    # Panel A: the departure from affinity as a function of the input scale.
    grid = []
    for sd in SD_GRID:
        x = (sd / float(np.std(enc["pct"]))) * enc["pct"]
        h = pre(x)
        grid.append((sd, float(h.std(0).mean()),
                     _affine_residual_share(h, block.activation)))

    # Panel B: the three arms, block by block. Only the first block sees the raw
    # encoding; every later block reads a normalised output and therefore sits at the
    # same scale in all three arms, which is what confines the channel to one layer.
    arms = []
    for key in ("pct", "pct_scaled", "int"):
        shares: list[float] = []
        with torch.no_grad():
            h = torch.tensor(enc[key].astype(np.float32))
            first_sd = None
            for b in model.blocks:
                p_ = b.fc(h)
                if first_sd is None:
                    first_sd = float(p_.std(0).mean())
                shares.append(_affine_residual_share(p_, b.activation))
                h = b.norm(b.activation(p_))
        arms.append((key, float(np.std(enc[key])), first_sd, shares))

    # Panel C: how much of the rescaling survives the first block, by activation.
    survive = []
    for act_name in (str(cfg["activation"]), "relu"):
        m = _build(cfg, u.shape[1], activation=act_name)
        b = m.blocks[0]
        with torch.no_grad():
            out = {k: b.norm(b.activation(b.fc(torch.tensor(v.astype(np.float32)))))
                   for k, v in enc.items()}
        d = (out["pct"] - out["pct_scaled"])
        r = float(np.corrcoef(out["pct"].flatten(), out["pct_scaled"].flatten())[0, 1])
        survive.append((act_name, float(d.abs().max()), r))

    # Panel D: the step-size route, which is commonly assumed open and is not. The
    # gradient reaching the first layer is measured, then one AdamW step is taken and
    # the realised movement of the first-layer weights is measured against it.
    from src.model_neural_common import lambdarank_ic_loss
    target = torch.tensor((u[:, 0] - 0.5).astype(np.float32))
    steps = []
    for key in ("pct", "pct_scaled"):
        m = _build(cfg, u.shape[1]).train()
        opt = torch.optim.AdamW(m.parameters(), lr=float(cfg["learning_rate"]),
                                weight_decay=float(cfg["weight_decay"]))
        torch.manual_seed(SEED)
        loss = lambdarank_ic_loss(
            m(torch.tensor(enc[key].astype(np.float32))), target,
            rng=np.random.default_rng(SEED), max_pairs=int(cfg["max_pairs_per_query"]),
            sigma=float(cfg["sigma"]), pair_sampling=str(cfg["pair_sampling"]),
            reduction=str(cfg["lambda_reduction"]))
        w0 = m.blocks[0].fc.weight.detach().clone()
        loss.backward()
        gnorm = float(m.blocks[0].fc.weight.grad.norm())
        opt.step()
        steps.append((key, gnorm, float((m.blocks[0].fc.weight.detach() - w0).norm()),
                      float(cfg["learning_rate"]) * float(cfg["weight_decay"]) * float(w0.norm())))

    arm_lab = {"pct": "Percentile", "pct_scaled": "Scale-matched", "int": "Inverse-normal"}
    L = [
        r"\begin{table}[p]", r"\centering",
        r"\caption[Where each arm sits on the activation curve]{\textbf{The first block's "
        r"departure from an affine map, by input scale and by representation arm.} "
        r"Computed at initialisation on a tie-free cross-section of \num{1000} names and "
        r"\num{144} columns, at the architecture of \Cref{tab:optimisation}, with no "
        r"fitted model and no returns involved. The statistic is the share of a hidden "
        r"unit's post-activation variance that the best affine function of its own "
        r"pre-activation leaves unexplained, averaged over every fourth unit of the block: zero when the block is "
        r"an affine map. Only the first block reads the encoding itself; every later "
        r"block reads a normalised output and therefore sits at the same scale in "
        r"all three arms, which is what confines the channel to one layer. Panel C "
        r"reports how much of a common rescaling survives the "
        r"whole block, once the normalisation has acted, under the configured activation "
        r"and under a positively homogeneous one. Panel A is evaluated at target input "
        r"scales, two of which ($0.289$ and $0.577$) are the centred-rank conventions of "
        r"\Cref{sec:lit-representation}; Panel B reports the scale each arm realises on "
        r"the simulated cross-section, which differs from the target by at most $0.006$. "
        r"Panel D backpropagates a LambdaRankIC "
        r"loss through the initialised network and takes one optimiser step, so that the "
        r"gradient reaching the first layer, the movement it actually produces, and the "
        r"decoupled weight-decay pull can be read against one another.}",
        r"\label{tab:app-activation}", r"\footnotesize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\makebox[\textwidth][l]{%",
        r"\begin{tabular}{@{}rrr@{}}", r"\toprule",
        r"\multicolumn{3}{@{}l}{\textbf{Panel A. Departure from affinity against input scale}} \\",
        r"\addlinespace[0.2em]",
        r"\textbf{Input s.d.} & \textbf{Pre-activation s.d.} & \textbf{Departure} \\",
        r"\midrule",
    ]
    for sd, hsd, share in grid:
        L.append(f"{sd:.3f} & {hsd:.3f} & {share*100:.1f}\\% \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\vspace{0.8em}",
          r"\makebox[\textwidth][l]{%",
          r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
          r"\multicolumn{7}{@{}l}{\textbf{Panel B. The three arms, block by block}} \\",
          r"\addlinespace[0.2em]",
          r"& & & \multicolumn{4}{c}{\textbf{Departure, by hidden block}} \\",
          r"\cmidrule(lr){4-7}",
          r"\textbf{Arm} & \textbf{Input s.d.} & \textbf{Block-1 pre-act.\ s.d.} & "
          r"1 & 2 & 3 & 4 \\",
          r"\midrule"]
    for key, xsd, hsd, shares in arms:
        cells = " & ".join(f"{v*100:.1f}\\%" for v in shares)
        L.append(f"{arm_lab[key]} & {xsd:.3f} & {hsd:.3f} & {cells} \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\vspace{0.8em}",
          r"\makebox[\textwidth][l]{%",
          r"\begin{tabular}{@{}lrr@{}}", r"\toprule",
          r"\multicolumn{3}{@{}l}{\textbf{Panel C. Percentile against scale-matched, "
          r"after the first block}} \\",
          r"\addlinespace[0.2em]",
          r"\textbf{Activation} & \textbf{Max abs.\ difference} & \textbf{Correlation} \\",
          r"\midrule"]
    for name, mx, r in survive:
        lab = {"gelu": "GELU", "relu": "ReLU"}.get(name, name.upper())
        role = " (configured)" if name == str(cfg["activation"]) else " (positively homogeneous)"
        L.append(f"{lab}{role} & {mx:.3f} & {r:.4f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\vspace{0.8em}",
          r"\makebox[\textwidth][l]{%",
          r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
          r"\multicolumn{4}{@{}l}{\textbf{Panel D. The step-size route, on the "
          r"first-layer weights}} \\",
          r"\addlinespace[0.2em]",
          r"\textbf{Arm} & \textbf{$\lVert \nabla_{W_1} \rVert$} & "
          r"\textbf{Realised AdamW step} & \textbf{Decay pull} \\",
          r"\midrule"]
    for key, gnorm, step, decay in steps:
        mant, expo = f"{decay:.2e}".split("e")
        L.append(f"{arm_lab[key]} & {gnorm:.1f} & {step:.5f} & "
                 f"${mant}\\times 10^{{{int(expo)}}}$ \\\\")
    gr = steps[1][1] / steps[0][1]
    sr = steps[1][2] / steps[0][2]
    L.append(r"\addlinespace")
    L.append(f"Ratio, scale-matched to percentile & {gr:.3f} & {sr:.3f} & 1.000 \\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]

    (TEX / "app_activation.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("wrote app_activation.tex")
    for key, xsd, hsd, shares in arms:
        log.info("%-14s input sd %.3f  block-1 pre-act sd %.3f  departures %s",
                 arm_lab[key], xsd, hsd, " ".join(f"{v*100:.2f}%" for v in shares))


if __name__ == "__main__":
    main()

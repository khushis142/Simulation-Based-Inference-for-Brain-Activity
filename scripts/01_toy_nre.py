"""
SCRIPT 01 - toy neural ratio estimation (roadmap Step 2). Run:  python scripts/01_toy_nre.py
Problem with a known answer: theta ~ N(0,1), x = theta + noise (std s = 0.5).
Exact posterior: mean = x/(1+s^2), variance = s^2/(1+s^2); for x = 1 this is mean 0.8, std 0.447.
We train our own ratio estimator (MLP 2 -> 64 -> 64 -> 1, BCE loss) and compare with the exact answer.
DO NOT CONTINUE to the brain model until all checks at the end say PASS.
"""
import sys, os, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from scipy.stats import norm

from src.config import load_config, set_seed, ensure_dir
from src.nre.train import train_nre, evaluate_pairs
from src.nre.infer import logits_on_grid, posterior_from_logits
from src.eval.plots import plot_training_curves, plot_toy_check


class ToyRatioNet(nn.Module):
    """ToyRatioNet: the toy network. Input: theta [B,1] and x [B,1] (given as xs=[x]). Output: one logit per pair.
    It concatenates (theta, x) and applies the MLP 2 -> 64 -> 64 -> 1."""
    def __init__(self):
        """Initialize the small theta and observation encoders used in the toy NRE."""
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, theta, xs):
        """Return toy logits [B] for theta [B, 1] and x [B, 1] in xs=[x]."""
        return self.net(torch.cat([theta, xs[0]], dim=1)).squeeze(-1)


def grid_posterior_stats(model, x_value, grid):
    """grid_posterior_stats(model, x_value, grid): posterior of theta for one observed x on a grid, using the learned logits
    and the exact N(0,1) log prior. Returns (probabilities, mean, std)."""
    logits = logits_on_grid(model, torch.from_numpy(grid.astype(np.float32)).unsqueeze(1),
                            [torch.tensor([[float(x_value)]])], "cpu")
    p = posterior_from_logits(logits, log_prior=-0.5 * grid ** 2)[0]
    mean = float((p * grid).sum())
    std = float(np.sqrt((p * (grid - mean) ** 2).sum()))
    return p, mean, std


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    tcfg = cfg["toy"]
    s, n = tcfg["noise_std"], tcfg["n_sims"]
    out = ensure_dir(os.path.join(cfg["paths"]["results"], "toy"))

    # --- data: sample theta from the prior, simulate x ---
    theta = torch.randn(n, 1)
    x = theta + s * torch.randn(n, 1)
    n_tr, n_va = int(0.8 * n), int(0.1 * n)
    sl = {"train": slice(0, n_tr), "val": slice(n_tr, n_tr + n_va), "test": slice(n_tr + n_va, n)}
    data = {k: (theta[v], [x[v]]) for k, v in sl.items()}

    # --- training (CPU is enough here) ---
    model = ToyRatioNet()
    print("Training the toy ratio estimator ...")
    history = train_nre(model, data["train"], data["val"], tcfg["training"], "cpu", cfg["seed"])
    model.cpu()
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    plot_training_curves(history, out / "training_curves.png")

    # --- check 1 and 2: loss and balancing on the test set ---
    test = evaluate_pairs(model, *data["test"])
    print(f"\nTest loss {test['loss']:.4f} (chance 1.386), balancing {test['balancing']:.3f} (ideal 1), AUC {test['auc']:.3f}")

    # --- check 3: posterior for x = 1 against the exact one ---
    grid = np.linspace(-4, 4, 801)
    p, mean, std = grid_posterior_stats(model, 1.0, grid)
    mean_ex, std_ex = 1.0 / (1 + s ** 2), np.sqrt(s ** 2 / (1 + s ** 2))
    print(f"Posterior at x=1: mean {mean:.3f} (exact {mean_ex:.3f}), std {std:.3f} (exact {std_ex:.3f})")

    # --- check 4: posterior mean for several x ---
    errs = []
    for xv in [-2, -1, 0, 1, 2]:
        _, m, _ = grid_posterior_stats(model, xv, grid)
        errs.append(abs(m - xv / (1 + s ** 2)))
        print(f"  x = {xv:+d}: learned mean {m:+.3f}, exact {xv / (1 + s ** 2):+.3f}")

    # --- check 5: learned logit against exact logit (x = 1), only where the exact posterior has mass ---
    # (mean +- 3 std = about [-0.54, 2.14]). Far outside, true pairs almost never occur, so BCE cannot tell a logit of
    # -8 from -18 there; the posterior is ~0 in both cases, so those errors do not matter for inference.
    sel = np.abs(grid - 1.0 / (1 + s ** 2)) <= 3 * np.sqrt(s ** 2 / (1 + s ** 2))
    learned = logits_on_grid(model, torch.from_numpy(grid.astype(np.float32)).unsqueeze(1), [torch.tensor([[1.0]])], "cpu")[0]
    exact = norm.logpdf(1.0, loc=grid, scale=s) - norm.logpdf(1.0, loc=0.0, scale=np.sqrt(1 + s ** 2))
    logit_err = float(np.mean(np.abs(learned[sel] - exact[sel])))
    print(f"Mean |learned logit - exact logit| where the posterior has mass (mean +- 3 std): {logit_err:.3f}")
    dx = grid[1] - grid[0]
    plot_toy_check(grid, learned, exact, 1.0, p / dx, norm.pdf(grid, loc=mean_ex, scale=std_ex), out / "toy_check.png")

    # --- verdict ---
    checks = {
        "test loss clearly below 1.386 (< 1.30)": test["loss"] < 1.30,
        "balancing sum between 0.95 and 1.05": 0.95 <= test["balancing"] <= 1.05,
        "posterior mean at x=1 within 0.1 of 0.8": abs(mean - mean_ex) < 0.1,
        "posterior std at x=1 within 0.1 of 0.447": abs(std - std_ex) < 0.1,
        "posterior mean error below 0.15 for all x": max(errs) < 0.15,
        "mean logit error below 0.3 (where the posterior has mass)": logit_err < 0.3,
    }
    print("\nCHECKS")
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    json.dump({"test": test, "mean": mean, "std": std, "logit_err": logit_err, "checks": {k: bool(v) for k, v in checks.items()}},
              open(out / "metrics.json", "w"), indent=2)
    print(f"\nFigures and numbers saved in {out}")
    if not all(checks.values()):
        print("Some checks FAILED. Try: more simulations (toy.n_sims), more epochs, or send me the output.")

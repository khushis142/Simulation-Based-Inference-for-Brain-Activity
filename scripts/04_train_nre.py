"""
SCRIPT 04 - train and test our own neural ratio estimator on the prototype dataset (roadmap Step 8, G only, fMRI only).
Run:  python scripts/04_train_nre.py
TRAINING (once, simulations only): input = pair (G, fMRI features), output = one logit, loss = BCE on true vs shuffled pairs.
AFTER TRAINING: posterior(G | x) is proportional to prior(G) * exp(logit(G, x)), evaluated on a grid.
Results go to results/prototype/nre/ (metrics.json, figures, model.pt, preprocessor.joblib).
"""
import sys, os, json, argparse, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
import pandas as pd
import torch

from src.config import load_config, set_seed, get_device, ensure_dir
from src.pipeline import prepare_data, get_hp, fit_nre, to_tensors, posterior_for_split
from src.nre.train import evaluate_pairs
from src.eval.plots import plot_training_curves, plot_recovery, plot_calibration, plot_example_posteriors


"""
print_checks(pairs, post): prints the success checks of roadmap Section 7 for the test set as PASS / FAIL lines.
"""
def print_checks(pairs, post):
    checks = {
        "test loss clearly below chance 1.386 (< 1.30)": pairs["loss"] < 1.30,
        "balancing sum between 0.95 and 1.05": 0.95 <= pairs["balancing"] <= 1.05,
        "posterior contraction below 1 (posterior narrower than prior)": post["contraction"] < 1.0,
        "50% interval coverage within 0.1 of 0.5": abs(post["coverage_50"] - 0.5) < 0.1,
        "90% interval coverage within 0.1 of 0.9": abs(post["coverage_90"] - 0.9) < 0.1,
    }
    print("\nCHECKS (test set)")
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return {k: bool(v) for k, v in checks.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/prototype.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    out = ensure_dir(args.out or os.path.join(cfg["paths"]["results"], "nre"))

    data = prepare_data(cfg)
    n = {k: len(v) for k, v in data["g"].items()}
    print(f"Simulations: {data['n_total']} total, {data['n_valid']} valid. Split: {n}. Features per recording: {data['n_feat']}")
    hp = get_hp(cfg)
    print("Hyperparameters:", hp)

    print("\nTraining ...")
    model, history = fit_nre(cfg, data, hp, device, cfg["seed"])
    model.cpu()

    th_te, xs_te = to_tensors(data, "test")
    th_va, xs_va = to_tensors(data, "val")
    pairs_test = evaluate_pairs(model, th_te, xs_te)
    pairs_val = evaluate_pairs(model, th_va, xs_va)
    post, ex = posterior_for_split(model, data, "test", cfg, "cpu", cfg["seed"])

    print(f"\nTest pair metrics: {pairs_test}")
    print(f"Test posterior metrics: {post}")
    checks = print_checks(pairs_test, post)

    torch.save({"state_dict": model.state_dict(), "hp": hp, "n_feat": data["n_feat"],
                "prior": [data["prior_low"], data["prior_high"]]}, out / "model.pt")
    data["preprocessor"].save(out / "preprocessor.joblib")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    json.dump({"dataset": {"n_total": data["n_total"], "n_valid": data["n_valid"], "split": n}, "hp": hp,
               "val_pairs": pairs_val, "test_pairs": pairs_test, "posterior_test": post, "checks": checks},
              open(out / "metrics.json", "w"), indent=2)
    np.savez(out / "posterior_test.npz", g_true=ex["g_true"], mean=ex["mean"], std=ex["std"], pit=ex["pit"],
             cov_levels=ex["cov_levels"], cov_values=ex["cov_values"])

    plot_training_curves(history, out / "training_curves.png")
    plot_recovery(ex["g_true"], ex["mean"], ex["std"], out / "recovery.png", "NRE: recovery of G (test set)")
    plot_calibration(ex["pit"], ex["cov_levels"], ex["cov_values"], out / "calibration.png", "NRE")
    plot_example_posteriors(ex["grid"], ex["probs"], ex["g_true"], out / "example_posteriors.png")
    print(f"\nSaved everything in {out}")

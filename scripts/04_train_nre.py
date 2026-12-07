"""
SCRIPT 04 - train and test our own neural ratio estimator (roadmap Steps 8-9).
Run:  python scripts/04_train_nre.py                    (parameters from prior.infer, data from features.modalities)
      python scripts/04_train_nre.py --modalities eeg   (data type override; "fmri" / "fmri,eeg" need enabled modalities)
TRAINING (once, simulations only): input = pair (theta = (G, P, sigma), configured modality features), output = one logit,
loss = BCE on true vs shuffled pairs.
AFTER TRAINING: posterior(theta | x) is proportional to prior(theta) * exp(logit(theta, x)), evaluated on a grid
(40 x 40 x 40 for three parameters). Every parameter is scored separately (its marginal posterior).
Results go to results/<...>/nre/ (metrics.json, figures, model.pt, preprocessor.joblib).
"""
import sys, os, json, argparse, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
import pandas as pd
import torch

from src.config import load_config, set_seed, get_device, ensure_dir
from src.pipeline import prepare_data, get_hp, fit_nre, to_tensors, posterior_for_split, get_modalities
from src.nre.train import evaluate_pairs
from src.eval.io import save_method
from src.eval.plots import (plot_training_curves, plot_recovery_multi, plot_calibration_multi, plot_example_marginals,
                            plot_corner)


def print_checks(pairs, post, names):
    """print_checks(pairs, post, names): prints the success checks of roadmap Section 7 for the test set as PASS / FAIL lines,
    one block per parameter. A parameter whose contraction stays near 1 is NOT identifiable from the data: that is a valid
    finding, not a bug, and it is reported as INFO instead of FAIL."""
    checks = {
        "test loss clearly below chance 1.386 (< 1.30)": pairs["loss"] < 1.30,
        "balancing sum between 0.95 and 1.05": 0.95 <= pairs["balancing"] <= 1.05,
    }
    for n in names:
        m = post[n]
        checks[f"[{n}] posterior narrower than prior (contraction < 1)"] = m["contraction"] < 1.0
        checks[f"[{n}] 50% interval coverage within 0.1 of 0.5"] = abs(m["coverage_50"] - 0.5) < 0.1
        checks[f"[{n}] 90% interval coverage within 0.1 of 0.9"] = abs(m["coverage_90"] - 0.9) < 0.1
        checks[f"[{n}] CRPSS above 0 (better than the prior)"] = m["crpss"] > 0.0
    print("\nCHECKS (test set)")
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return {k: bool(v) for k, v in checks.items()}


def print_param_table(post, names):
    """print_param_table(post, names): one line per parameter with the main numbers, plus the average of the scale-free ones."""
    print(f"\n  {'parameter':10s} {'RMSE':>7s} {'RMSE/prior std':>15s} {'contraction':>12s} {'cov50':>6s} {'cov90':>6s} {'CRPSS':>6s}")
    for n in names:
        m = post[n]
        print(f"  {n:10s} {m['rmse']:7.4f} {m['nrmse']:15.3f} {m['contraction']:12.3f} {m['coverage_50']:6.2f} "
              f"{m['coverage_90']:6.2f} {m['crpss']:6.3f}")
    a = post["mean"]
    print(f"  {'mean':10s} {'':7s} {a['nrmse']:15.3f} {a['contraction']:12.3f} {a['coverage_50']:6.2f} {a['coverage_90']:6.2f} {a['crpss']:6.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="config file (default: $SBI_CONFIG or configs/prototype.yaml)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--modalities", default=None, help='e.g. "eeg", "fmri" or "fmri,eeg" (default: from the config)')
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    out = ensure_dir(args.out or os.path.join(cfg["paths"]["results"], "nre"))

    data = prepare_data(cfg, get_modalities(cfg, args.modalities))
    names = data["names"]
    n = {k: len(v) for k, v in data["theta"].items()}
    print(f"Simulations: {data['n_total']} total, {data['n_valid']} valid. Split: {n}.")
    print(f"Parameters: {names}, priors {dict(zip(names, zip(data['low'], data['high'])))}")
    print(f"Data types: {data['modalities']}, features per data type: {data['x_dims']}")
    hp = get_hp(cfg)
    print("Hyperparameters:", hp)

    print("\nTraining ...")
    t0 = time.time()
    model, history = fit_nre(cfg, data, hp, device, cfg["seed"])
    train_s = time.time() - t0
    model.cpu()

    pairs_test = evaluate_pairs(model, *to_tensors(data, "test"))
    pairs_val = evaluate_pairs(model, *to_tensors(data, "val"))
    t0 = time.time()
    post, ex = posterior_for_split(model, data, "test", cfg, "cpu", cfg["seed"])
    infer_s = time.time() - t0
    print(f"\nTraining {train_s:.0f} s ({len(history)} epochs). Posterior for {n['test']} test recordings: {infer_s:.0f} s")
    print(f"Test pair metrics: loss {pairs_test['loss']:.3f} (chance 1.386), balancing {pairs_test['balancing']:.3f}, AUC {pairs_test['auc']:.3f}")
    print_param_table(post, names)
    # Trade-offs between parameters: correlation of two parameters INSIDE each posterior (from its samples), averaged over
    # the test recordings. Near 0 = the data pin them down separately; strongly negative = "more of one, less of the other"
    # explains the data equally well (partial non-identifiability, visible as a diagonal band in the corner plots).
    pair_corr = {}
    if len(names) > 1:
        S = ex["samples"]
        print("\nMean correlation between parameters inside the posterior (trade-offs; 0 = independent):")
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                xa = S[:, :, a] - S[:, :, a].mean(1, keepdims=True)
                xb = S[:, :, b] - S[:, :, b].mean(1, keepdims=True)
                r = (xa * xb).mean(1) / (xa.std(1) * xb.std(1) + 1e-12)
                pair_corr[f"{names[a]}-{names[b]}"] = float(r.mean())
                print(f"  {names[a]:>5s} - {names[b]:<5s} {r.mean():+.2f}  (middle 80% of recordings: {np.quantile(r, 0.1):+.2f} to {np.quantile(r, 0.9):+.2f})")
    checks = print_checks(pairs_test, post, names)

    torch.save({"state_dict": model.state_dict(), "hp": hp, "x_dims": data["x_dims"], "modalities": data["modalities"],
                "names": names, "low": data["low"].tolist(), "high": data["high"].tolist()}, out / "model.pt")
    data["preprocessor"].save(out / "preprocessor.joblib")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    save_method(out, post, ex, names, ex["theta_true"],
                {"dataset": {"n_total": data["n_total"], "n_valid": data["n_valid"], "split": n},
                 "modalities": data["modalities"], "x_dims": data["x_dims"], "hp": hp,
                 "train_seconds": round(train_s, 1), "inference_seconds": round(infer_s, 1), "epochs": len(history),
                 "val_pairs": pairs_val, "test_pairs": pairs_test, "checks": checks,
                 "posterior_pair_correlation": pair_corr})

    plot_training_curves(history, out / "training_curves.png")
    plot_recovery_multi(ex["theta_true"], ex, names, out / "recovery.png", "NRE")
    plot_calibration_multi(ex, names, out / "calibration.png", "NRE")
    plot_example_marginals(ex["axis"], ex["marginals"], ex["theta_true"], names, out / "example_posteriors.png")
    if len(names) > 1:
        for i in range(3):
            plot_corner(ex["samples"][i], ex["theta_true"][i], names, data["low"], data["high"], out / f"corner_test{i}.png",
                        "NRE posterior, test recording " + str(i))
    print(f"\nSaved everything in {out}")

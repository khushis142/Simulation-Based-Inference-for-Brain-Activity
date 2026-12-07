"""
SCRIPT 04 - train and evaluate our Neural Ratio Estimator on any configured modality set.
Run: python scripts/04_train_nre.py [--modalities fmri,eeg]
Results are saved under results/<modality-set>/nre/ in the shared format used by script 07.
"""
import sys, os, argparse, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import pandas as pd
import torch

from src.config import load_config, set_seed, get_device, ensure_dir
from src.eval.io import save_method
from src.eval.plots import (
    plot_calibration_multi, plot_corner, plot_example_marginals, plot_recovery_multi, plot_training_curves,
)
from src.pipeline import get_modalities, prepare_data, get_hp, fit_nre, to_tensors, posterior_for_split
from src.nre.train import evaluate_pairs


"""
print_checks(pairs, post): checks NRE training health and calibration for every inferred parameter.
"""
def print_checks(pairs, post):
    checks = {
        "test loss below chance 1.386": pairs["loss"] < 1.386,
        "balancing sum between 0.95 and 1.05": 0.95 <= pairs["balancing"] <= 1.05,
    }
    for name in post:
        if name == "mean":
            continue
        checks[f"{name}: contraction below 1"] = post[name]["contraction"] < 1.0
        checks[f"{name}: 50% coverage within 0.1 of 0.5"] = abs(post[name]["coverage_50"] - 0.5) < 0.1
        checks[f"{name}: 90% coverage within 0.1 of 0.9"] = abs(post[name]["coverage_90"] - 0.9) < 0.1
    print("\nCHECKS (test set)")
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    return {k: bool(v) for k, v in checks.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--modalities", default=None, help="comma-separated modality override, e.g. fmri,eeg")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    modalities = get_modalities(cfg, args.modalities)
    tag = "_".join(modalities)
    out = ensure_dir(args.out or os.path.join(cfg["paths"]["results"], tag, "nre"))

    data = prepare_data(cfg, modalities)
    sizes = {k: len(v) for k, v in data["theta"].items()}
    print(f"Simulations: {data['n_total']} total, {data['n_valid']} valid. Split: {sizes}.")
    print(f"Modalities: {modalities}; features per modality: {data['x_dims']}; inferred parameters: {data['names']}")
    hp = get_hp(cfg)
    print("Hyperparameters:", hp)

    print("\nTraining ...")
    model, history = fit_nre(cfg, data, hp, device, cfg["seed"])
    model.cpu()
    pairs_test = evaluate_pairs(model, *to_tensors(data, "test"))
    pairs_val = evaluate_pairs(model, *to_tensors(data, "val"))
    post, ex = posterior_for_split(model, data, "test", cfg, "cpu", cfg["seed"])
    checks = print_checks(pairs_test, post)

    info = {
        "modalities": modalities,
        "dataset": {"n_total": data["n_total"], "n_valid": data["n_valid"], "split": sizes},
        "parameters": data["names"],
        "prior_low": data["low"].tolist(),
        "prior_high": data["high"].tolist(),
        "hp": hp,
        "val_pairs": pairs_val,
        "test_pairs": pairs_test,
        "checks": checks,
    }
    save_method(out, post, ex, data["names"], ex["theta_true"], info)
    torch.save({
        "state_dict": model.state_dict(),
        "hp": hp,
        "x_dims": data["x_dims"],
        "modalities": modalities,
        "names": data["names"],
        "prior_low": data["low"],
        "prior_high": data["high"],
    }, out / "model.pt")
    data["preprocessor"].save(out / "preprocessor.joblib")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)

    plot_training_curves(history, out / "training_curves.png")
    plot_recovery_multi(ex["theta_true"], ex, data["names"], out / "recovery.png", "NRE")
    plot_calibration_multi(ex, data["names"], out / "calibration.png", "NRE")
    plot_example_marginals(ex["axis"], ex["marginals"], ex["theta_true"], data["names"], out / "example_posteriors.png")
    plot_corner(
        ex["samples"][0], ex["theta_true"][0], data["names"], data["low"], data["high"],
        out / "corner_test_0.png", "NRE test posterior",
    )
    print(f"\nSaved NRE results in {out}")

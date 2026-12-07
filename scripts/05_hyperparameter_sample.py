"""
SCRIPT 05 - a small random sample of hyperparameters (milestone-2 requirement). Run:  python scripts/05_hyperparameter_sample.py
Trains n_trials networks with random settings from hparam_search.space in the config, and scores each one on the
VALIDATION set only (the test set is never used for choosing): validation loss on all validation simulations, posterior
numbers on the first 500 (averaged over the inferred parameters). Writes <results>/hparam_sample.csv.
Copy the best setting into the nre: section of configs/prototype.yaml, then run script 04 again.
"""
import sys, os, json, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
import pandas as pd

from src.config import load_config, set_seed, get_device, ensure_dir
from src.pipeline import prepare_data, get_hp, fit_nre, to_tensors, posterior_for_split
from src.nre.train import evaluate_pairs


def sample_settings(space, n_trials, seed):
    """sample_settings(space, n_trials, seed): draws n_trials different random combinations from the lists in `space`.
    Returns a list of dicts such as {"lr": 0.001, "batch_size": 128, ...}."""
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    tries = 0
    while len(out) < n_trials and tries < 1000:
        tries += 1
        s = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        key = tuple(sorted(s.items()))
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    out = ensure_dir(cfg["paths"]["results"])
    data = prepare_data(cfg)
    th_va, xs_va = to_tensors(data, "val")
    trials = sample_settings(cfg["hparam_search"]["space"], cfg["hparam_search"]["n_trials"], cfg["seed"])

    rows = []
    for i, ov in enumerate(trials, 1):
        hp = get_hp(cfg, ov)
        t0 = time.time()
        model, history = fit_nre(cfg, data, hp, device, cfg["seed"], verbose=False)
        model.cpu()
        pairs = evaluate_pairs(model, th_va, xs_va)
        post, _ = posterior_for_split(model, data, "val", cfg, "cpu", cfg["seed"], max_n=500)   # 500 validation recordings
        a = post["mean"]   # averages over the inferred parameters (scale-free numbers)
        row = {"trial": i, **ov, "epochs": len(history), "val_loss": pairs["loss"], "val_balancing": pairs["balancing"],
               "val_nrmse": a["nrmse"], "val_contraction": a["contraction"],
               "val_cov50": a["coverage_50"], "val_cov90": a["coverage_90"], "val_crpss": a["crpss"],
               "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        print(f"trial {i}/{len(trials)} {ov} -> val loss {row['val_loss']:.4f}, mean RMSE/prior std {row['val_nrmse']:.3f}")

    df = pd.DataFrame(rows).sort_values("val_loss").reset_index(drop=True)
    df.to_csv(out / "hparam_sample.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nAll trials sorted by validation loss (best first):")
    print(df.round(4).to_string(index=False))
    print("\nBest setting:", {k: df.loc[0, k] for k in cfg["hparam_search"]["space"]})
    print("Copy these values into the nre: section of configs/prototype.yaml, then run scripts/04_train_nre.py again.")

"""
SCRIPT 05 - sample NRE hyperparameters using validation pair loss.
Posterior metrics are also reported on a small, fixed validation subset to keep multi-parameter grid evaluation affordable.
Run: python scripts/05_hyperparameter_sample.py [--modalities fmri,eeg]
"""
import sys, os, argparse, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
import pandas as pd

from src.config import load_config, set_seed, get_device, ensure_dir
from src.pipeline import get_modalities, prepare_data, get_hp, fit_nre, to_tensors, posterior_for_split
from src.nre.train import evaluate_pairs


"""
sample_settings(space, n_trials, seed): draws unique random combinations from the configured search space.
"""
def sample_settings(space, n_trials, seed):
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    tries = 0
    while len(out) < n_trials and tries < 1000:
        tries += 1
        setting = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        key = tuple(sorted(setting.items()))
        if key not in seen:
            seen.add(key)
            out.append(setting)
    if not out:
        raise ValueError("hparam_search.space produced no settings")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--modalities", default=None, help="comma-separated modality override, e.g. fmri,eeg")
    ap.add_argument("--posterior-max-n", type=int, default=100)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = get_device()
    modalities = get_modalities(cfg, args.modalities)
    tag = "_".join(modalities)
    out = ensure_dir(cfg["paths"]["results"])
    data = prepare_data(cfg, modalities)
    th_va, xs_va = to_tensors(data, "val")
    trials = sample_settings(cfg["hparam_search"]["space"], cfg["hparam_search"]["n_trials"], cfg["seed"])

    rows = []
    for i, overrides in enumerate(trials, 1):
        hp = get_hp(cfg, overrides)
        t0 = time.time()
        model, history = fit_nre(cfg, data, hp, device, cfg["seed"], verbose=False)
        model.cpu()
        pairs = evaluate_pairs(model, th_va, xs_va)
        post, posterior_ex = posterior_for_split(
            model, data, "val", cfg, "cpu", cfg["seed"], max_n=args.posterior_max_n
        )
        row = {
            "trial": i, **overrides, "epochs": len(history),
            "val_loss": pairs["loss"], "val_balancing": pairs["balancing"],
            "val_nrmse_mean": post["mean"]["nrmse"],
            "val_crpss_mean": post["mean"]["crpss"],
            "val_contraction_mean": post["mean"]["contraction"],
            "posterior_val_n": len(posterior_ex["theta_true"]),
            "seconds": round(time.time() - t0, 1),
        }
        for name in data["names"]:
            row[f"val_{name}_nrmse"] = post[name]["nrmse"]
            row[f"val_{name}_coverage_90"] = post[name]["coverage_90"]
        rows.append(row)
        print(
            f"trial {i}/{len(trials)} {overrides} -> val loss {row['val_loss']:.4f}, "
            f"mean nRMSE {row['val_nrmse_mean']:.3f}"
        )

    df = pd.DataFrame(rows).sort_values("val_loss").reset_index(drop=True)
    csv_path = out / f"hparam_sample_{tag}.csv"
    df.to_csv(csv_path, index=False)
    pd.set_option("display.width", 200)
    print("\nAll trials sorted by validation loss (best first):")
    print(df.round(4).to_string(index=False))
    print("\nBest setting:", {k: df.loc[0, k] for k in cfg["hparam_search"]["space"]})
    print(f"Saved {csv_path}; tune the nre: settings based on validation results before script 04.")

"""
SCRIPT 08 - experiments with our own NRE (milestone 2 "first test").
Run:  python scripts/08_modality_and_budget.py                 (budget; and modality if the dataset has fMRI)
      python scripts/08_modality_and_budget.py --only budget   or  --only modality
(a) BUDGET: train on the first 1000 / 2000 / ... training simulations (validation and test sets unchanged). Shows how much
    simulation data the method needs for every parameter (error should fall with more data).
(b) MODALITY (milestone 3, needs fmri.enabled and a dataset with fMRI): same simulations, data = fMRI / EEG / both.
Hyperparameters are fixed in advance (config nre:), so the test set is only used for reporting, not for choosing.
FAIR BUDGETS: early stopping counts EPOCHS, and a small training set has few gradient steps per epoch, so with the same
patience it stops long before it has learned what the data contain (found 7.12: 4000 sims gave G CRPSS 0.27 with patience 15
but 0.64-0.68 with more patience). Therefore patience and max_epochs are multiplied by (full training set / n_train).
Posteriors are scored on the first `--n_test` test simulations (default 500) to keep the run short.
Results: <results>/experiments/ (budget_table.md, budget.png, modality_table.md, modality_coverage.png).
"""
import sys, os, argparse, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import load_config, set_seed, get_device, ensure_dir
from src.pipeline import prepare_data, get_hp, fit_nre, to_tensors, posterior_for_split, get_modalities
from src.features.preprocess import load_dataset
from src.nre.train import evaluate_pairs


"""
run_one(cfg, mods, n_train, device, n_test): prepares the data, trains one NRE and scores it on the test set.
Returns a list of result rows: one per parameter plus one "mean" row (scale-free numbers averaged over parameters).
"""
def run_one(cfg, mods, n_train, device, n_test):
    data = prepare_data(cfg, mods, n_train)
    hp = get_hp(cfg)
    n_full = int(data["n_valid"] * cfg["dataset"]["split"][0])          # size of the full training set
    factor = max(1.0, n_full / len(data["theta"]["train"]))
    hp["patience"] = int(round(hp["patience"] * factor))
    hp["max_epochs"] = int(round(hp["max_epochs"] * factor))
    t0 = time.time()
    model, history = fit_nre(cfg, data, hp, device, cfg["seed"], verbose=False)
    secs = time.time() - t0
    model.cpu()
    pairs = evaluate_pairs(model, *to_tensors(data, "test"))
    post, _ = posterior_for_split(model, data, "test", cfg, "cpu", cfg["seed"], max_n=n_test)
    base = {"data": " + ".join(mods), "n_train": len(data["theta"]["train"]), "test_loss": pairs["loss"],
            "balancing": pairs["balancing"], "epochs": len(history), "train_s": round(secs, 1)}
    rows = [{**base, "parameter": n, **{k: post[n][k] for k in ("rmse", "nrmse", "contraction", "coverage_50", "coverage_90", "crpss")}}
            for n in data["names"]]
    rows.append({**base, "parameter": "mean", "rmse": float("nan"), **post["mean"]})
    return rows


"""
to_markdown(df, cols): a small markdown table with 3 decimals, for the slides.
"""
def to_markdown(df, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["modality", "budget"], default=None)
    ap.add_argument("--n_test", type=int, default=500)
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    out = ensure_dir(os.path.join(cfg["paths"]["results"], "experiments"))
    cols = ["data", "n_train", "parameter", "rmse", "nrmse", "contraction", "coverage_50", "coverage_90", "crpss", "test_loss", "train_s"]

    if args.only in (None, "budget"):
        mods = get_modalities(cfg)
        print(f"=== (a) Simulation budget ({' + '.join(mods)}) ===")
        rows = []
        for b in cfg["experiments"]["budgets"]:
            r = run_one(cfg, mods, b, device, args.n_test)
            rows += r
            print("  " + "  ".join(f"{x['parameter']}: RMSE/std {x['nrmse']:.3f} cov90 {x['coverage_90']:.2f}" for x in r)
                  + f"   (n_train {r[0]['n_train']}, {r[0]['train_s']:.0f} s)")
        df = pd.DataFrame(rows)
        df.to_csv(out / "budget_table.csv", index=False)
        (out / "budget_table.md").write_text(to_markdown(df, cols) + "\n")
        params = [p for p in df["parameter"].unique() if p != "mean"]
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
        for p in params:
            d = df[df["parameter"] == p]
            ax[0].plot(d["n_train"], d["nrmse"], "o-", label=p)
            ax[1].plot(d["n_train"], d["crpss"], "o-", label=p)
            ax[2].plot(d["n_train"], d["coverage_90"], "o-", label=p)
        ax[0].set(xscale="log", xlabel="training simulations", ylabel="RMSE / prior std", title="Recovery (lower is better)")
        ax[1].set(xscale="log", xlabel="training simulations", ylabel="CRPSS", title="Skill vs prior (higher is better)")
        ax[2].axhline(0.9, color="gray", ls="--")
        ax[2].set(xscale="log", xlabel="training simulations", ylabel="coverage of 90% interval", title="Calibration (ideal 0.9)")
        for a in ax:
            a.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "budget.png", dpi=130); plt.close(fig)
        print(to_markdown(df, cols))

    if args.only in (None, "modality"):
        if "fc_up" not in load_dataset(cfg["paths"]["dataset"]):
            print("\n(b) Modality comparison skipped: the dataset has no fMRI (fmri.enabled: false). Planned for milestone 3.")
        else:
            print("\n=== (b) Modality comparison: fMRI only / EEG only / both ===")
            rows = []
            for mods in cfg["experiments"]["modality_sets"]:
                rows += run_one(cfg, mods, None, device, args.n_test)
            df = pd.DataFrame(rows)
            df.to_csv(out / "modality_table.csv", index=False)
            (out / "modality_table.md").write_text(to_markdown(df, cols) + "\n")
            print(to_markdown(df, cols))
    print(f"\nSaved in {out}")

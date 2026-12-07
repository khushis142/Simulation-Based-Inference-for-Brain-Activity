"""
SCRIPT 03 - build the training dataset (roadmap Step 7). Run:  python scripts/03_make_dataset.py
For each of n_sims parameter sets theta = (G, P, sigma) drawn from the prior (config prior:), simulate the Wilson-Cowan
whole brain -> EEG (and fMRI if fmri.enabled) -> features, and store them in an HDF5 file.
You can stop it with Ctrl+C and start it again: it continues where it stopped.
At the end it prints the failure rate (want < 5%) and saves prior predictive plots (features against each parameter).
"""
import sys, os, json, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
import h5py
from tqdm import tqdm

from src.config import load_config, set_seed, get_device, ensure_dir
from src.params import sample_theta, inferred_params
from src.simulator.connectome import load_connectome
from src.simulator.settings import fmri_enabled, eeg_enabled
from src.observation.eeg import load_leadfield
from src.features.fmri_features import SCALAR_NAMES
from src.features.eeg_features import EEG_BANDS
from src.forward import run_forward
from src.eval.plots import plot_prior_predictive_multi


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    dcfg = cfg["dataset"]
    path = cfg["paths"]["dataset"]
    ensure_dir(os.path.dirname(path))
    C = load_connectome(cfg)
    use_fmri, use_eeg = fmri_enabled(cfg), eeg_enabled(cfg)
    L = load_leadfield(cfg, C.shape[0]) if use_eeg else None
    n, bs = dcfg["n_sims"], dcfg["sim_batch_size"]
    n_pairs = C.shape[0] * (C.shape[0] - 1) // 2
    n_eeg = cfg["eeg"]["n_channels"] * len(EEG_BANDS) if use_eeg else 0
    names, cols, lows, highs = inferred_params(cfg)

    # all parameters are drawn once from the prior, so a restarted run uses the same ones
    theta_all = sample_theta(cfg, n, np.random.default_rng(cfg["seed"]))

    with h5py.File(path, "a") as f:
        if "theta" not in f:
            f.create_dataset("theta", data=theta_all)
            if use_fmri:
                f.create_dataset("fc_up", shape=(n, n_pairs), dtype="float32")
                f.create_dataset("scalars", shape=(n, len(SCALAR_NAMES)), dtype="float32")
            if use_eeg:
                f.create_dataset("eeg_bp", shape=(n, n_eeg), dtype="float32")
            if use_eeg and cfg["eeg"].get("fc", False):
                nc = cfg["eeg"]["n_channels"]
                f.create_dataset("eeg_fc", shape=(n, nc * (nc - 1) // 2), dtype="float32")
            f.create_dataset("valid", shape=(n,), dtype="bool")
            f.attrs["n_done"] = 0
            f.attrs["config"] = json.dumps(cfg)
            f.attrs["scalar_names"] = json.dumps(SCALAR_NAMES)
        elif (f["theta"].shape[0] != n or not np.allclose(f["theta"][:], theta_all)
              or (use_eeg and "eeg_bp" not in f) or (use_fmri and "fc_up" not in f)
              or (use_eeg and cfg["eeg"].get("fc", False) and "eeg_fc" not in f)):
            raise SystemExit(f"{path} was made with other settings (size, prior or data types). Delete it or change paths.dataset.")
        start = int(f.attrs["n_done"])
        print(f"Dataset: {n} simulations, {start} already done, device {device}. Inferred: {names}; fMRI {use_fmri}, EEG {use_eeg}")
        t0 = time.time()
        for s in tqdm(range(start, n, bs), desc="batches"):
            e = min(s + bs, n)
            r = run_forward(cfg, C, L, theta_all[s:e], cfg["seed"] * 1000 + s, device)
            if use_fmri:
                f["fc_up"][s:e] = r["fc_up"]
                f["scalars"][s:e] = r["scalars"]
            if use_eeg:
                f["eeg_bp"][s:e] = r["eeg_bp"]
            if "eeg_fc" in r:
                f["eeg_fc"][s:e] = r["eeg_fc"]
            f["valid"][s:e] = r["valid"]
            f.attrs["n_done"] = e
            f.flush()
        print(f"Finished in {(time.time() - t0) / 60:.1f} min")

    out = ensure_dir(cfg["paths"]["results"])
    with h5py.File(path, "r") as f:
        valid, theta = f["valid"][:], f["theta"][:]
        fail = 1 - valid.mean()
        print(f"\nFailed/unusable simulations: {100 * fail:.1f}%  (want < 5%)  -> {'OK' if fail < 0.05 else 'TOO MANY: change the prior ranges'}")
        if use_fmri:
            scalars = f["scalars"][:]
            print("Any NaN/inf in fMRI features among valid rows:", bool((~np.isfinite(scalars[valid])).any()))
            plot_prior_predictive_multi(theta[:, cols], names, scalars, SCALAR_NAMES, valid, out / "prior_predictive_fmri.png")
        if use_eeg:
            bp = f["eeg_bp"][:]
            print("Any NaN/inf in EEG features among valid rows:", bool((~np.isfinite(bp[valid])).any()))
            band_mean = bp.reshape(n, cfg["eeg"]["n_channels"], len(EEG_BANDS)).mean(axis=1)
            plot_prior_predictive_multi(theta[:, cols], names, band_mean, [f"log rel. {b}" for b in EEG_BANDS], valid,
                                        out / "prior_predictive_eeg.png")
    print(f"Prior predictive plots saved in {out} (each feature against each parameter; trends = information)")

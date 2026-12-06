"""
SCRIPT 03 - build the training dataset (roadmap Step 7). Run:  python scripts/03_make_dataset.py
For each of n_sims random G (uniform prior): simulate Wilson-Cowan -> fMRI -> features, and store them in an HDF5 file.
You can stop it with Ctrl+C and start it again: it continues where it stopped.
At the end it prints the failure rate (want < 5%) and saves the prior predictive plot.
"""
import sys, os, json, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
import h5py
from tqdm import tqdm

from src.config import load_config, set_seed, get_device, ensure_dir
from src.simulator.connectome import load_connectome
from src.simulator.wilson_cowan import simulate_wc, check_neural_valid
from src.simulator.settings import simulation_settings
from src.observation.fmri import neural_to_bold
from src.features.fmri_features import compute_fmri_features, SCALAR_NAMES
from src.eval.plots import plot_prior_predictive


"""
run_batch(cfg, C, theta, seed, device, settings): simulates one batch of parameter sets and returns
(fc_up, scalars, valid) for it. valid is False for simulations with NaN/inf, frozen activity or bad BOLD.
"""
def run_batch(cfg, C, theta, seed, device, settings):
    sim, fm = cfg["simulator"], cfg["fmri"]
    n_steps, save_every, _ = settings
    E = simulate_wc(theta, C, n_steps, sim["dt_ms"], save_every, sim["constants"], seed, device)
    ok_neural = check_neural_valid(E)
    bold = neural_to_bold(E, sim["save_dt_s"], fm["tr_s"], fm["n_tr"], fm["discard_s"], fm["balloon"])
    fc_up, scalars, ok_feat = compute_fmri_features(bold, C, fm["tr_s"], (fm["band_low_hz"], fm["band_high_hz"]))
    return fc_up, scalars, ok_neural & ok_feat


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    sim, prior, dcfg = cfg["simulator"], cfg["prior"], cfg["dataset"]
    path = cfg["paths"]["dataset"]
    ensure_dir(os.path.dirname(path))
    C = load_connectome(cfg)
    settings = simulation_settings(cfg)
    n, bs = dcfg["n_sims"], dcfg["sim_batch_size"]
    n_pairs = C.shape[0] * (C.shape[0] - 1) // 2

    # all parameters are drawn once from the prior, so a restarted run uses the same ones
    rng = np.random.default_rng(cfg["seed"])
    g_all = rng.uniform(prior["G_low"], prior["G_high"], n).astype(np.float32)
    theta_all = np.stack([g_all, np.full(n, sim["fixed_P"], np.float32), np.full(n, sim["fixed_sigma"], np.float32)], 1)

    with h5py.File(path, "a") as f:
        if "theta" not in f:
            f.create_dataset("theta", data=theta_all)
            f.create_dataset("fc_up", shape=(n, n_pairs), dtype="float32")
            f.create_dataset("scalars", shape=(n, len(SCALAR_NAMES)), dtype="float32")
            f.create_dataset("valid", shape=(n,), dtype="bool")
            f.attrs["n_done"] = 0
            f.attrs["config"] = json.dumps(cfg)
            f.attrs["scalar_names"] = json.dumps(SCALAR_NAMES)
        elif f["theta"].shape[0] != n:
            raise SystemExit(f"{path} exists with a different size. Delete it or change dataset.n_sims.")
        start = int(f.attrs["n_done"])
        print(f"Dataset: {n} simulations, {start} already done, device {device}")
        t0 = time.time()
        for s in tqdm(range(start, n, bs), desc="batches"):
            e = min(s + bs, n)
            fc_up, scalars, valid = run_batch(cfg, C, theta_all[s:e], cfg["seed"] * 1000 + s, device, settings)
            f["fc_up"][s:e] = fc_up
            f["scalars"][s:e] = scalars
            f["valid"][s:e] = valid
            f.attrs["n_done"] = e
            f.flush()
        print(f"Finished in {(time.time() - t0) / 60:.1f} min")

    with h5py.File(path, "r") as f:
        valid, g, scalars = f["valid"][:], f["theta"][:, 0], f["scalars"][:]
    fail = 1 - valid.mean()
    print(f"\nFailed/unusable simulations: {100 * fail:.1f}%  (want < 5%)  -> {'OK' if fail < 0.05 else 'TOO MANY: change G range / P / sigma'}")
    print("Any NaN/inf in stored features among valid rows:", bool((~np.isfinite(scalars[valid])).any()))
    out = ensure_dir(cfg["paths"]["results"])
    plot_prior_predictive(g, scalars, valid, SCALAR_NAMES, out / "prior_predictive.png")
    print(f"Prior predictive plot saved: {out / 'prior_predictive.png'}")

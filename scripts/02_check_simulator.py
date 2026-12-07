"""
SCRIPT 02 - check the Wilson-Cowan whole-brain simulator, the EEG (and fMRI, if enabled) observation model and the
features on a few simulations (roadmap Steps 4-6). Run:  python scripts/02_check_simulator.py
ONE-AT-A-TIME sweep: every inferred parameter takes 6 values across its prior range while the others stay at the middle
of their ranges (6 simulations per parameter). Look at results/<...>/simulator_check_eeg_<param>.png. You want:
(a) EEG with power in 1-40 Hz, (b) features that clearly change with every parameter, (c) different parameters changing
the features in DIFFERENT ways (otherwise they cannot be told apart), (d) a time estimate for the full dataset.
"""
import sys, os, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
from scipy.stats import spearmanr

from src.config import load_config, set_seed, get_device, ensure_dir
from src.params import inferred_params
from src.simulator.connectome import load_connectome
from src.simulator.settings import simulation_settings, fmri_enabled, eeg_enabled
from src.observation.eeg import load_leadfield
from src.features.fmri_features import SCALAR_NAMES
from src.features.eeg_features import EEG_BANDS
from src.forward import run_forward
from src.eval.plots import plot_simulator_check, plot_eeg_check


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    sim, fm = cfg["simulator"], cfg["fmri"]
    out = ensure_dir(cfg["paths"]["results"])
    C = load_connectome(cfg)
    L = load_leadfield(cfg, C.shape[0]) if eeg_enabled(cfg) else None
    n_steps, save_every, total_s = simulation_settings(cfg)
    names, cols, lows, highs = inferred_params(cfg)

    # middle values: inferred parameters at the middle of the prior, the others at their fixed values
    mid = np.array([0.5, sim["fixed_P"], sim["fixed_sigma"]], np.float32)
    for c, lo, hi in zip(cols, lows, highs):
        mid[c] = (lo + hi) / 2
    sweeps = []
    for n, c, lo, hi in zip(names, cols, lows, highs):
        th = np.tile(mid, (6, 1))
        th[:, c] = np.linspace(lo, hi, 6)
        sweeps.append(th)
    theta = np.concatenate(sweeps).astype(np.float32)
    print(f"Simulating {len(theta)} brains of {total_s:.0f} s each ({n_steps} steps of {sim['dt_ms']} ms) on {device} ...")
    print(f"Middle values (G, P, sigma) = {mid.round(3).tolist()}; each parameter is swept over its prior range")
    t0 = time.time()
    r = run_forward(cfg, C, L, theta, cfg["seed"], device, keep_raw=True)
    t_sim = time.time() - t0
    print(f"Simulation + observation + features: {t_sim:.1f} s ({t_sim / len(theta):.3f} s per simulation at batch size {len(theta)})")
    print(f"Rough time for {cfg['dataset']['n_sims']} simulations: {t_sim / len(theta) * cfg['dataset']['n_sims'] / 60:.0f} min "
          f"(larger batches are faster per simulation)")
    E = r["E"]
    print(f"Valid simulations: {int(r['valid'].sum())} of {len(theta)}. Mean E per simulation: "
          f"{E.mean(dim=(1, 2)).numpy().min():.3f} to {E.mean(dim=(1, 2)).numpy().max():.3f} (near 0 or 1 = silent / saturated)")

    if eeg_enabled(cfg):
        n_ch, n_b = cfg["eeg"]["n_channels"], len(EEG_BANDS)
        band_mean = r["eeg_bp"].reshape(len(theta), n_ch, n_b).mean(axis=1)
        print("\nSpearman correlation of each EEG band (log relative power, channel average) with the swept parameter")
        print("(|rho| near 1 = informative; different patterns per parameter = the parameters can be told apart):")
        print("  parameter " + "".join(f"{b:>9s}" for b in EEG_BANDS))
        for k, n in enumerate(names):
            sl = slice(6 * k, 6 * k + 6)
            rho = [spearmanr(theta[sl, cols[k]], band_mean[sl, j])[0] for j in range(n_b)]
            print(f"  {n:9s} " + "".join(f"{v:+9.2f}" for v in rho))
            plot_eeg_check(r["eeg"][6 * k, 0], r["eeg"][6 * k + 5, 0], theta[6 * k, cols[k]], theta[6 * k + 5, cols[k]],
                           cfg["eeg"]["fs_hz"], theta[sl, cols[k]], band_mean[sl], list(EEG_BANDS),
                           out / f"simulator_check_eeg_{n}.png", param_name=n)
        print(f"Figures saved: {out}/simulator_check_eeg_<parameter>.png")

    if fmri_enabled(cfg):
        bold, scalars = r["bold"], r["scalars"]
        print("\nSpearman correlation of each fMRI feature with the swept parameter:")
        for k, n in enumerate(names):
            sl = slice(6 * k, 6 * k + 6)
            print(f"  {n:9s} " + "  ".join(f"{fn} {spearmanr(theta[sl, cols[k]], scalars[sl, j])[0]:+.2f}" for j, fn in enumerate(SCALAR_NAMES)))
        plot_simulator_check(E[0, 0].numpy(), E[5, 0].numpy(), bold[0, 0], bold[5, 0], theta[0, 0], theta[5, 0],
                             theta[:6, 0], scalars[:6], SCALAR_NAMES, out / "simulator_check.png", sim["save_dt_s"], fm["tr_s"])
        print(f"Figure saved: {out / 'simulator_check.png'}")

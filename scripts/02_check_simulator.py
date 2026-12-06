"""
SCRIPT 02 - check the Wilson-Cowan simulator, the fMRI model and the features on a few simulations (roadmap Steps 4-6).
Run:  python scripts/02_check_simulator.py
Look at results/prototype/simulator_check.png. You want: (a) E(t) alive and not stuck at 0 or 1,
(b) BOLD slow and smooth, (c) features that clearly change with G, (d) a time estimate for the full dataset.
"""
import sys, os, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
from scipy.signal import welch
from scipy.stats import spearmanr

from src.config import load_config, set_seed, get_device, ensure_dir
from src.simulator.connectome import load_connectome
from src.simulator.wilson_cowan import simulate_wc, check_neural_valid
from src.simulator.settings import simulation_settings
from src.observation.fmri import neural_to_bold
from src.features.fmri_features import compute_fmri_features, SCALAR_NAMES
from src.eval.plots import plot_simulator_check


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    sim, fm, prior = cfg["simulator"], cfg["fmri"], cfg["prior"]
    out = ensure_dir(cfg["paths"]["results"])
    C = load_connectome(cfg)
    n_steps, save_every, total_s = simulation_settings(cfg)

    g_values = np.repeat(np.linspace(prior["G_low"], prior["G_high"], 6), 2).astype(np.float32)   # 12 simulations
    theta = np.stack([g_values, np.full_like(g_values, sim["fixed_P"]), np.full_like(g_values, sim["fixed_sigma"])], 1)
    print(f"Simulating {len(theta)} brains of {total_s:.0f} s each ({n_steps} steps of {sim['dt_ms']} ms) on {device} ...")
    t0 = time.time()
    E = simulate_wc(theta, C, n_steps, sim["dt_ms"], save_every, sim["constants"], cfg["seed"], device)
    t_sim = time.time() - t0
    print(f"Simulation time: {t_sim:.1f} s  ({t_sim / len(theta):.2f} s per simulation at batch size {len(theta)})")
    print(f"Rough time for {cfg['dataset']['n_sims']} simulations: {t_sim / len(theta) * cfg['dataset']['n_sims'] / 60:.0f} min "
          f"(larger batches are usually faster per simulation)")

    ok_neural = check_neural_valid(E)
    bold = neural_to_bold(E, sim["save_dt_s"], fm["tr_s"], fm["n_tr"], fm["discard_s"], fm["balloon"])
    fc_up, scalars, ok_feat = compute_fmri_features(bold, C, fm["tr_s"], (fm["band_low_hz"], fm["band_high_hz"]))

    print(f"\nBOLD shape {bold.shape} (simulations x regions x time points)")
    f, pxx = welch(bold - bold.mean(axis=-1, keepdims=True), fs=1 / fm["tr_s"], nperseg=64, axis=-1)
    slow = pxx[..., f <= 0.1].sum(-1) / pxx.sum(-1)
    slow_by_sim = slow.mean(axis=1)
    print(f"Fraction of BOLD power below 0.1 Hz (mean across simulations; should be high, > 0.8): "
          f"{slow_by_sim.mean():.2f} (range {slow_by_sim.min():.2f}-{slow_by_sim.max():.2f})")
    print(f"Valid simulations: {int((ok_neural & ok_feat).sum())} of {len(theta)}")
    print("\n  G      mean E   " + "  ".join(f"{n:>18s}" for n in SCALAR_NAMES))
    for i in np.argsort(g_values):
        print(f"  {g_values[i]:.2f}   {E[i].mean().item():.3f}    " + "  ".join(f"{v:18.3f}" for v in scalars[i]))
    print("\nSpearman correlation of each feature with G (|rho| near 1 = very informative):")
    for j, nme in enumerate(SCALAR_NAMES):
        print(f"  {nme:20s} {spearmanr(g_values, scalars[:, j])[0]:+.2f}")
    sat = (E.mean(dim=(1, 2)) > 0.98) | (E.mean(dim=(1, 2)) < 0.02)
    if sat.any():
        print("WARNING: some simulations are saturated (E close to 0 or 1). Narrow the G range or change P/sigma in the config.")

    i_lo, i_hi = int(np.argmin(g_values)), int(np.argmax(g_values))
    plot_simulator_check(E[i_lo, 0].numpy(), E[i_hi, 0].numpy(), bold[i_lo, 0], bold[i_hi, 0], g_values[i_lo], g_values[i_hi],
                         g_values, scalars, SCALAR_NAMES, out / "simulator_check.png", sim["save_dt_s"], fm["tr_s"])
    print(f"\nFigure saved: {out / 'simulator_check.png'}")

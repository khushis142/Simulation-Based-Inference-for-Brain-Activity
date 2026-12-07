"""
SCRIPT 02 - sanity-check the Wilson-Cowan simulator and every enabled observation path on a small parameter sweep.
Run: python scripts/02_check_simulator.py
"""
import sys, os, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
from scipy.signal import welch
from scipy.stats import spearmanr

from src.config import load_config, set_seed, get_device, ensure_dir
from src.eval.plots import plot_eeg_check, plot_simulator_check
from src.features.eeg_features import EEG_BANDS, compute_eeg_features
from src.features.fmri_features import SCALAR_NAMES, compute_fmri_features
from src.observation.eeg import load_leadfield, project_to_sensors
from src.observation.fmri import neural_to_bold
from src.params import inferred_params, sample_theta
from src.simulator.connectome import load_connectome
from src.simulator.settings import eeg_recording_settings, simulation_settings
from src.simulator.wilson_cowan import check_neural_valid, simulate_wc


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    sim, fm, eeg_cfg = cfg["simulator"], cfg["fmri"], cfg["eeg"]
    out = ensure_dir(cfg["paths"]["results"])
    C = load_connectome(cfg)
    n_steps, save_every, total_s = simulation_settings(cfg)
    _, cols, lows, highs = inferred_params(cfg)
    theta = np.repeat(sample_theta(cfg, 1, np.random.default_rng(cfg["seed"])), 12, axis=0)
    for column, low, high in zip(cols, lows, highs):
        theta[:, column] = (low + high) / 2
    if 0 in cols:
        j = cols.index(0)
        theta[:, 0] = np.repeat(np.linspace(lows[j], highs[j], 6), 2)
    g_values = theta[:, 0]
    print(f"Simulating 12 brains for {total_s:.1f} s ({n_steps} steps) on {device} ...")
    t0 = time.time()
    record = eeg_recording_settings(cfg)
    if record is None:
        neural = simulate_wc(theta, C, n_steps, sim["dt_ms"], save_every, sim["constants"], cfg["seed"], device)
        eeg_neural = None
    else:
        every, start_step, n_samples = record
        neural, eeg_neural = simulate_wc(
            theta, C, n_steps, sim["dt_ms"], save_every, sim["constants"], cfg["seed"], device,
            record_every=every, record_start_step=start_step, record_n=n_samples,
        )
    elapsed = time.time() - t0
    print(f"Simulation time: {elapsed:.1f} s ({elapsed / len(theta):.2f} s per simulation at batch size {len(theta)})")
    print(f"Rough time for {cfg['dataset']['n_sims']} simulations: "
          f"{elapsed / len(theta) * cfg['dataset']['n_sims'] / 60:.0f} min")
    ok = check_neural_valid(neural)

    if fm.get("enabled", True):
        bold = neural_to_bold(neural, sim["save_dt_s"], fm["tr_s"], fm["n_tr"], fm["discard_s"], fm["balloon"])
        fc_up, scalars, ok_fmri = compute_fmri_features(
            bold, C, fm["tr_s"], (fm["band_low_hz"], fm["band_high_hz"])
        )
        ok &= ok_fmri
        f, pxx = welch(bold - bold.mean(axis=-1, keepdims=True), fs=1 / fm["tr_s"], nperseg=64, axis=-1)
        slow = pxx[..., f <= 0.1].sum(-1) / pxx.sum(-1)
        slow_by_sim = slow.mean(axis=1)
        print(f"\nfMRI BOLD shape: {bold.shape}; power below 0.1 Hz: {slow_by_sim.mean():.2f}")
        print(f"Valid fMRI simulations: {int(ok_fmri.sum())} of {len(theta)}")
        print("\n  G      mean E   " + "  ".join(f"{name:>18s}" for name in SCALAR_NAMES))
        for i in np.argsort(g_values):
            print(f"  {g_values[i]:.2f}   {neural[i].mean().item():.3f}    "
                  + "  ".join(f"{value:18.3f}" for value in scalars[i]))
        print("\nSpearman correlation of each fMRI feature with G:")
        for j, feature_name in enumerate(SCALAR_NAMES):
            print(f"  {feature_name:20s} {spearmanr(g_values, scalars[:, j])[0]:+.2f}")
        i_lo, i_hi = int(np.argmin(g_values)), int(np.argmax(g_values))
        plot_simulator_check(
            neural[i_lo, 0].numpy(), neural[i_hi, 0].numpy(), bold[i_lo, 0], bold[i_hi, 0],
            g_values[i_lo], g_values[i_hi], g_values, scalars, SCALAR_NAMES,
            out / "simulator_check.png", sim["save_dt_s"], fm["tr_s"],
        )

    if eeg_cfg.get("enabled", False):
        leadfield = load_leadfield(cfg, C.shape[0])
        eeg = project_to_sensors(eeg_neural, leadfield, eeg_cfg["sensor_noise_rel"], cfg["seed"] + 1)
        eeg_bp, ok_eeg = compute_eeg_features(eeg, eeg_cfg["fs_hz"])
        ok &= ok_eeg
        band_means = eeg_bp.reshape(len(theta), eeg_cfg["n_channels"], len(EEG_BANDS)).mean(axis=1)
        i_lo, i_hi = int(np.argmin(g_values)), int(np.argmax(g_values))
        plot_eeg_check(
            eeg[i_lo, 0], eeg[i_hi, 0], g_values[i_lo], g_values[i_hi], eeg_cfg["fs_hz"],
            g_values, band_means, list(EEG_BANDS), out / "eeg_simulator_check.png", "G",
        )
        print(f"\nEEG shape: {eeg.shape}; valid EEG simulations: {int(ok_eeg.sum())} of {len(theta)}")
        print(f"EEG prior-predictive figure saved: {out / 'eeg_simulator_check.png'}")

    print(f"\nValid simulations across enabled modalities: {int(ok.sum())} of {len(theta)}")
    saturation = (neural.mean(dim=(1, 2)) > 0.98) | (neural.mean(dim=(1, 2)) < 0.02)
    if saturation.any():
        print("WARNING: some simulations are saturated; inspect prior ranges and simulator constants.")
    if fm.get("enabled", True):
        print(f"fMRI simulator-check figure saved: {out / 'simulator_check.png'}")

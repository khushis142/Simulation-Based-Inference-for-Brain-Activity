"""
SCRIPT 03 - build the shared training dataset. Run: python scripts/03_make_dataset.py
Every row contains the parameters and features from the same whole-brain simulation. Enabled modalities are stored
together so fMRI-only, EEG-only, and joint-modality experiments use identical simulations and splits.
The file is resumable; changing generation settings requires a new output path.
"""
import sys, os, json, pathlib, time, hashlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import h5py
import numpy as np
from tqdm import tqdm

from src.config import load_config, set_seed, get_device, ensure_dir
from src.features.eeg_features import EEG_BANDS, compute_eeg_features, compute_eeg_fc
from src.features.fmri_features import SCALAR_NAMES, compute_fmri_features
from src.observation.eeg import load_leadfield, project_to_sensors
from src.observation.fmri import neural_to_bold
from src.params import inferred_params, sample_theta
from src.simulator.connectome import load_connectome
from src.simulator.settings import eeg_recording_settings, simulation_settings
from src.simulator.wilson_cowan import check_neural_valid, simulate_wc
from src.eval.plots import plot_prior_predictive_multi


"""
run_batch(cfg, C, leadfield, theta, seed, device, settings): simulates one batch and returns feature arrays plus validity.
For both modalities the EEG window is sampled at its configured rate from the same neural simulation used for fMRI.
"""
def run_batch(cfg, C, leadfield, theta, seed, device, settings):
    sim, fm, eeg_cfg = cfg["simulator"], cfg["fmri"], cfg["eeg"]
    n_steps, save_every, _ = settings
    record = eeg_recording_settings(cfg)
    if record is None:
        neural = simulate_wc(theta, C, n_steps, sim["dt_ms"], save_every, sim["constants"], seed, device)
        eeg_neural = None
    else:
        every, start_step, n_samples = record
        neural, eeg_neural = simulate_wc(
            theta, C, n_steps, sim["dt_ms"], save_every, sim["constants"], seed, device,
            record_every=every, record_start_step=start_step, record_n=n_samples,
        )

    valid = check_neural_valid(neural)
    features = {}
    if fm.get("enabled", True):
        bold = neural_to_bold(neural, sim["save_dt_s"], fm["tr_s"], fm["n_tr"], fm["discard_s"], fm["balloon"])
        fc_up, scalars, ok_fmri = compute_fmri_features(
            bold, C, fm["tr_s"], (fm["band_low_hz"], fm["band_high_hz"])
        )
        features.update({"fc_up": fc_up, "scalars": scalars})
        valid &= ok_fmri

    if eeg_cfg.get("enabled", False):
        eeg = project_to_sensors(
            eeg_neural, leadfield, eeg_cfg["sensor_noise_rel"], seed + 1
        )
        eeg_bp, ok_eeg = compute_eeg_features(eeg, eeg_cfg["fs_hz"])
        features["eeg_bp"] = eeg_bp
        valid &= ok_eeg
        if eeg_cfg.get("fc", False):
            features["eeg_fc"] = compute_eeg_fc(eeg)

    return features, valid


"""
generation_signature(cfg, C, leadfield): settings that affect saved simulations or extracted raw features.
Changing only training/evaluation settings does not invalidate a partially generated dataset.
"""
def generation_signature(cfg, C, leadfield):
    return {
        "seed": cfg["seed"],
        "connectome": cfg["connectome"],
        "connectome_sha256": hashlib.sha256(np.ascontiguousarray(C).tobytes()).hexdigest(),
        "simulator": cfg["simulator"],
        "prior": cfg["prior"],
        "fmri": cfg["fmri"],
        "eeg": cfg["eeg"],
        "dataset": {
            "n_sims": cfg["dataset"]["n_sims"],
            "sim_batch_size": cfg["dataset"]["sim_batch_size"],
        },
        "leadfield_sha256": None if leadfield is None else hashlib.sha256(
            np.ascontiguousarray(leadfield).tobytes()
        ).hexdigest(),
    }


"""
expected_shapes(cfg, n, C): maps each dataset field to its full HDF5 shape.
Only features for enabled modalities are included.
"""
def expected_shapes(cfg, n, C):
    shapes = {"theta": (n, 3), "valid": (n,)}
    if cfg["fmri"].get("enabled", True):
        n_pairs = C.shape[0] * (C.shape[0] - 1) // 2
        shapes.update({"fc_up": (n, n_pairs), "scalars": (n, len(SCALAR_NAMES))})
    if cfg["eeg"].get("enabled", False):
        channels = cfg["eeg"]["n_channels"]
        shapes["eeg_bp"] = (n, channels * len(EEG_BANDS))
        if cfg["eeg"].get("fc", False):
            shapes["eeg_fc"] = (n, channels * (channels - 1) // 2)
    return shapes


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    device = get_device()
    dcfg = cfg["dataset"]
    n = dcfg["n_sims"]
    path = pathlib.Path(cfg["paths"]["dataset"])
    ensure_dir(path.parent)
    C = load_connectome(cfg)
    leadfield = load_leadfield(cfg, C.shape[0]) if cfg["eeg"].get("enabled", False) else None
    settings = simulation_settings(cfg)
    shapes = expected_shapes(cfg, n, C)
    signature = json.dumps(generation_signature(cfg, C, leadfield), sort_keys=True)

    names, _, _, _ = inferred_params(cfg)
    theta_all = sample_theta(cfg, n, np.random.default_rng(cfg["seed"]))
    dataset_features = [name for name in shapes if name not in ("theta", "valid")]

    with h5py.File(path, "a") as f:
        if "theta" not in f:
            for name, shape in shapes.items():
                f.create_dataset(name, shape=shape, dtype="bool" if name == "valid" else "float32")
            f["theta"][:] = theta_all
            f.attrs["n_done"] = 0
            f.attrs["generation_signature"] = signature
            f.attrs["config"] = json.dumps(cfg, sort_keys=True)
            f.attrs["inferred_parameters"] = json.dumps(names)
            f.attrs["feature_datasets"] = json.dumps(dataset_features)
        else:
            if f.attrs.get("generation_signature", "") != signature:
                raise SystemExit(
                    f"{path} was generated with different simulator/prior/modality settings. "
                    "Choose a new paths.dataset or remove this specific dataset file before regenerating."
                )
            for name, shape in shapes.items():
                if name not in f or f[name].shape != shape:
                    raise SystemExit(f"{path} has an incompatible or incomplete {name!r} dataset; choose a new paths.dataset.")
            if not np.array_equal(f["theta"][:], theta_all):
                raise SystemExit(f"{path} contains different parameter draws; choose a new paths.dataset.")

        start = int(f.attrs["n_done"])
        if start > n:
            raise SystemExit(f"{path} has n_done={start}, which exceeds dataset.n_sims={n}")
        print(f"Dataset: {n} simulations, {start} already done, modalities={list(dataset_features)}, device={device}")
        print(f"Simulated duration: {settings[2]:.1f} s per sample; batch size={dcfg['sim_batch_size']}")
        t0 = time.time()
        bs = dcfg["sim_batch_size"]
        for s in tqdm(range(start, n, bs), desc="batches"):
            e = min(s + bs, n)
            batch_features, valid = run_batch(
                cfg, C, leadfield, theta_all[s:e], cfg["seed"] * 1000 + s, device, settings
            )
            for name, values in batch_features.items():
                f[name][s:e] = values
            f["valid"][s:e] = valid
            f.attrs["n_done"] = e
            f.flush()
        print(f"Finished in {(time.time() - t0) / 60:.1f} min")

    with h5py.File(path, "r") as f:
        valid = f["valid"][:]
        theta = f["theta"][:]
        diagnostic_features, diagnostic_names = [], []
        if cfg["fmri"].get("enabled", True):
            diagnostic_features.append(f["scalars"][:])
            diagnostic_names.extend(SCALAR_NAMES)
        if cfg["eeg"].get("enabled", False):
            eeg_summary = f["eeg_bp"][:].reshape(n, cfg["eeg"]["n_channels"], len(EEG_BANDS)).mean(axis=1)
            diagnostic_features.append(eeg_summary)
            diagnostic_names.extend(f"eeg_{band}" for band in EEG_BANDS)

    failure_rate = 1.0 - float(valid.mean())
    print(f"\nFailed/unusable simulations: {100 * failure_rate:.1f}% (target < 5%)")
    if valid.any():
        names, columns, _, _ = inferred_params(cfg)
        diagnostic_features = np.hstack(diagnostic_features)
        out = ensure_dir(cfg["paths"]["results"])
        plot_path = out / "prior_predictive.png"
        plot_prior_predictive_multi(
            theta[:, columns], names, diagnostic_features, diagnostic_names, valid, plot_path
        )
        print(f"Prior predictive plot saved: {plot_path}")
    else:
        raise RuntimeError("No valid simulations were generated; inspect simulator settings and priors.")

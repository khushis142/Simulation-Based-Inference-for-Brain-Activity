"""
FILE PURPOSE: projects whole-brain excitatory activity to EEG sensors and adds sensor noise.
The synthetic lead field is only a pipeline placeholder; replace it with an MNE-derived field before real-data work.
"""
from pathlib import Path

import numpy as np


def make_synthetic_leadfield(n_channels=62, n_regions=68, seed=0):
    """make_synthetic_leadfield(n_channels, n_regions, seed): creates a deterministic, geometry-based placeholder lead field.
    Returns a row-normalized matrix [n_channels, n_regions]; it is for pipeline tests, not physiological conclusions."""
    if n_channels < 1 or n_regions < 1:
        raise ValueError("n_channels and n_regions must be positive")
    rng = np.random.default_rng(seed)
    electrodes = rng.normal(size=(n_channels, 3))
    electrodes[:, 2] = np.abs(electrodes[:, 2])
    electrodes /= np.linalg.norm(electrodes, axis=1, keepdims=True).clip(min=1e-12)
    sources = rng.normal(size=(n_regions, 3))
    sources /= np.linalg.norm(sources, axis=1, keepdims=True).clip(min=1e-12)
    sources *= rng.uniform(0.35, 0.7, size=(n_regions, 1))
    distances = np.linalg.norm(electrodes[:, None, :] - sources[None, :, :], axis=-1)
    leadfield = 1.0 / np.maximum(distances, 1e-6) ** 2
    leadfield -= leadfield.mean(axis=0, keepdims=True)
    leadfield /= np.linalg.norm(leadfield, axis=1, keepdims=True).clip(min=1e-12)
    return leadfield.astype(np.float32)


def load_leadfield(cfg, n_regions):
    """load_leadfield(cfg, n_regions): loads a configured .npy/.csv lead field or creates the synthetic placeholder.
    The result must be finite and have shape [eeg.n_channels, n_regions]."""
    eeg = cfg["eeg"]
    path = eeg.get("leadfield_path")
    if path is None:
        print(f"WARNING: using a SYNTHETIC placeholder lead field ({eeg['n_channels']} channels). "
              "Replace it in roadmap Step 3 (eeg.leadfield_path).")
        leadfield = make_synthetic_leadfield(eeg["n_channels"], n_regions, eeg.get("leadfield_seed", 0))
    else:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"configured EEG lead field does not exist: {path}")
        if path.suffix.lower() == ".npy":
            leadfield = np.load(path).astype(np.float32)
        elif path.suffix.lower() == ".csv":
            leadfield = np.loadtxt(path, delimiter=",", dtype=np.float32)
        else:
            raise ValueError("EEG lead field must be a .npy or .csv file")
    expected = (eeg["n_channels"], n_regions)
    if leadfield.shape != expected:
        raise ValueError(f"EEG lead field has shape {leadfield.shape}; expected {expected}")
    if not np.isfinite(leadfield).all():
        raise ValueError("EEG lead field contains NaN or infinite values")
    return leadfield.astype(np.float32, copy=False)


def neural_to_eeg(E_fast, L, noise_rel=0.1, seed=0):
    """neural_to_eeg(E_fast, L, noise_rel, seed): projects [batch, regions, time] activity through L [channels, regions],
    adds repeatable white sensor noise, removes channel offsets, and applies average reference."""
    E = np.asarray(E_fast, dtype=np.float32)
    leadfield = np.asarray(L, dtype=np.float32)
    if E.ndim != 3 or leadfield.ndim != 2 or E.shape[1] != leadfield.shape[1]:
        raise ValueError("E_fast must be [batch, regions, time] and L [channels, regions]")
    if noise_rel < 0:
        raise ValueError("noise_rel must be non-negative")
    if not np.isfinite(E).all() or not np.isfinite(leadfield).all():
        raise ValueError("EEG inputs must contain only finite values")
    eeg = np.einsum("cn,bnt->bct", leadfield, E, optimize=True)
    eeg -= eeg.mean(axis=-1, keepdims=True)
    if noise_rel:
        noise = np.random.default_rng(seed).standard_normal(eeg.shape).astype(np.float32)
        eeg += noise_rel * eeg.std(axis=-1, keepdims=True) * noise
    eeg -= eeg.mean(axis=1, keepdims=True)
    return eeg.astype(np.float32, copy=False)


def project_to_sensors(E, leadfield, sensor_noise_rel=0.1, seed=0):
    """project_to_sensors(E, leadfield, sensor_noise_rel, seed): compatibility name for the EEG sensor projection."""
    return neural_to_eeg(E, leadfield, sensor_noise_rel, seed)

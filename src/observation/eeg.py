"""
FILE PURPOSE: projects whole-brain excitatory activity to EEG sensors and adds sensor noise.
The synthetic lead field is only a pipeline placeholder; replace it with an MNE-derived lead field before real-data work.
"""
import pathlib

import numpy as np


"""
make_synthetic_leadfield(n_channels, n_regions, seed): generates a deterministic, row-normalized placeholder lead field.
Output [n_channels, n_regions]. It is useful for exercising the pipeline, not for physiological conclusions.
"""
def make_synthetic_leadfield(n_channels, n_regions, seed=0):
    rng = np.random.default_rng(seed)
    leadfield = rng.standard_normal((n_channels, n_regions)).astype(np.float32)
    leadfield /= np.linalg.norm(leadfield, axis=1, keepdims=True).clip(min=1e-12)
    return leadfield


"""
load_leadfield(cfg, n_regions): loads the configured .npy lead field or creates the deterministic synthetic placeholder.
The matrix must have shape [eeg.n_channels, n_regions] and finite values.
"""
def load_leadfield(cfg, n_regions):
    eeg = cfg["eeg"]
    path = eeg.get("leadfield_path")
    if path is None:
        print("[EEG] using a SYNTHETIC placeholder lead field")
        leadfield = make_synthetic_leadfield(eeg["n_channels"], n_regions, eeg.get("leadfield_seed", 0))
    else:
        path = pathlib.Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"configured EEG lead field does not exist: {path}")
        leadfield = np.load(path).astype(np.float32)
    expected = (eeg["n_channels"], n_regions)
    if leadfield.shape != expected:
        raise ValueError(f"EEG lead field has shape {leadfield.shape}; expected {expected}")
    if not np.isfinite(leadfield).all():
        raise ValueError("EEG lead field contains NaN or infinite values")
    return leadfield


"""
project_to_sensors(E, leadfield, sensor_noise_rel, seed): maps E [B, regions, time] to noisy EEG [B, channels, time].
Noise standard deviation is sensor_noise_rel times the standard deviation of each simulated sensor signal.
"""
def project_to_sensors(E, leadfield, sensor_noise_rel=0.1, seed=0):
    E = np.asarray(E, dtype=np.float32)
    leadfield = np.asarray(leadfield, dtype=np.float32)
    if E.ndim != 3 or leadfield.ndim != 2 or E.shape[1] != leadfield.shape[1]:
        raise ValueError("E must be [batch, regions, time] and leadfield [channels, regions]")
    if sensor_noise_rel < 0:
        raise ValueError("sensor_noise_rel must be non-negative")
    eeg = np.einsum("cn,bnt->bct", leadfield, E, optimize=True)
    if sensor_noise_rel:
        scale = eeg.std(axis=-1, keepdims=True)
        noise = np.random.default_rng(seed).standard_normal(eeg.shape).astype(np.float32)
        eeg = eeg + sensor_noise_rel * scale * noise
    return eeg.astype(np.float32, copy=False)

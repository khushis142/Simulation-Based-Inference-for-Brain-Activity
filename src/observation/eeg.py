"""
FILE PURPOSE: EEG observation model (roadmap Step 5, EEG part): turns fast neural activity E(t) of all regions into
scalp EEG with a lead field matrix L (channels x regions):  EEG(t) = L @ E(t) + sensor noise, then average reference.
Prototype: a SYNTHETIC placeholder lead field is used unless a real matrix file is given in the config.
Roadmap Step 3 (decide atlas with the mentor) + MNE-Python (template head, 62-channel LEMON layout) replaces it.
"""
import os
import numpy as np


"""
make_synthetic_leadfield(n_channels, n_regions, seed): builds a fake but plausible lead field.
Electrodes are random points on the upper half of a unit sphere (the scalp); regions are random points inside it
(radius 0.35-0.7, the "cortex"). The gain from region j to electrode c falls with distance, 1 / dist^2, so every
electrode mostly sees the regions below it. Columns are re-referenced to the channel average and the matrix is
divided by its largest absolute value. Returns float array [n_channels, n_regions].
"""
def make_synthetic_leadfield(n_channels=62, n_regions=68, seed=0):
    rng = np.random.default_rng(seed)
    el = rng.normal(size=(n_channels, 3))
    el[:, 2] = np.abs(el[:, 2])
    el /= np.linalg.norm(el, axis=1, keepdims=True)
    src = rng.normal(size=(n_regions, 3))
    src = src / np.linalg.norm(src, axis=1, keepdims=True) * rng.uniform(0.35, 0.7, size=(n_regions, 1))
    dist = np.linalg.norm(el[:, None, :] - src[None, :, :], axis=-1)
    L = 1.0 / dist ** 2
    L -= L.mean(axis=0, keepdims=True)
    return L / np.abs(L).max()


"""
load_leadfield(cfg, n_regions): returns the lead field L [channels, regions] as float32.
If cfg["eeg"]["leadfield_path"] points to a .npy or .csv file, that matrix is used (its number of columns must equal the
number of connectome regions). Otherwise the synthetic placeholder is used and a warning is printed.
"""
def load_leadfield(cfg, n_regions):
    e = cfg["eeg"]
    path = e.get("leadfield_path")
    if path and os.path.exists(path):
        L = np.load(path) if path.endswith(".npy") else np.loadtxt(path, delimiter=",")
        assert L.ndim == 2 and L.shape[1] == n_regions, f"lead field must be channels x {n_regions} regions"
        print(f"[leadfield] loaded {path}, shape {L.shape}")
    else:
        print(f"WARNING: using a SYNTHETIC placeholder lead field ({e['n_channels']} channels). "
              "Replace it in roadmap Step 3 (eeg.leadfield_path).")
        L = make_synthetic_leadfield(e["n_channels"], n_regions, e.get("leadfield_seed", 0))
    return L.astype(np.float32)


"""
neural_to_eeg(E_fast, L, noise_rel, seed): full EEG observation model.
Input  E_fast: tensor or array [B, N, T] fast neural activity.  L: lead field [C, N].
       noise_rel: sensor noise std as a fraction of each channel's signal std (0.1 = 10%).
Output numpy float32 [B, C, T]: EEG after adding white sensor noise and re-referencing to the average of all channels.
The constant offset is removed per channel (EEG amplifiers do not record DC). Amplitude units are arbitrary; that is why
all EEG features are scale-free (relative band power).
"""
def neural_to_eeg(E_fast, L, noise_rel=0.1, seed=0):
    E = np.asarray(E_fast, dtype=np.float64)
    eeg = np.einsum("cn,bnt->bct", np.asarray(L, dtype=np.float64), E)
    eeg -= eeg.mean(axis=-1, keepdims=True)
    rng = np.random.default_rng(seed)
    eeg += noise_rel * eeg.std(axis=-1, keepdims=True) * rng.standard_normal(eeg.shape)
    eeg -= eeg.mean(axis=1, keepdims=True)
    return eeg.astype(np.float32)

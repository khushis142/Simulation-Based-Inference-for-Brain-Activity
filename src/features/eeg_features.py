"""
FILE PURPOSE: turns EEG time series into summary features (roadmap Step 6, EEG part). Pure NumPy/SciPy, no PyTorch.
Feature = log RELATIVE band power per channel and band (power in the band / power in 1-40 Hz). Relative power is
scale-free, so simulated EEG (arbitrary units) and real EEG (microvolts) can be compared. The SAME function must later be
used for real LEMON EEG (roadmap Step 13).
"""
import numpy as np
from scipy.signal import welch

# EEG_BANDS: frequency bands in Hz (delta, theta, alpha, beta, gamma), as in the handoff (Section 5).
EEG_BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}


def compute_eeg_features(eeg, fs_hz, bands=None, nperseg_s=2.0):
    """compute_eeg_features(eeg, fs_hz, bands, nperseg_s): features for n recordings at once.
    Input  eeg: array [n, C, T] (channels x time). fs_hz: sampling rate. nperseg_s: Welch window length in seconds (2 s ->
    0.5 Hz resolution).
    Output bp  [n, C * n_bands]  log relative band power, ordered channel by channel (ch0-delta, ch0-theta, ..., ch1-delta, ...).
           ok  [n] bool          False if the recording has NaN/inf or a flat channel (those rows are zero-filled)."""
    bands = bands or EEG_BANDS
    eeg = np.asarray(eeg, dtype=np.float64)
    n, C, T = eeg.shape
    ok = np.isfinite(eeg).all(axis=(1, 2)) & (eeg.std(axis=-1).min(axis=-1) > 1e-12)
    eeg = np.where(ok[:, None, None], eeg, 0.0)
    f, pxx = welch(eeg, fs=fs_hz, nperseg=min(int(nperseg_s * fs_hz), T), axis=-1)
    total = pxx[..., (f >= 1) & (f < 40)].sum(-1) + 1e-30
    bp = np.stack([np.log(pxx[..., (f >= lo) & (f < hi)].sum(-1) / total + 1e-12) for lo, hi in bands.values()], axis=-1)
    bp = bp.reshape(n, C * len(bands))
    bp[~ok] = 0.0
    return bp.astype(np.float32), ok


def eeg_feature_names(n_channels, bands=None):
    """eeg_feature_names(n_channels, bands): names like "ch00_alpha", in the same order as compute_eeg_features."""
    bands = bands or EEG_BANDS
    return [f"ch{c:02d}_{b}" for c in range(n_channels) for b in bands]


def compute_eeg_fc(eeg):
    """compute_eeg_fc(eeg): EEG functional connectivity = correlation between every pair of channels over time.
    Why: G is the coupling BETWEEN regions; band power describes every channel on its own, while channel-to-channel
    correlation changes directly with coupling (like FC for fMRI). Scale-free. Note: with real EEG, part of the correlation
    comes from volume conduction (the lead field mixes sources), so FC must be computed the same way for simulated and real data.
    Input eeg [n, C, T]. Output upper triangle [n, C*(C-1)/2] (float32)."""
    x = np.asarray(eeg, dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    x /= x.std(axis=-1, keepdims=True) + 1e-12
    fc = np.matmul(x, np.swapaxes(x, 1, 2)) / x.shape[-1]
    iu = np.triu_indices(x.shape[1], 1)
    return fc[:, iu[0], iu[1]].astype(np.float32)

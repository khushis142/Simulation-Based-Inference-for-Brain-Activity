"""
FILE PURPOSE: turns BOLD time series into summary features (roadmap Step 6, fMRI part). Pure NumPy/SciPy, no PyTorch.
The SAME function must later be used for real LEMON data (roadmap Step 13), so every feature is scale-free
(BOLD is z-scored, absolute amplitude is never used because real BOLD has arbitrary units).
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

"""
SCALAR_NAMES: names of the 4 scalar features, in the order they are stored.
"""
SCALAR_NAMES = ["mean_fc", "std_fc", "corr_fc_sc", "log_lowhigh_power"]


"""
zscore(x, eps): subtracts the mean and divides by the standard deviation along the last axis (time), per region.
"""
def zscore(x, eps=1e-8):
    return (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + eps)


"""
bandpass(x, tr_s, low_hz, high_hz, order): zero-phase Butterworth band-pass filter along the last axis.
"""
def bandpass(x, tr_s, low_hz=0.01, high_hz=0.1, order=2):
    sos = butter(order, [low_hz, high_hz], btype="band", fs=1.0 / tr_s, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


"""
compute_fmri_features(bold, C, tr_s, band): computes features for n recordings at once.
Input  bold: array [n, N, T] (regions x time, raw BOLD). C: connectome [N, N]. tr_s: sampling time in seconds.
Output fc_up    [n, N*(N-1)/2]  functional connectivity (correlation of every region pair), upper triangle,
                                computed from band-passed (0.01-0.1 Hz) and z-scored BOLD.
       scalars  [n, 4]          mean FC; std of FC; correlation between FC and structural connectome C (upper triangles);
                                log of (power 0.01-0.04 Hz) / (power 0.04-0.1 Hz), averaged over regions (from z-scored raw BOLD).
       ok       [n] bool        False if the recording has NaN/inf or a flat region (those rows are zero-filled).
"""
def compute_fmri_features(bold, C, tr_s, band=(0.01, 0.1)):
    bold = np.asarray(bold, dtype=np.float64)
    n, N, T = bold.shape
    ok = np.isfinite(bold).all(axis=(1, 2)) & (bold.std(axis=-1).min(axis=-1) > 1e-12)
    bold = np.where(ok[:, None, None], bold, 0.0)
    bold = bold + 1e-9 * np.random.default_rng(0).standard_normal(bold.shape) * (~ok)[:, None, None]

    z_raw = zscore(bold)
    f, pxx = welch(z_raw, fs=1.0 / tr_s, nperseg=min(64, T), axis=-1)
    lo = pxx[..., (f >= 0.01) & (f < 0.04)].sum(-1)
    hi = pxx[..., (f >= 0.04) & (f < 0.10)].sum(-1)
    log_ratio = np.log((lo / (hi + 1e-12)).mean(axis=-1) + 1e-12)

    z = zscore(bandpass(bold, tr_s, band[0], band[1]))
    fc = np.matmul(z, np.swapaxes(z, 1, 2)) / T
    iu = np.triu_indices(N, 1)
    fc_up = fc[:, iu[0], iu[1]]

    c_up = np.asarray(C, dtype=np.float64)[iu]
    c_cent = c_up - c_up.mean()
    fc_cent = fc_up - fc_up.mean(axis=1, keepdims=True)
    corr_fc_sc = (fc_cent @ c_cent) / (np.linalg.norm(fc_cent, axis=1) * np.linalg.norm(c_cent) + 1e-12)

    scalars = np.stack([fc_up.mean(axis=1), fc_up.std(axis=1), corr_fc_sc, log_ratio], axis=1)
    fc_up[~ok] = 0.0
    scalars[~ok] = 0.0
    return fc_up.astype(np.float32), scalars.astype(np.float32), ok

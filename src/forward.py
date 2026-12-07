"""
FILE PURPOSE: the complete forward model ("simulator" in SBI language), shared by scripts 02 and 03:
theta -> Wilson-Cowan whole-brain simulation -> fMRI (Balloon-Windkessel) and EEG (lead field) -> summary features.
"""
import numpy as np

from src.simulator.wilson_cowan import simulate_wc, check_neural_valid
from src.simulator.settings import simulation_settings, eeg_settings, fmri_enabled
from src.observation.fmri import neural_to_bold
from src.observation.eeg import neural_to_eeg
from src.features.fmri_features import compute_fmri_features
from src.features.eeg_features import compute_eeg_features, compute_eeg_fc


def run_forward(cfg, C, L, theta, seed, device="cpu", keep_raw=False):
    """run_forward(cfg, C, L, theta, seed, device, keep_raw): simulates one batch of parameter sets.
    Input  theta [B, 3] (G, P, sigma), C connectome [N, N], L lead field [channels, N] (or None if EEG is off).
    Output dict with
    fc_up [B, pairs], scalars [B, 4]   fMRI features (only if fMRI is enabled)
    eeg_bp [B, channels * 5]           EEG band powers (only if EEG is enabled)
    eeg_fc [B, channel pairs]          EEG channel-to-channel correlation (only if eeg.fc is true)
    valid [B] bool                     False for NaN/inf, frozen activity, saturation, or bad BOLD/EEG
    and, if keep_raw is True, also E, E_fast, bold, eeg (raw signals, for plots and checks only; missing ones are None).
    Saturated simulations (time-mean E above 0.98 or below 0.02 in every region) are marked invalid: their EEG is only noise.
    The same seed gives the same noise, so a run can be repeated exactly."""
    sim, fm = cfg["simulator"], cfg["fmri"]
    n_steps, save_every, _ = simulation_settings(cfg)
    fast_every, fast_start, fast_steps = eeg_settings(cfg)
    res = simulate_wc(theta, C, n_steps, sim["dt_ms"], save_every, sim["constants"], seed, device,
                      fast_every=fast_every, fast_start=fast_start, fast_steps=fast_steps)
    E, E_fast = res if fast_every else (res, None)
    valid = check_neural_valid(E)
    m = E.mean(dim=-1)
    valid &= ~(((m > 0.98) | (m < 0.02)).all(dim=1)).numpy()
    out, bold, eeg = {}, None, None
    if fmri_enabled(cfg):
        bold = neural_to_bold(E, sim["save_dt_s"], fm["tr_s"], fm["n_tr"], fm["discard_s"], fm["balloon"])
        fc_up, scalars, ok_f = compute_fmri_features(bold, C, fm["tr_s"], (fm["band_low_hz"], fm["band_high_hz"]))
        out.update({"fc_up": fc_up, "scalars": scalars})
        valid &= ok_f
    if fast_every:
        eeg = neural_to_eeg(E_fast.numpy(), L, cfg["eeg"]["sensor_noise_rel"], seed)
        eeg_bp, ok_e = compute_eeg_features(eeg, cfg["eeg"]["fs_hz"])
        out["eeg_bp"] = eeg_bp
        if cfg["eeg"].get("fc", False):
            out["eeg_fc"] = compute_eeg_fc(eeg)
        valid &= ok_e
    out["valid"] = valid
    if keep_raw:
        out.update({"E": E, "E_fast": E_fast, "bold": bold, "eeg": eeg})
    return out

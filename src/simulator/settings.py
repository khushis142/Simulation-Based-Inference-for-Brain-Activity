"""
FILE PURPOSE: converts the time settings in the config (seconds, milliseconds) into the integer numbers the simulator needs.
The fMRI and EEG windows are captured from one simulation; EEG-only runs use the shorter EEG duration.
"""
import numpy as np


def fmri_enabled(cfg):
    """fmri_enabled(cfg): True if the fMRI observation model is switched on (default True for old configs)."""
    return bool(cfg.get("fmri", {}).get("enabled", True))


def eeg_enabled(cfg):
    """eeg_enabled(cfg): True if the EEG observation model is switched on."""
    return bool(cfg.get("eeg", {}).get("enabled", False))


def simulation_settings(cfg):
    """simulation_settings(cfg): derives the number of Euler steps, slow-save interval, and duration required by every enabled
    modality. Returns (n_steps, save_every, total_s); n_steps is rounded up to a whole slow-save interval."""
    sim, fm, eeg = cfg["simulator"], cfg["fmri"], cfg["eeg"]
    if sim["dt_ms"] <= 0 or sim["save_dt_s"] <= 0:
        raise ValueError("simulator.dt_ms and simulator.save_dt_s must be positive")
    save_steps = sim["save_dt_s"] * 1000 / sim["dt_ms"]
    save_every = int(round(save_steps))
    if save_every < 1 or abs(save_steps - save_every) > 1e-9:
        raise ValueError("simulator.save_dt_s must be a whole number of simulator steps")
    if not fmri_enabled(cfg) and not eeg_enabled(cfg):
        raise ValueError("At least one observation modality (fmri or eeg) must be enabled")

    durations = []
    if fmri_enabled(cfg):
        durations.append(fm["discard_s"] + (fm["n_tr"] + 1) * fm["tr_s"])
        tr_steps = fm["tr_s"] / sim["save_dt_s"]
        if abs(tr_steps - round(tr_steps)) > 1e-8:
            raise ValueError("fmri.tr_s must be a whole number of simulator.save_dt_s intervals")
    if eeg_enabled(cfg):
        if eeg["fs_hz"] <= 0:
            raise ValueError("eeg.fs_hz must be positive")
        eeg_every = int(round(1000 / eeg["fs_hz"] / sim["dt_ms"]))
        if eeg_every < 1 or abs(eeg_every * sim["dt_ms"] * eeg["fs_hz"] / 1000 - 1) > 1e-9:
            raise ValueError("eeg.fs_hz must correspond to a whole number of simulator steps")
        samples = eeg["window_s"] * eeg["fs_hz"]
        if abs(samples - round(samples)) > 1e-8:
            raise ValueError("eeg.window_s * eeg.fs_hz must be a whole number of samples")
        eeg_start = fm["discard_s"] if fmri_enabled(cfg) else eeg["discard_s"]
        start_step = int(round(eeg_start * 1000 / sim["dt_ms"]))
        if start_step % eeg_every:
            raise ValueError("the EEG recording start time must align with the configured EEG sampling interval")
        durations.append(eeg_start + eeg["window_s"])

    total_s = max(durations)
    n_steps_exact = total_s * 1000 / sim["dt_ms"]
    n_steps = int(round(n_steps_exact))
    if abs(n_steps_exact - n_steps) > 1e-8:
        n_steps = int(np.ceil(n_steps_exact))
    n_steps = ((n_steps + save_every - 1) // save_every) * save_every
    return n_steps, save_every, total_s


def eeg_recording_settings(cfg):
    """eeg_recording_settings(cfg): returns the EEG sample interval, start step, and sample count, or None when EEG is disabled.
    The window starts after the fMRI warm-up when fMRI is enabled; otherwise it starts after eeg.discard_s."""
    if not eeg_enabled(cfg):
        return None
    simulation_settings(cfg)
    sim, fm, eeg = cfg["simulator"], cfg["fmri"], cfg["eeg"]
    every = int(round(1000 / eeg["fs_hz"] / sim["dt_ms"]))
    start_s = fm["discard_s"] if fmri_enabled(cfg) else eeg["discard_s"]
    start_step = int(round(start_s * 1000 / sim["dt_ms"]))
    n_samples = int(round(eeg["window_s"] * eeg["fs_hz"]))
    return every, start_step, n_samples


def eeg_settings(cfg):
    """eeg_settings(cfg): returns (fast_every, fast_start, fast_steps) in Euler steps for averaged EEG capture,
    or (0, 0, 0) when EEG is disabled."""
    recording = eeg_recording_settings(cfg)
    if recording is None:
        return 0, 0, 0
    every, start, samples = recording
    return every, start, every * samples

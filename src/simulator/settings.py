"""
FILE PURPOSE: converts the time settings in the config (seconds, milliseconds) into the integer numbers the simulator needs.
"""

"""
simulation_settings(cfg): derives from the config the number of Euler steps, how many steps are averaged per saved sample,
and the total simulated seconds needed by every enabled modality.
Returns (n_steps, save_every, total_s). n_steps is a multiple of save_every.
"""
def simulation_settings(cfg):
    sim, fm, eeg = cfg["simulator"], cfg["fmri"], cfg["eeg"]
    save_every = int(round(sim["save_dt_s"] * 1000 / sim["dt_ms"]))
    if save_every < 1 or abs(save_every * sim["dt_ms"] / 1000 - sim["save_dt_s"]) > 1e-9:
        raise ValueError("simulator.save_dt_s must be a whole number of simulator steps")
    if not fm.get("enabled", True) and not eeg.get("enabled", False):
        raise ValueError("At least one observation modality (fmri or eeg) must be enabled")

    durations = []
    if fm.get("enabled", True):
        durations.append(fm["discard_s"] + (fm["n_tr"] + 1) * fm["tr_s"])
    if eeg.get("enabled", False):
        eeg_start = fm["discard_s"] if fm.get("enabled", True) else eeg["discard_s"]
        durations.append(eeg_start + eeg["window_s"])
        eeg_every = int(round(1000 / eeg["fs_hz"] / sim["dt_ms"]))
        if eeg_every < 1 or abs(eeg_every * sim["dt_ms"] * eeg["fs_hz"] / 1000 - 1) > 1e-9:
            raise ValueError("eeg.fs_hz must correspond to a whole number of simulator steps")
        if abs(eeg["window_s"] * eeg["fs_hz"] - round(eeg["window_s"] * eeg["fs_hz"])) > 1e-8:
            raise ValueError("eeg.window_s * eeg.fs_hz must be a whole number of samples")
        start_step = int(round(eeg_start * 1000 / sim["dt_ms"]))
        if start_step % eeg_every:
            raise ValueError("the EEG recording start time must align with the configured EEG sampling interval")
    if fm.get("enabled", True):
        tr_steps = fm["tr_s"] / sim["save_dt_s"]
        if abs(tr_steps - round(tr_steps)) > 1e-8:
            raise ValueError("fmri.tr_s must be a whole number of simulator.save_dt_s intervals")

    total_s = max(durations)
    n_steps = int(round(total_s * 1000 / sim["dt_ms"]))
    n_steps = ((n_steps + save_every - 1) // save_every) * save_every
    return n_steps, save_every, total_s


"""
eeg_recording_settings(cfg): returns the sample interval, start step, and sample count for the EEG window.
The EEG window follows the fMRI warm-up when fMRI is enabled; otherwise it follows eeg.discard_s.
"""
def eeg_recording_settings(cfg):
    sim, fm, eeg = cfg["simulator"], cfg["fmri"], cfg["eeg"]
    if not eeg.get("enabled", False):
        return None
    every = int(round(1000 / eeg["fs_hz"] / sim["dt_ms"]))
    start_s = fm["discard_s"] if fm.get("enabled", True) else eeg["discard_s"]
    start_step = int(round(start_s * 1000 / sim["dt_ms"]))
    n_samples = int(round(eeg["window_s"] * eeg["fs_hz"]))
    return every, start_step, n_samples

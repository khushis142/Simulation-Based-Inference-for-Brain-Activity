"""
FILE PURPOSE: converts the time settings in the config (seconds, milliseconds) into the integer numbers the simulator needs.
Two cases:
  fMRI ON  (fmri.enabled: true):  simulate fmri.discard_s + n_tr * TR seconds (minutes of brain time, slow);
                                  the EEG window starts after fmri.discard_s.
  fMRI OFF (fmri.enabled: false): simulate only eeg.discard_s + eeg.window_s seconds (about 25 s, about 18x cheaper).
"""


"""
fmri_enabled(cfg): True if the fMRI observation model is switched on (default True for old configs).
"""
def fmri_enabled(cfg):
    return bool(cfg.get("fmri", {}).get("enabled", True))


"""
eeg_enabled(cfg): True if the EEG observation model is switched on.
"""
def eeg_enabled(cfg):
    return bool(cfg.get("eeg", {}).get("enabled", False))


"""
simulation_settings(cfg): number of Euler steps, how many steps are averaged per slow saved sample (simulator.save_dt_s),
and the total simulated seconds (see the two cases above). Returns (n_steps, save_every, total_s).
n_steps is a multiple of save_every.
"""
def simulation_settings(cfg):
    sim = cfg["simulator"]
    save_every = int(round(sim["save_dt_s"] * 1000 / sim["dt_ms"]))
    if fmri_enabled(cfg):
        fm = cfg["fmri"]
        total_s = fm["discard_s"] + fm["n_tr"] * fm["tr_s"] + fm["tr_s"]
    else:
        assert eeg_enabled(cfg), "switch on at least one of fmri / eeg"
        total_s = cfg["eeg"]["discard_s"] + cfg["eeg"]["window_s"]
    n_steps = int(round(total_s * 1000 / sim["dt_ms"]))
    n_steps -= n_steps % save_every
    return n_steps, save_every, total_s


"""
eeg_settings(cfg): derives the fast EEG recording window from the config section `eeg`.
The window starts after the warm-up (fmri.discard_s if fMRI is on, otherwise eeg.discard_s) and lasts eeg.window_s seconds,
sampled at eeg.fs_hz. Returns (fast_every, fast_start, fast_steps) in Euler steps, or (0, 0, 0) if EEG is switched off.
eeg.fs_hz must divide 1000 / simulator.dt_ms exactly (with dt 2 ms: 250 Hz or 125 Hz).
"""
def eeg_settings(cfg):
    if not eeg_enabled(cfg):
        return 0, 0, 0
    e = cfg["eeg"]
    dt_ms = cfg["simulator"]["dt_ms"]
    fast_every = int(round(1000.0 / e["fs_hz"] / dt_ms))
    assert abs(fast_every * dt_ms - 1000.0 / e["fs_hz"]) < 1e-6, "eeg.fs_hz must give a whole number of Euler steps"
    start_s = cfg["fmri"]["discard_s"] if fmri_enabled(cfg) else e["discard_s"]
    fast_start = int(round(start_s * 1000 / dt_ms))
    fast_steps = int(round(e["window_s"] * 1000 / dt_ms))
    fast_steps -= fast_steps % fast_every
    n_steps, _, _ = simulation_settings(cfg)
    fast_steps = min(fast_steps, n_steps - fast_start - (n_steps - fast_start) % fast_every)
    return fast_every, fast_start, fast_steps

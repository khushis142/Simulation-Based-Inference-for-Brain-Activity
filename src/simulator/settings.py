"""
FILE PURPOSE: converts the time settings in the config (seconds, milliseconds) into the integer numbers the simulator needs.
"""

"""
simulation_settings(cfg): derives from the config the number of Euler steps, how many steps are averaged per saved sample,
and the total simulated seconds (discard + n_tr * TR + one extra TR).
Returns (n_steps, save_every, total_s). n_steps is a multiple of save_every.
"""
def simulation_settings(cfg):
    sim, fm = cfg["simulator"], cfg["fmri"]
    save_every = int(round(sim["save_dt_s"] * 1000 / sim["dt_ms"]))
    total_s = fm["discard_s"] + fm["n_tr"] * fm["tr_s"] + fm["tr_s"]
    n_steps = int(round(total_s * 1000 / sim["dt_ms"]))
    n_steps -= n_steps % save_every
    return n_steps, save_every, total_s

"""
FILE PURPOSE: one place for the model parameters and their priors (roadmap Step 9).
The simulator always takes theta [n, 3] = (G, P, sigma). The config chooses which of them are INFERRED
(prior.infer, e.g. [G, P, sigma] or [G]); the others are fixed at simulator.fixed_P / simulator.fixed_sigma.
Every inferred parameter has a uniform prior prior.<name>: [low, high].
"""
import numpy as np

# PARAM_NAMES: column order of theta in the simulator and in the dataset file.
PARAM_NAMES = ["G", "P", "sigma"]


def inferred_params(cfg):
    """inferred_params(cfg): returns (names, columns, lows, highs) of the inferred parameters, in PARAM_NAMES order.
    names: list like ["G", "P", "sigma"]; columns: their column index in theta; lows / highs: float arrays [k].
    Also accepts the old one-parameter config style (prior.G_low / prior.G_high)."""
    pr = cfg["prior"]
    if "infer" not in pr:
        return ["G"], [0], np.array([pr["G_low"]], float), np.array([pr["G_high"]], float)
    names = [n for n in PARAM_NAMES if n in pr["infer"]]
    cols = [PARAM_NAMES.index(n) for n in names]
    lows = np.array([pr[n][0] for n in names], float)
    highs = np.array([pr[n][1] for n in names], float)
    return names, cols, lows, highs


def sample_theta(cfg, n, rng):
    """sample_theta(cfg, n, rng): draws n full parameter sets [n, 3] (G, P, sigma): inferred parameters from their uniform priors,
    the others at their fixed values (G fixed at the middle of its range if it is not inferred)."""
    names, cols, lows, highs = inferred_params(cfg)
    sim = cfg["simulator"]
    theta = np.empty((n, 3), np.float32)
    theta[:, 0] = 0.5
    theta[:, 1] = sim["fixed_P"]
    theta[:, 2] = sim["fixed_sigma"]
    for c, lo, hi in zip(cols, lows, highs):
        theta[:, c] = rng.uniform(lo, hi, n)
    return theta


def param_label(name):
    """param_label(name): pretty name for plots and tables."""
    return {"sigma": "sigma (noise)", "G": "G (coupling)", "P": "P (drive)"}.get(name, name)

"""
FILE PURPOSE: rejection ABC (Approximate Bayesian Computation), the simplest simulation-based inference method.
Used ONLY as a baseline (roadmap Step 12): no neural network, no training.
Idea: keep the parameters of the training simulations whose features are closest to the observed features;
those kept parameters are (approximate) posterior samples.
"""
import numpy as np


def rejection_abc(X_ref, theta_ref, X_obs, n_keep=50, chunk=256):
    """rejection_abc(X_ref, theta_ref, X_obs, n_keep, chunk): for every observed feature vector, returns the theta values of the
    n_keep nearest reference simulations (Euclidean distance on standardised features).
    Input  X_ref [N, f] features of the reference (training) simulations, theta_ref [N] their parameters,
    X_obs [M, f] observations. Features must already be standardised (FeaturePreprocessor does that).
    Output samples [M, n_keep] and the acceptance rate n_keep / N.
    Weaknesses (why it is only a baseline): the distance treats every feature as equally important, and with a fixed
    simulation budget the kept samples come from a neighbourhood that is wider than the true posterior (too wide = underconfident)."""
    X_ref = np.asarray(X_ref, dtype=np.float64)
    theta_ref = np.asarray(theta_ref)
    ref_sq = (X_ref ** 2).sum(axis=1)
    out = []
    for s in range(0, X_obs.shape[0], chunk):
        xo = np.asarray(X_obs[s:s + chunk], dtype=np.float64)
        d2 = ref_sq[None, :] - 2.0 * xo @ X_ref.T + (xo ** 2).sum(axis=1)[:, None]
        idx = np.argpartition(d2, n_keep - 1, axis=1)[:, :n_keep]
        out.append(theta_ref[idx])
    return np.concatenate(out, axis=0), n_keep / X_ref.shape[0]

"""
FILE PURPOSE: save and load the test-set results of one inference method (own NRE, sbi NPE, rejection ABC) in ONE format,
so that script 07 can compare them. Every method writes <folder>/metrics.json and <folder>/posterior_test.npz.
"""
import os
import json
import numpy as np


def save_method(folder, post, ex, names, theta_true, info=None):
    """save_method(folder, post, ex, names, theta_true, info): writes the results of one method.
    post / ex: output of summarize_multi (metrics and extras per parameter). theta_true [M, k]. info: any other numbers
    (training time, settings) for metrics.json."""
    json.dump({**(info or {}), "names": list(names), "posterior_test": post}, open(os.path.join(folder, "metrics.json"), "w"), indent=2)
    arrays = {f"{key}_{n}": ex[n][key] for n in names for key in ("mean", "std", "pit", "crps", "cov_levels", "cov_values")}
    np.savez(os.path.join(folder, "posterior_test.npz"), names=np.array(names), theta_true=theta_true, **arrays)


def load_method(folder):
    """load_method(folder): reads what save_method wrote. Returns (metrics dict, arrays dict) or None if the folder has no results.
    arrays has theta_true [M, k] and, per parameter n, mean_n, std_n, pit_n, crps_n, cov_levels_n, cov_values_n."""
    if not os.path.exists(os.path.join(folder, "metrics.json")):
        return None
    m = json.load(open(os.path.join(folder, "metrics.json")))
    z = dict(np.load(os.path.join(folder, "posterior_test.npz")))
    return m, z

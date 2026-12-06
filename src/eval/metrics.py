"""
FILE PURPOSE: evaluation numbers for a posterior over ONE parameter (roadmap Section 7). Pure NumPy.
Both our NRE and the sbi baseline produce posterior SAMPLES, so the same functions score both fairly.
"""
import numpy as np
from scipy import stats


"""
summarize_posterior(samples, theta_true, prior_low, prior_high): scores posteriors for M test simulations.
Input  samples [M, S]: S posterior samples per test simulation (in original parameter units).
       theta_true [M]: the true parameter values.
Output (metrics, extras):
  metrics: rmse (posterior mean vs truth), mae, contraction (mean posterior std / prior std; < 1 is good),
           coverage_50 and coverage_90 (fraction of truths inside the central 50% / 90% credible interval;
           should be about 0.5 / 0.9), pit_ks (Kolmogorov-Smirnov distance of the rank values to uniform; small is good).
  extras: arrays mean [M], std [M], pit [M] (rank of the truth inside its posterior samples; flat histogram = calibrated).
"""
def summarize_posterior(samples, theta_true, prior_low, prior_high):
    samples = np.asarray(samples, dtype=np.float64)
    theta_true = np.asarray(theta_true, dtype=np.float64)
    mean, std = samples.mean(axis=1), samples.std(axis=1)
    err = mean - theta_true
    prior_std = (prior_high - prior_low) / np.sqrt(12.0)
    metrics = {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
               "contraction": float(np.mean(std) / prior_std)}
    for level in (0.5, 0.9):
        lo = np.quantile(samples, (1 - level) / 2, axis=1)
        hi = np.quantile(samples, (1 + level) / 2, axis=1)
        metrics[f"coverage_{int(level * 100)}"] = float(np.mean((theta_true >= lo) & (theta_true <= hi)))
    pit = (samples < theta_true[:, None]).mean(axis=1)
    metrics["pit_ks"] = float(stats.kstest(pit, "uniform").statistic)
    return metrics, {"mean": mean, "std": std, "pit": pit}


"""
coverage_curve(samples, theta_true, levels): empirical coverage of central credible intervals for many levels.
Returns (levels, coverage). A calibrated posterior lies on the diagonal coverage = level.
"""
def coverage_curve(samples, theta_true, levels=None):
    levels = np.linspace(0.05, 0.95, 19) if levels is None else np.asarray(levels)
    samples = np.asarray(samples)
    cov = []
    for a in levels:
        lo = np.quantile(samples, (1 - a) / 2, axis=1)
        hi = np.quantile(samples, (1 + a) / 2, axis=1)
        cov.append(np.mean((theta_true >= lo) & (theta_true <= hi)))
    return levels, np.array(cov)

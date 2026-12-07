"""
FILE PURPOSE: evaluation numbers for posteriors (roadmap Section 7). Pure NumPy. summarize_posterior scores ONE parameter;
summarize_multi applies it to every parameter (marginals) and averages the scale-free numbers.
Both our NRE and the sbi baseline produce posterior SAMPLES, so the same functions score both fairly.
"""
import numpy as np
from scipy import stats


def summarize_posterior(samples, theta_true, prior_low, prior_high):
    """summarize_posterior(samples, theta_true, prior_low, prior_high): scores posteriors for M test simulations.
    Input  samples [M, S]: S posterior samples per test simulation (in original parameter units).
    theta_true [M]: the true parameter values.
    Output (metrics, extras):
    metrics: rmse (posterior mean vs truth), mae, nrmse = rmse / prior std (scale-free), contraction (mean posterior std / prior std; < 1 is good),
    coverage_50 and coverage_90 (fraction of truths inside the central 50% / 90% credible interval;
    should be about 0.5 / 0.9), pit_ks (Kolmogorov-Smirnov distance of the rank values to uniform; small is good),
    crps (mean CRPS of the posterior at the true value; lower is better) and
    crpss = 1 - crps / crps_of_the_prior (skill score as in LF-BSR; 0 = no better than the prior, 1 = perfect).
      extras: arrays mean [M], std [M], pit [M] (rank of the truth inside its posterior samples; flat histogram = calibrated)."""
    samples = np.asarray(samples, dtype=np.float64)
    theta_true = np.asarray(theta_true, dtype=np.float64)
    mean, std = samples.mean(axis=1), samples.std(axis=1)
    err = mean - theta_true
    prior_std = (prior_high - prior_low) / np.sqrt(12.0)
    metrics = {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
               "nrmse": float(np.sqrt(np.mean(err ** 2)) / prior_std),
               "contraction": float(np.mean(std) / prior_std)}
    for level in (0.5, 0.9):
        lo = np.quantile(samples, (1 - level) / 2, axis=1)
        hi = np.quantile(samples, (1 + level) / 2, axis=1)
        metrics[f"coverage_{int(level * 100)}"] = float(np.mean((theta_true >= lo) & (theta_true <= hi)))
    pit = (samples < theta_true[:, None]).mean(axis=1)
    metrics["pit_ks"] = float(stats.kstest(pit, "uniform").statistic)
    crps = crps_from_samples(samples, theta_true)
    crps_prior = crps_uniform(theta_true, prior_low, prior_high)
    metrics["crps"] = float(crps.mean())
    metrics["crpss"] = float(1.0 - crps.mean() / crps_prior.mean())
    return metrics, {"mean": mean, "std": std, "pit": pit, "crps": crps}


def crps_from_samples(samples, y):
    """crps_from_samples(samples, y): Continuous Ranked Probability Score of a sample-based distribution at the observed value y,
    CRPS = E|X - y| - 0.5 E|X - X'| (Gneiting & Raftery 2007; also eq. 8 in LF-BSR), one value per row.
    E|X - X'| is computed exactly from the sorted samples in O(S log S): (2 / S^2) * sum_i (2i - S - 1) x_(i).
    Input samples [M, S], y [M]. Output [M]. Lower is better; a point mass at the truth gives 0."""
    x = np.sort(np.asarray(samples, dtype=np.float64), axis=1)
    y = np.asarray(y, dtype=np.float64)
    S = x.shape[1]
    term1 = np.abs(x - y[:, None]).mean(axis=1)
    w = 2.0 * np.arange(1, S + 1) - S - 1
    term2 = 2.0 * (x * w[None, :]).sum(axis=1) / S ** 2
    return term1 - 0.5 * term2


def crps_uniform(y, a, b):
    """crps_uniform(y, a, b): exact CRPS of the uniform prior U(a, b) at the values y (the reference forecast for CRPSS).
    E|U - y| = ((y-a)^2 + (b-y)^2) / (2 (b-a)) for y inside [a, b], and E|U - U'| = (b - a) / 3."""
    y = np.asarray(y, dtype=np.float64)
    return ((y - a) ** 2 + (b - y) ** 2) / (2.0 * (b - a)) - (b - a) / 6.0


def coverage_curve(samples, theta_true, levels=None):
    """coverage_curve(samples, theta_true, levels): empirical coverage of central credible intervals for many levels.
    Returns (levels, coverage). A calibrated posterior lies on the diagonal coverage = level."""
    levels = np.linspace(0.05, 0.95, 19) if levels is None else np.asarray(levels)
    samples = np.asarray(samples)
    cov = []
    for a in levels:
        lo = np.quantile(samples, (1 - a) / 2, axis=1)
        hi = np.quantile(samples, (1 + a) / 2, axis=1)
        cov.append(np.mean((theta_true >= lo) & (theta_true <= hi)))
    return levels, np.array(cov)


# SCALE_FREE: metric names that can be averaged over parameters with different units.
SCALE_FREE = ["nrmse", "contraction", "coverage_50", "coverage_90", "pit_ks", "crpss"]


def summarize_multi(samples, theta_true, lows, highs, names):
    """summarize_multi(samples, theta_true, lows, highs, names): scores posteriors over k parameters, one marginal at a time.
    Input  samples [M, S, k] (original units), theta_true [M, k], lows / highs [k] prior ranges, names list of k strings.
    Output (metrics, extras):
    metrics = {name: {...summarize_posterior numbers...} for every parameter, "mean": average of SCALE_FREE numbers}
      extras  = {name: {mean, std, pit, crps, cov_levels, cov_values} for every parameter}"""
    samples = np.asarray(samples)
    theta_true = np.asarray(theta_true)
    metrics, extras = {}, {}
    for j, n in enumerate(names):
        m, ex = summarize_posterior(samples[:, :, j], theta_true[:, j], lows[j], highs[j])
        lv, cv = coverage_curve(samples[:, :, j], theta_true[:, j])
        ex.update({"cov_levels": lv, "cov_values": cv})
        metrics[n], extras[n] = m, ex
    metrics["mean"] = {k: float(np.mean([metrics[n][k] for n in names])) for k in SCALE_FREE}
    return metrics, extras

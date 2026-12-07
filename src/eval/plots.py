"""
FILE PURPOSE: all figures of the project (saved as PNG files, no window opens). Uses matplotlib only.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _save(fig, path):
    """_save(fig, path): tidies the layout, writes the figure to `path` and closes it."""
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_training_curves(history, path, chance=2 * np.log(2)):
    """plot_training_curves(history, path, chance): training and validation loss per epoch (left) and the balancing sum
    mean(sigmoid(l)) on true + shuffled pairs (right). Dashed lines: chance loss 1.386 and the ideal balancing value 1."""
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="validation")
    ax[0].axhline(chance, color="gray", ls="--", label="chance (1.386)")
    ax[0].set(xlabel="epoch", ylabel="summed BCE loss", title="Loss")
    ax[0].legend()
    ax[1].plot(ep, [h["val_balancing"] for h in history])
    ax[1].axhline(1.0, color="gray", ls="--")
    ax[1].axhspan(0.95, 1.05, color="green", alpha=0.1)
    ax[1].set(xlabel="epoch", ylabel="balancing sum", title="Balancing (should be about 1)")
    _save(fig, path)


def plot_recovery(theta_true, mean, std, path, title="Parameter recovery", parameter_name="G"):
    """plot_recovery(theta_true, mean, std, path, title, parameter_name): plots posterior mean and one-standard-deviation
    bars against the true parameter across test simulations. Points on the diagonal indicate accurate recovery."""
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.errorbar(theta_true, mean, yerr=std, fmt="o", ms=3, alpha=0.5, elinewidth=0.6)
    lim = [min(theta_true.min(), mean.min()), max(theta_true.max(), mean.max())]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set(xlabel=f"true {parameter_name}", ylabel=f"posterior mean of {parameter_name}", title=title)
    _save(fig, path)


def plot_calibration(pit, cov_levels, cov_values, path, title="Calibration", parameter_name="G"):
    """plot_calibration(pit, cov_levels, cov_values, path, title, parameter_name): plots rank values and empirical coverage.
    A flat rank histogram and a coverage curve on the diagonal indicate calibration."""
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    ax[0].hist(pit, bins=10, range=(0, 1), edgecolor="k")
    ax[0].axhline(len(pit) / 10, color="r", ls="--")
    ax[0].set(xlabel=f"rank of true {parameter_name} in its posterior", ylabel="count", title=title + ": rank histogram")
    ax[1].plot(cov_levels, cov_values, "o-")
    ax[1].plot([0, 1], [0, 1], "k--")
    ax[1].set(xlabel="credible level", ylabel="observed coverage", title="Coverage curve")
    _save(fig, path)


def plot_example_posteriors(grid, probs, g_true, path, k=6, parameter_name="G"):
    """plot_example_posteriors(grid, probs, g_true, path, k, parameter_name): plots posterior densities for the first k
    test simulations, with each true parameter value shown as a vertical line."""
    k = min(k, len(g_true))
    fig, ax = plt.subplots(1, k, figsize=(2.6 * k, 2.6), sharey=False)
    ax = np.atleast_1d(ax)
    dens = probs / (grid[1] - grid[0])
    for i in range(k):
        ax[i].plot(grid, dens[i])
        ax[i].axvline(g_true[i], color="r", ls="--")
        ax[i].set(xlabel=parameter_name, title=f"true {parameter_name} = {g_true[i]:.2f}")
    ax[0].set_ylabel("posterior density")
    _save(fig, path)


def plot_prior_predictive(g, scalars, valid, names, path):
    """plot_prior_predictive(g, scalars, valid, names, path): each scalar feature against G for all simulations
    (prior predictive check, roadmap Step 7). Features that do not change with G carry no information about G."""
    fig, ax = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.2))
    for i, nme in enumerate(names):
        ax[i].scatter(g[valid], scalars[valid, i], s=4, alpha=0.5)
        ax[i].set(xlabel="G", title=nme)
    _save(fig, path)


def plot_simulator_check(E_low, E_high, bold_low, bold_high, g_low, g_high, g_all, scalars, names, path, save_dt_s, tr_s):
    """plot_simulator_check(E_low, E_high, bold_low, bold_high, g_low, g_high, g_all, scalars, names, path, save_dt_s, tr_s):
    sanity figure for the simulator: neural activity of region 0 (first 5 s) and BOLD of region 0 for the lowest and
    highest G, plus all scalar features against G."""
    n_e = int(5 / save_dt_s)
    fig, ax = plt.subplots(2, 3, figsize=(13, 6.5))
    ax = ax.ravel()
    ax[0].plot(np.arange(n_e) * save_dt_s, E_low[:n_e], label=f"G={g_low:.2f}")
    ax[0].plot(np.arange(n_e) * save_dt_s, E_high[:n_e], label=f"G={g_high:.2f}")
    ax[0].set(xlabel="seconds", title="Neural activity E, region 0", ylabel="E")
    ax[0].legend()
    ax[1].plot(np.arange(len(bold_low)) * tr_s, bold_low, label=f"G={g_low:.2f}")
    ax[1].plot(np.arange(len(bold_high)) * tr_s, bold_high, label=f"G={g_high:.2f}")
    ax[1].set(xlabel="seconds", title="BOLD, region 0 (should be slow)")
    ax[1].legend()
    ax[2].axis("off")
    for j, nme in enumerate(names):
        ax[3 + j % 3].scatter(g_all, scalars[:, j], s=12, label=nme)
    for a in ax[3:]:
        a.set(xlabel="G")
        a.legend(fontsize=7)
    ax[3].set_title("Features against G")
    _save(fig, path)


def plot_toy_check(theta_grid, learned, exact, x_obs, post_learned, post_exact, path):
    """plot_toy_check(theta_grid, learned, exact, x_obs, post_learned, post_exact, path): toy example (Step 2).
    Left: learned logit versus exact logit for one observation x. Right: learned posterior versus the exact Gaussian posterior."""
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
    ax[0].plot(theta_grid, exact, "k--", label="exact logit")
    ax[0].plot(theta_grid, learned, label="learned logit")
    ax[0].set(xlabel="theta", ylabel="logit l(theta, x)", title=f"Logit for x = {x_obs}")
    ax[0].legend()
    ax[1].plot(theta_grid, post_exact, "k--", label="exact posterior")
    ax[1].plot(theta_grid, post_learned, label="NRE posterior")
    ax[1].set(xlabel="theta", ylabel="density", title=f"Posterior for x = {x_obs}")
    ax[1].legend()
    _save(fig, path)


def plot_eeg_check(eeg_low, eeg_high, g_low, g_high, fs_hz, g_all, band_mean, band_names, path, param_name="G"):
    """plot_eeg_check(eeg_low, eeg_high, g_low, g_high, fs_hz, g_all, band_mean, band_names, path, param_name="G"): sanity figure for EEG.
    Left: 3 s of EEG channel 0 for the lowest and highest swept parameter values. Middle: their power spectra (Welch, log scale, 1-40 Hz).
    Right: channel-averaged log relative band power against the swept parameter (bands that move with it are informative)."""
    from scipy.signal import welch
    n = int(3 * fs_hz)
    t = np.arange(n) / fs_hz
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(t, eeg_low[:n], lw=0.7, label=f"{param_name}={g_low:.2f}")
    ax[0].plot(t, eeg_high[:n], lw=0.7, label=f"{param_name}={g_high:.2f}")
    ax[0].set(xlabel="seconds", title="EEG, channel 0 (arbitrary units)")
    ax[0].legend()
    for sig, g in ((eeg_low, g_low), (eeg_high, g_high)):
        f, p = welch(sig, fs=fs_hz, nperseg=int(2 * fs_hz))
        sel = (f >= 1) & (f <= 40)
        ax[1].semilogy(f[sel], p[sel], label=f"{param_name}={g:.2f}")
    ax[1].set(xlabel="Hz", title="EEG power spectrum, channel 0")
    ax[1].legend()
    for k, b in enumerate(band_names):
        ax[2].plot(g_all, band_mean[:, k], "o", ms=4, label=b)
    ax[2].set(xlabel=param_name, ylabel="log relative power", title=f"EEG band power against {param_name}")
    ax[2].legend(fontsize=7)
    _save(fig, path)



def plot_prior_predictive_multi(theta, names, feats, feat_names, valid, path, max_points=3000):
    """plot_prior_predictive_multi(theta, names, feats, feat_names, valid, path, max_points): prior predictive check for several
    parameters. Grid of scatter plots: row = feature, column = parameter (only valid simulations, at most max_points dots).
    A feature that changes along a parameter carries information about it; flat clouds carry none."""
    idx = np.flatnonzero(valid)[:max_points]
    nr, nc = len(feat_names), len(names)
    fig, ax = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.2 * nr), squeeze=False)
    for i, fn in enumerate(feat_names):
        for j, pn in enumerate(names):
            ax[i, j].scatter(theta[idx, j], feats[idx, i], s=2, alpha=0.3)
            if i == nr - 1:
                ax[i, j].set_xlabel(pn)
            if j == 0:
                ax[i, j].set_ylabel(fn, fontsize=8)
    fig.suptitle("Prior predictive check: features against each parameter")
    _save(fig, path)


def plot_recovery_multi(theta_true, ex, names, path, title="Recovery"):
    """plot_recovery_multi(theta_true, ex, names, path, title): one panel per parameter: posterior mean (+- 1 std) against the
    true value for all test simulations. Points on the diagonal = good recovery; long error bars = the data say little.
    ex is the extras dict of summarize_multi ({name: {"mean", "std", ...}})."""
    k = len(names)
    fig, ax = plt.subplots(1, k, figsize=(4.2 * k, 4.0), squeeze=False)
    for j, n in enumerate(names):
        t, m, s = theta_true[:, j], ex[n]["mean"], ex[n]["std"]
        ax[0, j].errorbar(t, m, yerr=s, fmt="o", ms=2.5, alpha=0.4, elinewidth=0.5)
        lim = [min(t.min(), m.min()), max(t.max(), m.max())]
        ax[0, j].plot(lim, lim, "k--", lw=1)
        ax[0, j].set(xlabel=f"true {n}", ylabel=f"posterior mean of {n}", title=f"{title}: {n}")
    _save(fig, path)


def plot_calibration_multi(ex, names, path, title="Calibration"):
    """plot_calibration_multi(ex, names, path, title): top row: rank histogram of each parameter (flat = calibrated);
    bottom row: coverage curve of each parameter (on the diagonal = calibrated; below = overconfident, above = underconfident)."""
    k = len(names)
    fig, ax = plt.subplots(2, k, figsize=(4.0 * k, 6.6), squeeze=False)
    for j, n in enumerate(names):
        pit = ex[n]["pit"]
        ax[0, j].hist(pit, bins=10, range=(0, 1), edgecolor="k")
        ax[0, j].axhline(len(pit) / 10, color="r", ls="--")
        ax[0, j].set(xlabel=f"rank of true {n}", ylabel="count", title=f"{title}: {n}")
        ax[1, j].plot(ex[n]["cov_levels"], ex[n]["cov_values"], "o-", ms=3)
        ax[1, j].plot([0, 1], [0, 1], "k--")
        ax[1, j].set(xlabel="credible level", ylabel="observed coverage")
    _save(fig, path)


def plot_example_marginals(axes, marginals, theta_true, names, path, n_examples=4):
    """plot_example_marginals(axes, marginals, theta_true, names, path, n_examples): rows = test simulations, columns = parameters;
    each panel is the 1D marginal posterior density with the true value as a red dashed line."""
    k = len(names)
    r = min(n_examples, theta_true.shape[0])
    fig, ax = plt.subplots(r, k, figsize=(3.3 * k, 2.2 * r), squeeze=False)
    for i in range(r):
        for j, n in enumerate(names):
            a = axes[j]
            ax[i, j].plot(a, marginals[j][i] / (a[1] - a[0]))
            ax[i, j].axvline(theta_true[i, j], color="r", ls="--")
            ax[i, j].set_xlim(a[0], a[-1])
            if i == r - 1:
                ax[i, j].set_xlabel(n)
    ax[0, 0].set_title("posterior (blue) and true value (red)", fontsize=9, loc="left")
    _save(fig, path)


def plot_corner(samples, truth, names, lows, highs, path, title="Posterior"):
    """plot_corner(samples, truth, names, lows, highs, path, title): corner plot of the posterior of ONE observation.
    Diagonal: histogram of each parameter; below the diagonal: 2D histogram of each pair. Red = true values.
    A tilted 2D cloud means the two parameters trade off against each other (only their combination is identified)."""
    k = len(names)
    fig, ax = plt.subplots(k, k, figsize=(2.6 * k, 2.6 * k), squeeze=False)
    for i in range(k):
        for j in range(k):
            a = ax[i, j]
            if j > i:
                a.axis("off")
                continue
            if i == j:
                a.hist(samples[:, j], bins=40, range=(lows[j], highs[j]), color="C0")
                a.axvline(truth[j], color="r", ls="--")
                a.set_yticks([])
            else:
                a.hist2d(samples[:, j], samples[:, i], bins=40, range=[[lows[j], highs[j]], [lows[i], highs[i]]], cmap="Blues")
                a.plot(truth[j], truth[i], "r+", ms=12, mew=2)
            if i == k - 1:
                a.set_xlabel(names[j])
            if j == 0 and i > 0:
                a.set_ylabel(names[i])
    fig.suptitle(title)
    _save(fig, path)

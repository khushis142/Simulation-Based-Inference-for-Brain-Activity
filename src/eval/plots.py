"""
FILE PURPOSE: all figures of the project (saved as PNG files, no window opens). Uses matplotlib only.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


"""
_save(fig, path): tidies the layout, writes the figure to `path` and closes it.
"""
def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


"""
plot_training_curves(history, path, chance): training and validation loss per epoch (left) and the balancing sum
mean(sigmoid(l)) on true + shuffled pairs (right). Dashed lines: chance loss 1.386 and the ideal balancing value 1.
"""
def plot_training_curves(history, path, chance=2 * np.log(2)):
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


"""
plot_recovery(theta_true, mean, std, path, title): posterior mean (with +-1 std bars) against the true parameter for all
test simulations. Points on the diagonal = good recovery.
"""
def plot_recovery(theta_true, mean, std, path, title="Parameter recovery"):
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.errorbar(theta_true, mean, yerr=std, fmt="o", ms=3, alpha=0.5, elinewidth=0.6)
    lim = [min(theta_true.min(), mean.min()), max(theta_true.max(), mean.max())]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set(xlabel="true G", ylabel="posterior mean of G", title=title)
    _save(fig, path)


"""
plot_calibration(pit, cov_levels, cov_values, path, title): left: histogram of rank values (flat = calibrated);
right: coverage curve (expected vs observed fraction of truths inside credible intervals; diagonal = calibrated).
"""
def plot_calibration(pit, cov_levels, cov_values, path, title="Calibration"):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    ax[0].hist(pit, bins=10, range=(0, 1), edgecolor="k")
    ax[0].axhline(len(pit) / 10, color="r", ls="--")
    ax[0].set(xlabel="rank of true G in its posterior", ylabel="count", title=title + ": rank histogram")
    ax[1].plot(cov_levels, cov_values, "o-")
    ax[1].plot([0, 1], [0, 1], "k--")
    ax[1].set(xlabel="credible level", ylabel="observed coverage", title="Coverage curve")
    _save(fig, path)


"""
plot_example_posteriors(grid, probs, g_true, path, k): posterior density over G for the first k test simulations,
with the true G as a vertical line.
"""
def plot_example_posteriors(grid, probs, g_true, path, k=6):
    k = min(k, len(g_true))
    fig, ax = plt.subplots(1, k, figsize=(2.6 * k, 2.6), sharey=False)
    ax = np.atleast_1d(ax)
    dens = probs / (grid[1] - grid[0])
    for i in range(k):
        ax[i].plot(grid, dens[i])
        ax[i].axvline(g_true[i], color="r", ls="--")
        ax[i].set(xlabel="G", title=f"true G = {g_true[i]:.2f}")
    ax[0].set_ylabel("posterior density")
    _save(fig, path)


"""
plot_prior_predictive(theta, scalars, valid, names, path): each scalar feature against G for all simulations
(prior predictive check, roadmap Step 7). Features that do not change with G carry no information about G.
"""
def plot_prior_predictive(g, scalars, valid, names, path):
    fig, ax = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.2))
    for i, nme in enumerate(names):
        ax[i].scatter(g[valid], scalars[valid, i], s=4, alpha=0.5)
        ax[i].set(xlabel="G", title=nme)
    _save(fig, path)


"""
plot_simulator_check(E_low, E_high, bold_low, bold_high, g_low, g_high, g_all, scalars, names, path):
sanity figure for the simulator: neural activity of region 0 (first 5 s) and BOLD of region 0 for the lowest and
highest G, plus all scalar features against G.
"""
def plot_simulator_check(E_low, E_high, bold_low, bold_high, g_low, g_high, g_all, scalars, names, path, save_dt_s, tr_s):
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


"""
plot_toy_check(theta_grid, learned, exact, x_obs, probs, mean_exact, std_exact, path): toy example (Step 2).
Left: learned logit versus exact logit for one observation x. Right: learned posterior versus the exact Gaussian posterior.
"""
def plot_toy_check(theta_grid, learned, exact, x_obs, post_learned, post_exact, path):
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

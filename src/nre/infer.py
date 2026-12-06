"""
FILE PURPOSE: inference after training (network frozen). Bayes' rule with the learned ratio:
posterior(theta | x) is proportional to prior(theta) * exp(l(theta, x)).
Prototype: ONE parameter, so we evaluate l on a grid of theta values, add the log prior, and normalise (softmax).
Roadmap Step 9 extends this to 3 parameters (3D grid or importance resampling).
"""
import numpy as np
import torch


"""
logits_on_grid(model, theta_grid, xs, device, chunk): evaluates l(theta_k, x_m) for every grid point k and observation m.
Input  theta_grid [K, d] tensor, xs list of tensors [M, f]. Output numpy array [M, K].
Observations are processed in chunks to keep memory small.
"""
@torch.no_grad()
def logits_on_grid(model, theta_grid, xs, device="cpu", chunk=50):
    device = torch.device(device)
    model.to(device).eval()
    theta_grid = theta_grid.to(device)
    K, M = theta_grid.shape[0], xs[0].shape[0]
    out = []
    for s in range(0, M, chunk):
        xc = [x[s:s + chunk].to(device) for x in xs]
        m = xc[0].shape[0]
        th = theta_grid.repeat(m, 1)
        xr = [x.repeat_interleave(K, dim=0) for x in xc]
        out.append(model(th, xr).reshape(m, K).cpu().numpy())
    return np.concatenate(out, axis=0)


"""
posterior_from_logits(logits, log_prior): turns logits [M, K] into probabilities [M, K] that sum to 1 over the grid:
softmax(logits + log_prior). log_prior is an array [K] (None = uniform prior). Done in float64 for stability.
"""
def posterior_from_logits(logits, log_prior=None):
    z = np.asarray(logits, dtype=np.float64)
    if log_prior is not None:
        z = z + np.asarray(log_prior, dtype=np.float64)[None, :]
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


"""
sample_from_grid(probs, grid, n_samples, seed): draws samples from grid posteriors by inverse-CDF sampling.
Each sample is a grid point plus uniform jitter of half a grid step, clipped to the grid range.
Input probs [M, K], grid [K] (1D). Output samples [M, n_samples].
"""
def sample_from_grid(probs, grid, n_samples, seed=0):
    rng = np.random.default_rng(seed)
    grid = np.asarray(grid, dtype=np.float64)
    h = grid[1] - grid[0]
    out = np.empty((probs.shape[0], n_samples))
    for m in range(probs.shape[0]):
        cdf = np.cumsum(probs[m])
        cdf /= cdf[-1]
        idx = np.minimum(np.searchsorted(cdf, rng.random(n_samples)), len(grid) - 1)
        out[m] = np.clip(grid[idx] + (rng.random(n_samples) - 0.5) * h, grid[0], grid[-1])
    return out

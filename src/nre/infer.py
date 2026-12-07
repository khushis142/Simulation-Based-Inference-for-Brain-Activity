"""
FILE PURPOSE: inference after training (network frozen). Bayes' rule with the learned ratio:
posterior(theta | x) is proportional to prior(theta) * exp(l(theta, x)).
We evaluate l on a grid of theta values, add the log prior, and normalise (softmax). One parameter: 400 grid points.
Several parameters (roadmap Step 9): a regular grid of n points per parameter (40 x 40 x 40 = 64,000 for 3 parameters).
"""
import numpy as np
import torch


# logits_on_grid(model, theta_grid, xs, device, chunk): evaluates l(theta_k, x_m) for every grid point k and observation m.
# Input  theta_grid [K, d] tensor, xs list of tensors [M, f]. Output numpy array [M, K].
# Observations are processed in chunks to keep memory small. If the model can embed x separately (RatioNet), each
# observation is embedded ONCE and combined with all K grid embeddings (same result, much faster for a CNN encoder).
@torch.no_grad()
def logits_on_grid(model, theta_grid, xs, device="cpu", chunk=None):
    """logits_on_grid(model, theta_grid, xs, device, chunk): evaluates l(theta_k, x_m) for every grid point k and observation m.
    Input  theta_grid [K, d] tensor, xs list of tensors [M, f]. Output numpy array [M, K].
    Observations are processed in chunks to keep memory small. If the model can embed x separately (RatioNet), each
    observation is embedded ONCE and combined with all K grid embeddings (same result, much faster for a CNN encoder)."""
    device = torch.device(device)
    model.to(device).eval()
    theta_grid = theta_grid.to(device)
    K, M = theta_grid.shape[0], xs[0].shape[0]
    chunk = chunk or max(1, min(50, 200_000 // K))      # keeps about 200k (theta, x) rows in memory at a time
    out = []
    if hasattr(model, "encode_x"):
        t_emb = model.encode_theta(theta_grid)
        for s in range(0, M, chunk):
            x_emb = model.encode_x([x[s:s + chunk].to(device) for x in xs])
            m = x_emb.shape[0]
            l = model.score(t_emb.repeat(m, 1), x_emb.repeat_interleave(K, dim=0))
            out.append(l.reshape(m, K).cpu().numpy())
        return np.concatenate(out, axis=0)
    for s in range(0, M, chunk):
        xc = [x[s:s + chunk].to(device) for x in xs]
        m = xc[0].shape[0]
        th = theta_grid.repeat(m, 1)
        xr = [x.repeat_interleave(K, dim=0) for x in xc]
        out.append(model(th, xr).reshape(m, K).cpu().numpy())
    return np.concatenate(out, axis=0)


def posterior_from_logits(logits, log_prior=None):
    """posterior_from_logits(logits, log_prior): turns logits [M, K] into probabilities [M, K] that sum to 1 over the grid:
    softmax(logits + log_prior). log_prior is an array [K] (None = uniform prior). Done in float64 for stability."""
    z = np.asarray(logits, dtype=np.float64)
    if log_prior is not None:
        z = z + np.asarray(log_prior, dtype=np.float64)[None, :]
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def sample_from_grid(probs, grid, n_samples, seed=0):
    """sample_from_grid(probs, grid, n_samples, seed): draws samples from grid posteriors by inverse-CDF sampling.
    Each sample is a grid point plus uniform jitter of half a grid step, clipped to the grid range.
    Input probs [M, K], grid [K] (1D). Output samples [M, n_samples]."""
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


def make_grid(k, n):
    """make_grid(k, n): regular grid over the unit cube [0, 1]^k with n points per parameter.
    Returns (axis [n], points [n^k, k]); points are ordered like np.meshgrid(..., indexing="ij")."""
    axis = np.linspace(0.0, 1.0, n)
    mesh = np.meshgrid(*([axis] * k), indexing="ij")
    return axis, np.stack([m.ravel() for m in mesh], axis=1)


def sample_from_grid_nd(probs, axis, k, n_samples, seed=0):
    """sample_from_grid_nd(probs, axis, k, n_samples, seed): posterior samples from grid posteriors over k parameters.
    Draws grid cells with their probabilities, then adds uniform jitter of half a grid step in every direction (clipped to [0, 1]).
    Input probs [M, n^k] (rows sum to 1), axis [n]. Output samples [M, n_samples, k] in scaled units [0, 1]."""
    rng = np.random.default_rng(seed)
    n = len(axis)
    h = axis[1] - axis[0]
    out = np.empty((probs.shape[0], n_samples, k))
    for m in range(probs.shape[0]):
        cdf = np.cumsum(probs[m])
        cdf /= cdf[-1]
        flat = np.minimum(np.searchsorted(cdf, rng.random(n_samples)), len(cdf) - 1)
        idx = np.stack(np.unravel_index(flat, (n,) * k), axis=1)
        out[m] = np.clip(axis[idx] + (rng.random((n_samples, k)) - 0.5) * h, 0.0, 1.0)
    return out


def grid_marginals(probs, n, k):
    """grid_marginals(probs, n, k): 1D marginal posterior of every parameter from a grid posterior.
    Input probs [M, n^k]. Output list of k arrays [M, n] (each row sums to 1)."""
    p = probs.reshape((probs.shape[0],) + (n,) * k)
    return [p.sum(axis=tuple(a + 1 for a in range(k) if a != j)) for j in range(k)]

"""
FILE PURPOSE: fMRI observation model (roadmap Step 5, fMRI part): turns neural activity E(t) into a BOLD signal
with the Balloon-Windkessel model, then samples it at the fMRI repetition time (TR).
[CHECK] Constants are the common Friston/Stephan values (as in SPM). Compare with VBI/TVB; do not re-derive.
"""
import numpy as np
import torch

# BW_DEFAULTS: Balloon-Windkessel constants. kappa: signal decay (1/s), gamma: flow feedback (1/s), tau: transit time (s),
# alpha: stiffness exponent, rho: resting oxygen extraction, v0: resting blood volume fraction.
BW_DEFAULTS = dict(kappa=0.65, gamma=0.41, tau=0.98, alpha=0.32, rho=0.34, v0=0.02)


# balloon_windkessel(z, dt_s, consts): converts neural activity to BOLD, for all simulations and regions at once.
# Input  z: tensor [B, N, T], neural activity sampled every dt_s seconds.
# Output tensor [B, N, T], the BOLD signal at the same time steps.
# Steps: subtract the time mean of z (so the blood-flow states start near rest), then integrate the four states
# (s: vasodilatory signal, f: blood flow, v: blood volume, q: deoxyhemoglobin) with Euler steps and compute
# BOLD = v0 * (k1 (1-q) + k2 (1-q/v) + k3 (1-v)). States are clamped at 1e-3 to avoid NaN.
@torch.no_grad()
def balloon_windkessel(z, dt_s, consts=None):
    """balloon_windkessel(z, dt_s, consts): converts neural activity to BOLD, for all simulations and regions at once.
    Input  z: tensor [B, N, T], neural activity sampled every dt_s seconds.
    Output tensor [B, N, T], the BOLD signal at the same time steps.
    Steps: subtract the time mean of z (so the blood-flow states start near rest), then integrate the four states
    (s: vasodilatory signal, f: blood flow, v: blood volume, q: deoxyhemoglobin) with Euler steps and compute
    BOLD = v0 * (k1 (1-q) + k2 (1-q/v) + k3 (1-v)). States are clamped at 1e-3 to avoid NaN."""
    c = {**BW_DEFAULTS, **(consts or {})}
    kappa, gamma, tau, alpha, rho, v0 = (c[k] for k in ("kappa", "gamma", "tau", "alpha", "rho", "v0"))
    k1, k2, k3 = 7.0 * rho, 2.0, 2.0 * rho - 0.2

    z = z - z.mean(dim=-1, keepdim=True)
    B, N, T = z.shape
    s = torch.zeros(B, N)
    f = torch.ones(B, N)
    v = torch.ones(B, N)
    q = torch.ones(B, N)
    out = torch.empty_like(z)
    for t in range(T):
        f_safe = f.clamp(min=1e-3)
        v_safe = v.clamp(min=1e-3)
        e_f = 1.0 - torch.pow(torch.tensor(1.0 - rho), 1.0 / f_safe)
        v_pow = v_safe ** (1.0 / alpha)
        ds = z[..., t] - kappa * s - gamma * (f - 1.0)
        df = s
        dv = (f - v_pow) / tau
        dq = (f * e_f / rho - v_pow * q / v_safe) / tau
        s = s + dt_s * ds
        f = (f + dt_s * df).clamp(min=1e-3)
        v = (v + dt_s * dv).clamp(min=1e-3)
        q = (q + dt_s * dq).clamp(min=1e-3)
        out[..., t] = v0 * (k1 * (1.0 - q) + k2 * (1.0 - q / v) + k3 * (1.0 - v))
    return out


def neural_to_bold(E, dt_s, tr_s, n_tr, discard_s, consts=None):
    """neural_to_bold(E, dt_s, tr_s, n_tr, discard_s, consts): full fMRI observation model.
    Input  E: tensor [B, N, T] neural activity every dt_s seconds.
    Output numpy float32 [B, N, n_tr]: BOLD sampled every tr_s seconds, after throwing away the first discard_s seconds.
    tr_s must be a whole multiple of dt_s (1.4 s = 14 x 0.1 s). Raises an error if the simulation was too short."""
    step = int(round(tr_s / dt_s))
    assert abs(step * dt_s - tr_s) < 1e-6, "tr_s must be a multiple of save_dt_s"
    start = int(round(discard_s / dt_s))
    bold = balloon_windkessel(E, dt_s, consts)
    bold = bold[..., start::step][..., :n_tr]
    if bold.shape[-1] < n_tr:
        raise ValueError(f"simulation too short: got {bold.shape[-1]} fMRI points, need {n_tr}")
    return bold.numpy().astype(np.float32)

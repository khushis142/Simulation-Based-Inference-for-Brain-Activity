"""
FILE PURPOSE: the Wilson-Cowan whole-brain simulator (roadmap Step 4), written by hand in PyTorch.
Equations (region i, E = excitatory activity, I = inhibitory activity):
  tau_E dE_i/dt = -E_i + S( w_EE E_i - w_EI I_i + G * sum_j C_ij E_j + P ) + sigma * noise
  tau_I dI_i/dt = -I_i + S( w_IE E_i - w_II I_i )
S(x) = 1 / (1 + exp(-gain * (x - threshold))). Integration: Euler-Maruyama, many parameter sets at once.
[CHECK] The constants below are the classic Wilson-Cowan limit-cycle values. Compare with VBI/TVB (roadmap 6.1).
"""
import numpy as np
import torch

"""
WC_DEFAULTS: the fixed Wilson-Cowan constants (time constants in milliseconds, weights, sigmoid gains/thresholds).
They can be overridden from the config under simulator.constants.
"""
WC_DEFAULTS = dict(
    tau_e=10.0, tau_i=10.0,
    w_ee=16.0, w_ei=12.0, w_ie=15.0, w_ii=3.0,
    a_e=1.3, th_e=4.0, a_i=2.0, th_i=3.7,
)


"""
simulate_wc(theta, C, n_steps, dt, save_every, ...): runs the simulator for B parameter sets at once.
Input  theta: array [B, 3] with columns (G, P, sigma).  C: array [N, N] connectome.
       n_steps: number of Euler steps.  dt: step in ms.  save_every: average E over this many steps before saving.
Output E: float32 tensor [B, N, T] with T = n_steps // save_every, the excitatory activity (averaged blocks).
Optional FAST window for EEG (fast_every > 0): from step fast_start on, for fast_steps steps, E is ALSO saved as averages
over fast_every steps (e.g. 2 steps of 2 ms = 4 ms = 250 Hz). Then the output is a tuple (E, E_fast) with
E_fast [B, N, fast_steps // fast_every]. fMRI (slow E) and EEG (fast E) therefore come from the SAME simulated brain.
Details: noise is drawn in chunks for speed; initial E and I are small random numbers; the generator seed makes it repeatable.
"""
@torch.no_grad()
def simulate_wc(theta, C, n_steps, dt, save_every, consts=None, seed=0, device="cpu",
                init_scale=0.1, noise_chunk=500, fast_every=0, fast_start=0, fast_steps=0):
    c = {**WC_DEFAULTS, **(consts or {})}
    device = torch.device(device)
    theta = torch.as_tensor(np.asarray(theta), dtype=torch.float32, device=device)
    C = torch.as_tensor(np.asarray(C), dtype=torch.float32, device=device)
    B, N = theta.shape[0], C.shape[0]
    G, P, sigma = theta[:, 0:1], theta[:, 1:2], theta[:, 2:3]

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    E = init_scale * torch.rand(B, N, generator=gen, device=device)
    I = init_scale * torch.rand(B, N, generator=gen, device=device)

    Ct = C.t().contiguous()                      # (E @ Ct)[b, i] = sum_j C_ij E_j
    k_e, k_i = dt / c["tau_e"], dt / c["tau_i"]
    noise_gain = sigma * float(np.sqrt(dt)) / c["tau_e"]   # [B, 1]

    acc = torch.zeros(B, N, device=device)
    saved = []
    fast = fast_every > 0
    if fast:
        assert fast_start + fast_steps <= n_steps, "EEG window must lie inside the simulation"
        acc_f = torch.zeros(B, N, device=device)
        saved_f = []
    noise = None
    for t in range(n_steps):
        if t % noise_chunk == 0:
            noise = torch.randn(noise_chunk, B, N, generator=gen, device=device)
        x_e = c["w_ee"] * E - c["w_ei"] * I + G * (E @ Ct) + P
        x_i = c["w_ie"] * E - c["w_ii"] * I
        s_e = torch.sigmoid(c["a_e"] * (x_e - c["th_e"]))
        s_i = torch.sigmoid(c["a_i"] * (x_i - c["th_i"]))
        E_new = E + k_e * (-E + s_e) + noise_gain * noise[t % noise_chunk]
        I = I + k_i * (-I + s_i)
        E = E_new
        acc += E
        if (t + 1) % save_every == 0:
            saved.append(acc / save_every)
            acc = torch.zeros(B, N, device=device)
        if fast and fast_start <= t < fast_start + fast_steps:
            acc_f += E
            if (t - fast_start + 1) % fast_every == 0:
                saved_f.append(acc_f / fast_every)
                acc_f = torch.zeros(B, N, device=device)
    E_slow = torch.stack(saved, dim=-1).cpu()
    if fast:
        return E_slow, torch.stack(saved_f, dim=-1).cpu()
    return E_slow


"""
check_neural_valid(E): returns a boolean numpy array [B]: True if the simulation has no NaN/inf and the
activity is not frozen (time standard deviation, averaged over regions, larger than 1e-4).
"""
def check_neural_valid(E):
    finite = torch.isfinite(E).all(dim=2).all(dim=1)
    E0 = torch.nan_to_num(E)
    moving = E0.std(dim=-1).mean(dim=-1) > 1e-4
    return (finite & moving).numpy()

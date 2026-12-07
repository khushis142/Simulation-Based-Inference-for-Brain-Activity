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

# WC_DEFAULTS: the fixed Wilson-Cowan constants (time constants in milliseconds, weights, sigmoid gains/thresholds).
# They can be overridden from the config under simulator.constants.
WC_DEFAULTS = dict(
    tau_e=10.0, tau_i=10.0,
    w_ee=16.0, w_ei=12.0, w_ie=15.0, w_ii=3.0,
    a_e=1.3, th_e=4.0, a_i=2.0, th_i=3.7,
)


# simulate_wc(theta, C, n_steps, dt, save_every, ...): runs the simulator for B parameter sets at once.
# Input  theta: array [B, 3] with columns (G, P, sigma).  C: array [N, N] connectome.
# n_steps: number of Euler steps.  dt: step in ms.  save_every: average E over this many steps before saving.
# Output E: float32 tensor [B, N, T] with T = n_steps // save_every, the excitatory activity (averaged blocks).
# Optional FAST window for EEG (fast_every > 0): from step fast_start on, for fast_steps steps, E is ALSO saved as averages
# over fast_every steps (e.g. 2 steps of 2 ms = 4 ms = 250 Hz). Then the output is a tuple (E, E_fast) with
# E_fast [B, N, fast_steps // fast_every]. fMRI (slow E) and EEG (fast E) therefore come from the SAME simulated brain.
# Optional recording: record_every, record_start_step, and record_n capture point samples of E during one window,
# while the ordinary averaged output is still collected. When record_every is set, returns (E, E_recording).
# Details: noise is drawn in chunks for speed; initial E and I are small random numbers; the generator seed makes it repeatable.
@torch.no_grad()
def simulate_wc(theta, C, n_steps, dt, save_every, consts=None, seed=0, device="cpu",
                init_scale=0.1, noise_chunk=500, fast_every=0, fast_start=0, fast_steps=0,
                record_every=None, record_start_step=0, record_n=None):
    """Run batched Wilson-Cowan simulations and return slow activity, with optional EEG-rate capture.

    Args:
        theta: Parameter array [B, 3] with columns (G, P, sigma).
        C: Connectome [N, N].
        n_steps: Number of Euler integration steps.
        dt: Integration step in milliseconds.
        save_every: Number of steps per averaged slow-activity sample.
        consts: Optional overrides for entries in WC_DEFAULTS.
        seed: Seed for initial conditions and process noise.
        device: PyTorch device, such as "cpu" or "cuda".
        init_scale: Upper bound for uniform initial E and I activity.
        noise_chunk: Number of steps generated together for process noise.
        fast_every: If positive, average a second output over this many steps.
        fast_start: Zero-based first step of the fast-capture window.
        fast_steps: Number of steps in the fast-capture window; must fit the run and be divisible by fast_every.
        record_every: Alternatively, capture point samples every this many steps; cannot be combined with fast_every.
        record_start_step: One-based integration step at which point recording begins.
        record_n: Expected number of point samples; a mismatch raises ValueError.

    Returns:
        E [B, N, n_steps // save_every], a CPU float32 tensor of block-averaged excitatory activity; any trailing
        steps that do not complete a save_every block are discarded.
        If fast_every is positive, returns (E, E_fast), where E_fast is [B, N, fast_steps // fast_every]
        and contains averages from the requested fast window. Otherwise, if record_every is set, returns
        (E, E_recording), where E_recording is [B, N, record_n] when record_n is specified and contains
        point samples. Fast capture and point recording are mutually exclusive.

    The seed makes initial conditions and noise repeatable. fMRI-rate and EEG-rate activity can therefore
    be captured from the same simulated brain."""
    if save_every < 1:
        raise ValueError("save_every must be a positive number of steps")
    if n_steps < 1 or dt <= 0 or noise_chunk < 1:
        raise ValueError("n_steps, dt, and noise_chunk must be positive")
    if record_every is not None and record_every < 1:
        raise ValueError("record_every must be a positive number of steps")
    if record_start_step < 0 or (record_n is not None and record_n < 1):
        raise ValueError("record_start_step must be non-negative and record_n must be positive")
    if fast_every < 0 or fast_start < 0 or fast_steps < 0:
        raise ValueError("fast EEG recording settings must be non-negative")
    if record_every is not None and fast_every:
        raise ValueError("choose either averaged fast capture or point recording, not both")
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
        if fast_start + fast_steps > n_steps or fast_steps % fast_every:
            raise ValueError("EEG window must fit inside the simulation and align with fast_every")
        acc_f = torch.zeros(B, N, device=device)
        saved_f = []
    recorded = []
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
        step = t + 1
        if record_every is not None and step >= record_start_step and (step - record_start_step) % record_every == 0:
            if record_n is None or len(recorded) < record_n:
                recorded.append(E)
    E_slow = torch.stack(saved, dim=-1).cpu()
    if fast:
        fast_output = torch.stack(saved_f, dim=-1).cpu()
        return E_slow, fast_output
    if record_every is None:
        return E_slow
    if record_n is not None and len(recorded) != record_n:
        raise ValueError(f"recorded {len(recorded)} EEG samples, expected {record_n}")
    return E_slow, torch.stack(recorded, dim=-1).cpu()


def check_neural_valid(E):
    """check_neural_valid(E): returns a boolean numpy array [B]: True if the simulation has no NaN/inf and the
    activity is not frozen (time standard deviation, averaged over regions, larger than 1e-4)."""
    finite = torch.isfinite(E).all(dim=2).all(dim=1)
    E0 = torch.nan_to_num(E)
    moving = E0.std(dim=-1).mean(dim=-1) > 1e-4
    return (finite & moving).numpy()

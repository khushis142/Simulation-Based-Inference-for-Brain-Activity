"""
SCRIPT 01b - the MINIMAL EXAMPLE of milestone 1 (slides 10-15), implemented and tested in the repository.
Run:  python scripts/01b_minimal_single_node.py                    (both encoders, about 15-30 min on a CPU)
      python scripts/01b_minimal_single_node.py --encoder features  (fast, about 2 min)
      python scripts/01b_minimal_single_node.py --encoder cnn
Setup exactly as presented: ONE Wilson-Cowan node, ONE unknown parameter P ~ Uniform(0, 4), noise sigma 0.3,
2 s of signal at 200 Hz, a fixed lead field maps E(t) to 4 sensors + sensor noise, 50,000 simulations.
Two encoders are trained on the SAME simulations and scored on the SAME test set:
  features : MLP on 10 summary features per sensor (Stage A)
  cnn      : Conv1D + LSTM on the raw 4 x 400 EEG, with Fourier features of P (Stage B, the milestone-1 architecture)
Training/inference use the same code as the whole-brain pipeline (RatioNet, train_nre, grid posterior, metrics).
Results: <paths.results>/minimal_single_node/<encoder>/ and
<paths.results>/minimal_single_node/encoder_comparison.md.
"""
import sys, os, json, argparse, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
import torch
from scipy.signal import welch
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import load_config, set_seed, get_device, ensure_dir
from src.simulator.wilson_cowan import simulate_wc
from src.features.eeg_features import EEG_BANDS
from src.features.preprocess import make_split, scale_theta
from src.nre.model import RatioNet, ConvLSTMEncoder, FourierThetaEncoder
from src.nre.train import train_nre, evaluate_pairs
from src.pipeline import posterior_for_split, to_tensors
from src.eval.plots import plot_calibration, plot_training_curves

FEATURE_NAMES = ["mean", "std"] + [f"log_rel_{b}" for b in EEG_BANDS] + ["peak_hz", "acf_40ms", "acf_100ms"]


def simulate_eeg(P, mcfg, seed):
    """simulate_eeg(P, mcfg, seed): simulates one Wilson-Cowan node for every value in P (batched) and returns the EEG
    [n, n_sensors, T] at mcfg["fs_hz"]: E(t) after the warm-up, times a fixed lead field (one gain per sensor), plus white
    sensor noise. The lead field gains are fixed (seed 0) so every simulation uses the same "head"."""
    P = np.asarray(P, dtype=np.float32)
    theta = np.stack([np.zeros_like(P), P, np.full_like(P, mcfg["sigma"])], 1)
    every = int(round(1000 / mcfg["fs_hz"] / mcfg["dt_ms"]))
    n_steps = int(round((mcfg["discard_s"] + mcfg["sim_s"]) * 1000 / mcfg["dt_ms"]))
    n_steps -= n_steps % every
    E = simulate_wc(theta, np.zeros((1, 1), np.float32), n_steps, mcfg["dt_ms"], every, seed=seed)[:, 0].numpy()
    E = E[:, int(mcfg["discard_s"] * mcfg["fs_hz"]):]
    gains = np.random.default_rng(0).uniform(0.5, 1.5, mcfg["n_sensors"]).astype(np.float32)
    rng = np.random.default_rng(seed)
    eeg = gains[None, :, None] * E[:, None, :]
    return (eeg + mcfg["sensor_noise"] * rng.standard_normal(eeg.shape)).astype(np.float32)


def node_features(eeg, fs):
    """node_features(eeg, fs): 10 summary features (FEATURE_NAMES) for every sensor of every recording.
    Input [n, sensors, T]. Output [n, sensors * 10]."""
    n, S, T = eeg.shape
    x = eeg.reshape(n * S, T).astype(np.float64)
    f, p = welch(x - x.mean(1, keepdims=True), fs=fs, nperseg=min(int(2 * fs), T), axis=-1)
    sel = (f >= 1) & (f < 40)
    tot = p[:, sel].sum(1) + 1e-30
    rel = [np.log(p[:, (f >= lo) & (f < hi)].sum(1) / tot + 1e-12) for lo, hi in EEG_BANDS.values()]
    peak = f[sel][p[:, sel].argmax(1)]
    xc = x - x.mean(1, keepdims=True)
    acf = lambda lag: (xc[:, lag:] * xc[:, :-lag]).mean(1) / (xc.var(1) + 1e-12)
    F = np.stack([x.mean(1), x.std(1), *rel, peak, acf(int(0.04 * fs)), acf(int(0.1 * fs))], 1)
    return F.reshape(n, S * F.shape[1]).astype(np.float32)


def build(encoder, mcfg, hp, n_feat):
    """build(encoder, mcfg, hp, n_feat): the network for one encoder type.
    features -> RatioNet with MLP encoders;  cnn -> Fourier theta encoder + ConvLSTMEncoder + head 128 -> 128 -> 128 -> 1."""
    if encoder == "features":
        return RatioNet(1, [n_feat], hp["emb_dim"], hp["theta_hidden"], hp["x_hidden"], hp["head_hidden"])
    return RatioNet(1, [], hp["emb_dim"], head_hidden=128, head_layers=2,
                    theta_encoder=FourierThetaEncoder(1, 8, 64, hp["emb_dim"]),
                    x_encoders=[ConvLSTMEncoder(mcfg["n_sensors"], hp["emb_dim"])])


def run_encoder(encoder, inputs, P, split, cfg, out, P_obs, obs_inputs, device):
    """run_encoder(encoder, inputs, P, split, cfg, out, P_obs, obs_inputs, device): trains one ratio estimator, scores it on
    the test set and on the example observations, saves figures and metrics. Returns a result row (dict)."""
    mcfg = cfg["minimal"]
    lo, hi = mcfg["P_low"], mcfg["P_high"]
    hp = {**cfg["nre"], **mcfg["training"]}
    data = {"X": {k: [inputs[idx]] for k, idx in split.items()}, "theta": {k: P[idx, None] for k, idx in split.items()},
            "u": {k: scale_theta(P[idx, None], lo, hi).astype(np.float32) for k, idx in split.items()},
            "names": ["P"], "low": np.array([lo]), "high": np.array([hi])}
    torch.manual_seed(cfg["seed"])
    model = build(encoder, mcfg, hp, inputs.shape[1] if inputs.ndim == 2 else None)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"\n=== encoder: {encoder} ({n_par} weights), input shape per recording {tuple(inputs.shape[1:])} ===")
    t0 = time.time()
    history = train_nre(model, to_tensors(data, "train"), to_tensors(data, "val"), hp, device, cfg["seed"])
    secs = time.time() - t0
    model.cpu()
    pairs = evaluate_pairs(model, *to_tensors(data, "test"))
    post, ex = posterior_for_split(model, data, "test", cfg, "cpu", cfg["seed"])
    post, ex = post["P"], {**ex["P"], "g_true": ex["theta_true"][:, 0]}      # one parameter: take its entry
    print(f"Test loss {pairs['loss']:.3f} (chance 1.386), balancing {pairs['balancing']:.3f}, training {secs / 60:.1f} min")
    print(f"Test posterior: RMSE {post['rmse']:.3f}, contraction {post['contraction']:.3f}, "
          f"coverage 50% {post['coverage_50']:.2f}, 90% {post['coverage_90']:.2f}, CRPSS {post['crpss']:.3f}")

    obs = {"X": {"obs": [obs_inputs]}, "theta": {"obs": P_obs[:, None]}, "u": {"obs": scale_theta(P_obs[:, None], lo, hi)},
           "names": ["P"], "low": np.array([lo]), "high": np.array([hi])}
    _, ex_obs = posterior_for_split(model, obs, "obs", cfg, "cpu", cfg["seed"])
    ex_obs = {"samples": ex_obs["samples"][:, :, 0], "grid": ex_obs["axis"][0], "probs": ex_obs["marginals"][0]}
    rows = []
    print("  true P   posterior mean +- std   90% interval")
    for i, p in enumerate(P_obs):
        s = ex_obs["samples"][i]
        q5, q95 = np.quantile(s, [0.05, 0.95])
        rows.append({"true_P": float(p), "mean": float(s.mean()), "std": float(s.std()), "q05": float(q5), "q95": float(q95)})
        print(f"  {p:6.2f}   {s.mean():6.2f} +- {s.std():.2f}          [{q5:.2f}, {q95:.2f}]")

    d = ensure_dir(out / encoder)
    fig, ax = plt.subplots(1, len(P_obs), figsize=(3 * len(P_obs), 2.8))
    dens = ex_obs["probs"] / (ex_obs["grid"][1] - ex_obs["grid"][0])
    for i, p in enumerate(P_obs):
        ax[i].plot(ex_obs["grid"], dens[i]); ax[i].axvline(p, color="r", ls="--")
        ax[i].set(xlabel="P", title=f"true P = {p:.1f}")
    ax[0].set_ylabel("posterior density")
    fig.suptitle(f"Posteriors for new EEG recordings ({encoder} encoder)")
    fig.tight_layout(); fig.savefig(d / "example_posteriors.png", dpi=130); plt.close(fig)
    plot_calibration(ex["pit"], ex["cov_levels"], ex["cov_values"], d / "calibration.png", f"P, {encoder}",
                     parameter_name="P")
    plot_training_curves(history, d / "training_curves.png")
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.errorbar(ex["g_true"], ex["mean"], yerr=ex["std"], fmt="o", ms=2, alpha=0.3, elinewidth=0.5)
    ax.plot([lo, hi], [lo, hi], "k--")
    ax.set(xlabel="true P", ylabel="posterior mean of P", title=f"Recovery of P ({encoder})")
    fig.tight_layout(); fig.savefig(d / "recovery.png", dpi=130); plt.close(fig)
    row = {"encoder": encoder, "weights": n_par, "test_loss": pairs["loss"], "balancing": pairs["balancing"], **post,
           "epochs": len(history), "train_min": round(secs / 60, 1)}
    json.dump({**row, "examples": rows}, open(d / "metrics.json", "w"), indent=2)
    torch.save(model.state_dict(), d / "model.pt")
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["features", "cnn", "both"], default="both")
    ap.add_argument("--n_sims", type=int, default=None, help="override minimal.n_sims (e.g. 5000 for a quick test)")
    args = ap.parse_args()
    cfg = load_config()
    mcfg = cfg["minimal"]
    set_seed(cfg["seed"])
    device = get_device()
    out = ensure_dir(os.path.join(cfg["paths"]["results"], "minimal_single_node"))
    lo, hi = mcfg["P_low"], mcfg["P_high"]
    n = args.n_sims or mcfg["n_sims"]

    # 1) data: P from the prior -> simulate -> 4-sensor EEG (inputs 1 and 2 below come from the SAME simulations)
    rng = np.random.default_rng(cfg["seed"])
    P = rng.uniform(lo, hi, n).astype(np.float32)
    print(f"Simulating {n} single nodes ({mcfg['sim_s']} s at {mcfg['fs_hz']} Hz, {mcfg['n_sensors']} sensors) ...")
    t0 = time.time()
    eeg = np.concatenate([simulate_eeg(P[s:s + 10000], mcfg, cfg["seed"] + s) for s in range(0, n, 10000)])
    print(f"done in {time.time() - t0:.0f} s, EEG array {eeg.shape}")
    split = make_split(n, cfg["seed"])
    P_obs = np.array(mcfg["examples"], dtype=np.float32)
    eeg_obs = simulate_eeg(P_obs, mcfg, 999)

    encoders = ["features", "cnn"] if args.encoder == "both" else [args.encoder]
    rows = []
    for enc in encoders:
        if enc == "features":
            F = node_features(eeg, mcfg["fs_hz"])
            sc = StandardScaler().fit(F[split["train"]])
            inputs, obs_in = sc.transform(F).astype(np.float32), sc.transform(node_features(eeg_obs, mcfg["fs_hz"])).astype(np.float32)
        else:
            m, s = float(eeg[split["train"]].mean()), float(eeg[split["train"]].std())   # one global scale (keeps amplitude information)
            inputs, obs_in = (eeg - m) / s, (eeg_obs - m) / s
        rows.append(run_encoder(enc, inputs, P, split, cfg, out, P_obs, obs_in, device))

    # traces figure (for the slide)
    tr = simulate_eeg(np.array([0.5, 1.5, 2.5, 3.5], np.float32), mcfg, 7)
    fig, ax = plt.subplots(4, 1, figsize=(8, 6), sharex=True)
    t = np.arange(tr.shape[-1]) / mcfg["fs_hz"]
    for i, p in enumerate([0.5, 1.5, 2.5, 3.5]):
        ax[i].plot(t, tr[i, 0], lw=0.8); ax[i].set_ylabel(f"P = {p}")
    ax[-1].set_xlabel("seconds"); ax[0].set_title("One Wilson-Cowan node: EEG sensor 0 for different P")
    fig.tight_layout(); fig.savefig(out / "traces_by_P.png", dpi=130); plt.close(fig)

    if os.path.exists(out / "encoder_comparison.json"):
        old = {r["encoder"]: r for r in json.load(open(out / "encoder_comparison.json"))}
    else:
        old = {}
    old.update({r["encoder"]: r for r in rows})
    json.dump(list(old.values()), open(out / "encoder_comparison.json", "w"), indent=2)
    cols = ["encoder", "weights", "rmse", "contraction", "coverage_50", "coverage_90", "crpss", "test_loss", "balancing", "train_min"]
    lines = [f"Single node, parameter P, {n} simulations (train/val/test 80/10/10)", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in old.values():
        lines.append("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    (out / "encoder_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nSaved in {out}")

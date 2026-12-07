"""
SCRIPT 06 - baseline: sbi's Neural Posterior Estimation (NPE) on the SAME features and the SAME simulations
(roadmap Step 12). Run:  python scripts/06_baseline_sbi_npe.py   [--modalities eeg|fmri|fmri,eeg]
NPE trains a normalising flow that outputs the posterior directly (loss = negative log-likelihood of the true theta).
sbi is used ONLY as a baseline; our own NRE (scripts 01, 04) is the method of the project.
Scored with exactly the same metrics as the NRE, on the same test set. Needs:  pip install sbi
"""
import sys, os, argparse, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
import torch

from src.config import load_config, set_seed, ensure_dir
from src.pipeline import prepare_data, concat_features, get_modalities
from src.features.preprocess import unscale_theta
from src.eval.metrics import summarize_multi
from src.eval.io import save_method


def train_npe(u, X, cfg):
    """train_npe(u, X, cfg): trains sbi NPE on scaled parameters u [N, k] and features X [N, f] (CPU).
    With k = 1 a useless random second parameter is added (some sbi flows need at least 2 dimensions); it is dropped later.
    Returns (posterior object, padded flag)."""
    try:
        from sbi.inference import NPE
    except ImportError:
        from sbi.inference import SNPE as NPE
    from sbi.utils import BoxUniform
    b = cfg["baseline"]
    theta = torch.from_numpy(np.asarray(u, np.float32).reshape(len(u), -1))
    pad = theta.shape[1] == 1
    if pad:
        theta = torch.cat([theta, torch.rand_like(theta)], dim=1)
    prior = BoxUniform(low=torch.zeros(theta.shape[1]), high=torch.ones(theta.shape[1]))
    inference = NPE(prior=prior, density_estimator=b["density_estimator"], device="cpu", show_progress_bars=False)
    inference = inference.append_simulations(theta, torch.from_numpy(X.astype(np.float32)))
    de = inference.train(training_batch_size=b["training_batch_size"], learning_rate=b["learning_rate"],
                         stop_after_epochs=b["stop_after_epochs"], max_num_epochs=b["max_num_epochs"],
                         show_train_summary=False)
    return inference.build_posterior(de), pad


def sample_npe(posterior, X, n_samples, k, chunk=100, max_rounds=50):
    """sample_npe(posterior, X, n_samples, k, chunk=100, max_rounds=50): draws n_samples posterior samples of the scaled
    parameters for every row of X. Same idea as sbi's own sampler (draw from the flow, keep only samples inside the prior
    box [0,1]^k = "leakage" rejection), but done here directly on the flow, 100 recordings at a time, with progress output.
    (sbi's sample_batched caps itself at 50 samples per draw and took > 45 min for 2000 x 2000 samples in 3 dimensions.)
    Recordings that still lack samples after max_rounds draws get their last in-box samples repeated (reported).
    Returns (samples [M, n_samples, k], mean leakage = fraction of flow samples outside the prior box)."""
    est = posterior.posterior_estimator
    est.eval()
    dims = 2 if k == 1 else k                                   # k = 1 was padded with a dummy dimension
    out = np.zeros((len(X), n_samples, k), np.float32)
    leak, short = [], 0
    for a in range(0, len(X), chunk):
        xb = torch.from_numpy(X[a:a + chunk].astype(np.float32))
        B = len(xb)
        got = [[] for _ in range(B)]
        n_got = np.zeros(B, int)
        with torch.no_grad():
            for _ in range(max_rounds):
                need = n_samples - n_got
                if need.max() <= 0:
                    break
                s = est.sample((int(need.max() * 1.3) + 10,), condition=xb).reshape(-1, B, dims)   # [S, B, dims]
                inside = ((s >= 0) & (s <= 1)).all(-1)                                            # [S, B]
                leak.append(1 - inside.float().mean().item())
                for i in range(B):
                    if need[i] > 0:
                        ok = s[inside[:, i], i, :k].numpy()[:need[i]]
                        got[i].append(ok)
                        n_got[i] += len(ok)
        for i in range(B):
            g = np.concatenate(got[i]) if got[i] else np.full((1, k), 0.5, np.float32)
            if len(g) < n_samples:
                short += 1
                g = np.resize(g, (n_samples, k))
            out[a + i] = g[:n_samples]
        print(f"  sampled {min(a + chunk, len(X))}/{len(X)} recordings, leakage so far {np.mean(leak):.1%}", flush=True)
    if short:
        print(f"  WARNING: {short} recordings did not get {n_samples} in-prior samples (samples repeated)")
    return out, float(np.mean(leak))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modalities", default=None, help='e.g. "eeg", "fmri" or "fmri,eeg" (default: from the config)')
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    out = ensure_dir(args.out or os.path.join(cfg["paths"]["results"], "npe"))
    data = prepare_data(cfg, get_modalities(cfg, args.modalities))
    names, k = data["names"], len(data["names"])
    print(f"Parameters {names}. Data types: {data['modalities']} ({data['n_feat']} features)")
    # same training data as the NRE: train + validation (sbi keeps 10% of it for its own early stopping)
    X_tv = np.concatenate([concat_features(data, "train"), concat_features(data, "val")])
    u_tv = np.concatenate([data["u"]["train"], data["u"]["val"]])
    X_test = concat_features(data, "test")

    t0 = time.time()
    print(f"Training sbi NPE ({cfg['baseline']['density_estimator']}) on {len(X_tv)} simulations ...")
    posterior, pad = train_npe(u_tv, X_tv, cfg)
    train_s = time.time() - t0
    print(f"Trained in {train_s:.0f} s. Sampling posteriors for {len(X_test)} test recordings ...")
    t0 = time.time()
    u_samples, leakage = sample_npe(posterior, X_test, cfg["inference"]["n_posterior_samples"], k)
    samples = unscale_theta(u_samples, data["low"], data["high"])
    infer_s = time.time() - t0
    print(f"Sampled in {infer_s:.0f} s. Leakage (flow mass outside the prior, thrown away): {leakage:.1%}")
    post, ex = summarize_multi(samples, data["theta"]["test"], data["low"], data["high"], names)
    for n in names:
        m = post[n]
        print(f"  {n:6s} RMSE {m['rmse']:.4f}  contraction {m['contraction']:.3f}  cov50 {m['coverage_50']:.2f}  "
              f"cov90 {m['coverage_90']:.2f}  CRPSS {m['crpss']:.3f}")
    save_method(out, post, ex, names, data["theta"]["test"],
                {"train_seconds": round(train_s, 1), "inference_seconds": round(infer_s, 1), "padded_to_2d": pad,
                 "leakage": round(leakage, 4),
                 "modalities": data["modalities"], "density_estimator": cfg["baseline"]["density_estimator"]})
    print(f"Saved in {out}")

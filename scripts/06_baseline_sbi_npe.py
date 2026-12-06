"""
SCRIPT 06 - baseline: sbi's Neural Posterior Estimation (NPE) on the SAME features and the SAME simulations
(roadmap Step 12, light version). Run:  python scripts/06_baseline_sbi_npe.py
NPE trains a normalising flow that outputs the posterior directly (loss = negative log-likelihood of the true G).
sbi is used ONLY as a baseline; our own NRE (scripts 01, 04) is the method of the project.
Scored with exactly the same metrics as the NRE, on the same test set.
"""
import sys, os, json, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
import torch

from src.config import load_config, set_seed, ensure_dir
from src.pipeline import prepare_data
from src.features.preprocess import unscale_theta
from src.eval.metrics import summarize_posterior, coverage_curve


"""
train_npe(u, X, cfg, pad): trains sbi NPE on scaled parameters u [N] and features X [N, f] (CPU).
If pad is True a useless random second parameter is added (some sbi flows need at least 2 dimensions); it is ignored later.
Returns the trained posterior object.
"""
def train_npe(u, X, cfg, pad=False):
    try:
        from sbi.inference import NPE
    except ImportError:
        from sbi.inference import SNPE as NPE
    from sbi.utils import BoxUniform
    b = cfg["baseline"]
    theta = torch.from_numpy(u.astype(np.float32)).unsqueeze(1)
    if pad:
        theta = torch.cat([theta, torch.rand_like(theta)], dim=1)
    prior = BoxUniform(low=torch.zeros(theta.shape[1]), high=torch.ones(theta.shape[1]))
    inference = NPE(prior=prior, density_estimator=b["density_estimator"], device="cpu", show_progress_bars=False)
    inference = inference.append_simulations(theta, torch.from_numpy(X.astype(np.float32)))
    de = inference.train(training_batch_size=b["training_batch_size"], learning_rate=b["learning_rate"],
                         stop_after_epochs=b["stop_after_epochs"], max_num_epochs=b["max_num_epochs"],
                         show_train_summary=False)
    return inference.build_posterior(de)


"""
sample_npe(posterior, X, n_samples, pad): draws n_samples posterior samples of the scaled parameter for every row of X.
Returns an array [M, n_samples].
"""
def sample_npe(posterior, X, n_samples, pad=False):
    out = []
    for i in range(X.shape[0]):
        s = posterior.sample((n_samples,), x=torch.from_numpy(X[i].astype(np.float32)), show_progress_bars=False)
        out.append(s[:, 0].numpy())
    return np.stack(out)


if __name__ == "__main__":
    cfg = load_config()
    set_seed(cfg["seed"])
    out = ensure_dir(os.path.join(cfg["paths"]["results"], "npe"))
    data = prepare_data(cfg)
    # same training data as the NRE: train + validation (sbi keeps 10% of it for its own early stopping)
    X_tv = np.concatenate([data["X"]["train"], data["X"]["val"]])
    u_tv = np.concatenate([data["u"]["train"], data["u"]["val"]])

    t0 = time.time()
    pad = False
    try:
        print("Training sbi NPE (1 parameter) ...")
        posterior = train_npe(u_tv, X_tv, cfg, pad=False)
        posterior.sample((5,), x=torch.from_numpy(data["X"]["test"][0].astype(np.float32)), show_progress_bars=False)
    except Exception as e:
        print(f"1-D training failed ({type(e).__name__}: {e}). Retrying with a dummy second parameter ...")
        pad = True
        posterior = train_npe(u_tv, X_tv, cfg, pad=True)
    train_s = time.time() - t0

    print("Sampling posteriors for the test set ...")
    samples_u = sample_npe(posterior, data["X"]["test"], cfg["inference"]["n_posterior_samples"], pad)
    low, high = data["prior_low"], data["prior_high"]
    samples = unscale_theta(samples_u, low, high)
    post, ex = summarize_posterior(samples, data["g"]["test"], low, high)
    levels, cov = coverage_curve(samples, data["g"]["test"])
    print(f"\nsbi NPE test posterior metrics: {post}")

    json.dump({"posterior_test": post, "train_seconds": round(train_s, 1), "padded_to_2d": pad,
               "density_estimator": cfg["baseline"]["density_estimator"]}, open(out / "metrics.json", "w"), indent=2)
    np.savez(out / "posterior_test.npz", g_true=data["g"]["test"], mean=ex["mean"], std=ex["std"], pit=ex["pit"],
             cov_levels=levels, cov_values=cov)
    print(f"Saved in {out}")

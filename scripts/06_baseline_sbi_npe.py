"""
SCRIPT 06 - sbi Neural Posterior Estimation baseline on the same simulations, modalities, and parameter priors as NRE.
Run: python scripts/06_baseline_sbi_npe.py [--modalities fmri,eeg]
Results use the shared format consumed by script 07.
"""
import sys, os, argparse, pathlib, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

import numpy as np
import torch

from src.config import load_config, set_seed, ensure_dir
from src.eval.io import save_method
from src.pipeline import get_modalities, prepare_data, concat_features
from src.features.preprocess import unscale_theta
from src.eval.metrics import summarize_multi


"""
train_npe(u, X, cfg): trains sbi NPE for k scaled parameters and one concatenated feature vector per recording.
"""
def train_npe(u, X, cfg):
    try:
        from sbi.inference import NPE
    except ImportError:
        from sbi.inference import SNPE as NPE
    from sbi.utils import BoxUniform

    b = cfg["baseline"]
    theta = torch.from_numpy(np.asarray(u, dtype=np.float32))
    prior = BoxUniform(low=torch.zeros(theta.shape[1]), high=torch.ones(theta.shape[1]))
    inference = NPE(prior=prior, density_estimator=b["density_estimator"], device="cpu", show_progress_bars=False)
    inference = inference.append_simulations(theta, torch.from_numpy(np.asarray(X, dtype=np.float32)))
    density_estimator = inference.train(
        training_batch_size=b["training_batch_size"],
        learning_rate=b["learning_rate"],
        stop_after_epochs=b["stop_after_epochs"],
        max_num_epochs=b["max_num_epochs"],
        show_train_summary=False,
    )
    return inference.build_posterior(density_estimator)


"""
sample_npe(posterior, X, n_samples): draws joint posterior samples [M, n_samples, k] for the observations X.
"""
def sample_npe(posterior, X, n_samples):
    samples = []
    for row in X:
        draw = posterior.sample(
            (n_samples,), x=torch.from_numpy(np.asarray(row, dtype=np.float32)), show_progress_bars=False
        )
        samples.append(draw.detach().cpu().numpy())
    return np.stack(samples)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--modalities", default=None, help="comma-separated modality override, e.g. fmri,eeg")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    modalities = get_modalities(cfg, args.modalities)
    tag = "_".join(modalities)
    out = ensure_dir(os.path.join(cfg["paths"]["results"], tag, "npe"))
    data = prepare_data(cfg, modalities)
    X_train = np.concatenate([concat_features(data, "train"), concat_features(data, "val")])
    u_train = np.concatenate([data["u"]["train"], data["u"]["val"]])

    t0 = time.time()
    posterior = train_npe(u_train, X_train, cfg)
    train_s = time.time() - t0

    print("Sampling joint posteriors for the test set ...")
    X_test = concat_features(data, "test")
    samples_u = sample_npe(posterior, X_test, cfg["inference"]["n_posterior_samples"])
    samples = unscale_theta(samples_u, data["low"], data["high"])
    theta_true = data["theta"]["test"]
    metrics, extras = summarize_multi(samples, theta_true, data["low"], data["high"], data["names"])
    print(f"\nsbi NPE test posterior metrics: {metrics}")
    save_method(
        out, metrics, extras, data["names"], theta_true,
        {
            "modalities": modalities,
            "parameters": data["names"],
            "train_seconds": round(train_s, 1),
            "n_train": len(u_train),
            "density_estimator": cfg["baseline"]["density_estimator"],
        },
    )
    print(f"Saved sbi NPE results in {out}")

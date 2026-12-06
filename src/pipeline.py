"""
FILE PURPOSE: glue code shared by scripts 04, 05 and 06 so that the NRE, the hyperparameter runs and the baseline
all use exactly the same data, split and features.
"""
import numpy as np
import torch

from src.features.preprocess import (FeaturePreprocessor, load_dataset, make_split, scale_theta, unscale_theta)
from src.nre.model import RatioNet
from src.nre.infer import logits_on_grid, posterior_from_logits, sample_from_grid
from src.nre.train import train_nre
from src.eval.metrics import summarize_posterior, coverage_curve


"""
prepare_data(cfg): loads the HDF5 dataset, removes invalid simulations, splits 80/10/10, fits PCA and scalers on the
TRAINING part only, and scales G to [0, 1].
Returns a dict: X[split] features [n, f], g[split] true G, u[split] scaled G, n_feat, preprocessor,
prior_low, prior_high, n_total, n_valid.
"""
def prepare_data(cfg):
    ds = load_dataset(cfg["paths"]["dataset"])
    keep = ds["valid"].astype(bool)
    n_total, n_valid = len(keep), int(keep.sum())
    fc, sc, g = ds["fc_up"][keep], ds["scalars"][keep], ds["theta"][keep, 0]
    split = make_split(n_valid, cfg["seed"], tuple(cfg["dataset"]["split"]))
    pre = FeaturePreprocessor(cfg["features"]["n_pca"]).fit(fc[split["train"]], sc[split["train"]])
    low, high = cfg["prior"]["G_low"], cfg["prior"]["G_high"]
    data = {"X": {}, "g": {}, "u": {}, "preprocessor": pre, "prior_low": low, "prior_high": high,
            "n_total": n_total, "n_valid": n_valid}
    for name, idx in split.items():
        data["X"][name] = pre.transform(fc[idx], sc[idx])
        data["g"][name] = g[idx].astype(np.float32)
        data["u"][name] = scale_theta(g[idx], low, high).astype(np.float32)
    data["n_feat"] = data["X"]["train"].shape[1]
    return data


"""
get_hp(cfg, overrides): returns the training hyperparameters from the config (cfg["nre"]), with optional overrides.
"""
def get_hp(cfg, overrides=None):
    hp = dict(cfg["nre"])
    hp.update(overrides or {})
    return hp


"""
build_model(data, hp): creates an untrained RatioNet for one parameter and one data type (fMRI features).
"""
def build_model(data, hp):
    return RatioNet(theta_dim=1, x_dims=[data["n_feat"]], emb_dim=hp["emb_dim"], theta_hidden=hp["theta_hidden"],
                    x_hidden=hp["x_hidden"], head_hidden=hp["head_hidden"])


"""
to_tensors(data, split): converts one split to the (theta tensor [N,1], [feature tensor [N,f]]) format used by training.
"""
def to_tensors(data, split):
    return (torch.from_numpy(data["u"][split]).unsqueeze(1), [torch.from_numpy(data["X"][split])])


"""
fit_nre(cfg, data, hp, device, seed, verbose): builds and trains one ratio estimator on the training split,
early-stopping on the validation split. Returns (model, history).
"""
def fit_nre(cfg, data, hp, device="cpu", seed=0, verbose=True):
    torch.manual_seed(seed)
    model = build_model(data, hp)
    history = train_nre(model, to_tensors(data, "train"), to_tensors(data, "val"), hp, device, seed, verbose)
    return model, history


"""
posterior_for_split(model, data, split, cfg, device, seed): grid posterior for every simulation of a split.
Evaluates the logits on cfg["inference"]["n_grid"] points in [0, 1], uses a uniform prior, draws posterior samples,
converts them to original G units and scores them. Returns (metrics, extras) where extras has the grid, probs,
samples, posterior mean/std, rank values (pit), true G and the coverage curve.
"""
def posterior_for_split(model, data, split, cfg, device="cpu", seed=0):
    K = cfg["inference"]["n_grid"]
    grid_u = np.linspace(0.0, 1.0, K)
    logits = logits_on_grid(model, torch.from_numpy(grid_u.astype(np.float32)).unsqueeze(1),
                            [torch.from_numpy(data["X"][split])], device)
    probs = posterior_from_logits(logits)
    samples_u = sample_from_grid(probs, grid_u, cfg["inference"]["n_posterior_samples"], seed)
    low, high = data["prior_low"], data["prior_high"]
    samples = unscale_theta(samples_u, low, high)
    g_true = data["g"][split]
    metrics, ex = summarize_posterior(samples, g_true, low, high)
    levels, cov = coverage_curve(samples, g_true)
    ex.update({"grid": unscale_theta(grid_u, low, high), "probs": probs, "samples": samples, "g_true": g_true,
               "cov_levels": levels, "cov_values": cov})
    return metrics, ex

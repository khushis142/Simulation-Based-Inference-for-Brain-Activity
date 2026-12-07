"""
FILE PURPOSE: glue code shared by scripts 04, 05, 06, 06b and 08 so that the NRE, the hyperparameter runs and the
baselines all use exactly the same data, split and features.
"""
import numpy as np
import torch

from src.features.preprocess import (FeaturePreprocessor, load_dataset, make_split, scale_theta, unscale_theta)
from src.nre.model import RatioNet
from src.nre.infer import logits_on_grid, posterior_from_logits, make_grid, sample_from_grid_nd, grid_marginals
from src.nre.train import train_nre
from src.eval.metrics import summarize_multi
from src.params import inferred_params


def get_modalities(cfg, override=None):
    """get_modalities(cfg, override): which data types to use, e.g. ["fmri", "eeg"]. A command-line override such as
    "fmri,eeg" or "eeg" wins over cfg["features"]["modalities"]. Uses the configured modalities; if that setting is
    absent, falls back to ["fmri"]. The current prototype config selects both fMRI and EEG."""
    if override:
        modalities = [m.strip() for m in override.split(",") if m.strip()]
    else:
        modalities = list(cfg["features"].get("modalities", ["fmri"]))
    if not modalities or len(set(modalities)) != len(modalities):
        raise ValueError("choose one or more distinct modalities: fmri, eeg")
    unknown = set(modalities) - {"fmri", "eeg"}
    if unknown:
        raise ValueError(f"unknown modalities {sorted(unknown)} (use 'fmri' and/or 'eeg')")
    return modalities


def prepare_data(cfg, modalities=None, n_train=None):
    """prepare_data(cfg, modalities, n_train): loads the HDF5 dataset, removes invalid simulations, applies the configured
    train/validation/test split, fits PCA and scalers on the training portion only, and scales inferred parameters to [0, 1].
    modalities: list like ["fmri"], ["eeg"], ["fmri", "eeg"] (None = from the config).
    n_train: if given, only the first n_train training simulations are used (simulation-budget experiment); validation
    and test sets stay exactly the same, and the preprocessing is fitted on the smaller training set only.
    Returns a dict: X[split] = list of feature arrays (one per modality), x_dims, n_feat (total),
    theta[split] true parameters [n, k] (original units), u[split] scaled parameters [n, k], names (k parameter names),
    low / high (prior ranges [k]), preprocessor, modalities, n_total, n_valid."""
    mods = list(modalities) if modalities else get_modalities(cfg)
    if not mods or len(set(mods)) != len(mods) or set(mods) - {"fmri", "eeg"}:
        raise ValueError("modalities must contain distinct values from 'fmri' and 'eeg'")
    ds = load_dataset(cfg["paths"]["dataset"])
    if "eeg" in mods and "eeg_bp" not in ds:
        raise SystemExit("The dataset has no EEG features. Set eeg.enabled: true and run scripts/03_make_dataset.py again.")
    if "fmri" in mods and "fc_up" not in ds:
        raise SystemExit("The dataset has no fMRI features. Set fmri.enabled: true (and a new paths.dataset), run script 03 again.")
    keep = ds["valid"].astype(bool)
    n_total, n_valid = len(keep), int(keep.sum())
    feats = {k: ds[k][keep] for k in ("fc_up", "scalars", "eeg_bp", "eeg_fc") if k in ds}
    names, cols, low, high = inferred_params(cfg)
    theta = ds["theta"][keep][:, cols]
    split = make_split(n_valid, cfg["seed"], tuple(cfg["dataset"]["split"]))
    if n_train is not None:
        n_train = int(n_train)
        if n_train < 1 or n_train > len(split["train"]):
            raise ValueError(f"n_train must be between 1 and {len(split['train'])}")
        split["train"] = split["train"][:n_train]
    pre = FeaturePreprocessor(cfg["features"]["n_pca"], mods, cfg["features"].get("eeg_fc_pca", 0)).fit({k: v[split["train"]] for k, v in feats.items()})
    data = {"X": {}, "theta": {}, "u": {}, "preprocessor": pre, "modalities": mods, "names": names, "low": low, "high": high,
            "n_total": n_total, "n_valid": n_valid}
    for name, idx in split.items():
        data["X"][name] = pre.transform({k: v[idx] for k, v in feats.items()})
        data["theta"][name] = theta[idx].astype(np.float32)
        data["u"][name] = scale_theta(theta[idx], low, high).astype(np.float32)
    data["x_dims"] = [x.shape[1] for x in data["X"]["train"]]
    data["n_feat"] = int(sum(data["x_dims"]))
    return data


def concat_features(data, split):
    """concat_features(data, split): all modalities of one split glued side by side into one array [n, n_feat].
    Used by the baselines (sbi NPE, ABC), which take a single feature vector."""
    return np.hstack(data["X"][split]).astype(np.float32)


def get_hp(cfg, overrides=None):
    """get_hp(cfg, overrides): returns the training hyperparameters from the config (cfg["nre"]), with optional overrides."""
    hp = dict(cfg["nre"])
    hp.update(overrides or {})
    return hp


def build_model(data, hp):
    """build_model(data, hp): creates an untrained RatioNet for k parameters and one encoder per data type
    (x_dims = [54] for fMRI only, [310] for EEG only, [54, 310] for both)."""
    return RatioNet(theta_dim=len(data["names"]), x_dims=data["x_dims"], emb_dim=hp["emb_dim"], theta_hidden=hp["theta_hidden"],
                    x_hidden=hp["x_hidden"], head_hidden=hp["head_hidden"])


def to_tensors(data, split):
    """to_tensors(data, split): converts one split to the (theta tensor [N, k] (scaled), [feature tensor [N, f] per modality])
    format used by training."""
    u = np.asarray(data["u"][split], dtype=np.float32)
    u = u[:, None] if u.ndim == 1 else u
    return (torch.from_numpy(u), [torch.from_numpy(x) for x in data["X"][split]])


def fit_nre(cfg, data, hp, device="cpu", seed=0, verbose=True):
    """fit_nre(cfg, data, hp, device, seed, verbose): builds and trains one ratio estimator on the training split,
    early-stopping on the validation split. Returns (model, history)."""
    torch.manual_seed(seed)
    model = build_model(data, hp)
    history = train_nre(model, to_tensors(data, "train"), to_tensors(data, "val"), hp, device, seed, verbose)
    return model, history


def posterior_for_split(model, data, split, cfg, device="cpu", seed=0, max_n=None):
    """posterior_for_split(model, data, split, cfg, device, seed, max_n): grid posterior for every simulation of a split
    (only the first max_n simulations if max_n is given, to save time).
    One parameter: inference.n_grid points in [0, 1]. k parameters: inference.n_grid_per_dim points per parameter (n^k grid).
    Uniform prior, so posterior = softmax(logits) over the grid. Draws inference.n_posterior_samples samples per simulation,
    converts them to original units and scores every parameter (summarize_multi).
    Returns (metrics, extras): metrics = {name: {...}, "mean": {...}}; extras = {name: {...}} plus
    "samples" [M, S, k], "theta_true" [M, k], "axis" (grid axis in original units per parameter: list of k arrays),
    "marginals" (list of k arrays [M, n], 1D marginal posterior of each parameter on its axis)."""
    names = data["names"]
    sl = slice(None) if max_n is None else slice(0, int(max_n))
    k = len(names)
    n = cfg["inference"]["n_grid"] if k == 1 else cfg["inference"]["n_grid_per_dim"]
    axis_u, grid_u = make_grid(k, n)
    logits = logits_on_grid(model, torch.from_numpy(grid_u.astype(np.float32)),
                            [torch.from_numpy(x[sl]) for x in data["X"][split]], device)
    probs = posterior_from_logits(logits)
    del logits
    samples_u = sample_from_grid_nd(probs, axis_u, k, cfg["inference"]["n_posterior_samples"], seed)
    low, high = np.asarray(data["low"]), np.asarray(data["high"])
    samples = unscale_theta(samples_u, low, high)
    theta_true = np.asarray(data["theta"][split])[sl].reshape(len(samples), k)
    metrics, ex = summarize_multi(samples, theta_true, low, high, names)
    ex.update({"samples": samples, "theta_true": theta_true,
               "axis": [unscale_theta(axis_u, low[j], high[j]) for j in range(k)],
               "marginals": grid_marginals(probs, n, k)})
    return metrics, ex

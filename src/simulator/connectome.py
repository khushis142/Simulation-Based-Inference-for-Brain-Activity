"""
FILE PURPOSE: provides the structural connectome C (a regions x regions matrix of connection strengths).
Prototype: a SYNTHETIC placeholder is used unless a real matrix file is given in the config.
Step 3 of the roadmap (decide atlas + connectome with the mentor) replaces the placeholder.
"""
import os
import numpy as np


def make_synthetic_connectome(n_regions=68, seed=0):
    """make_synthetic_connectome(n_regions, seed): builds a fake but brain-like connectome.
    Regions get random 3D positions; connection strength falls with distance and is multiplied by a
    log-normal random factor; the matrix is made symmetric, the weakest 60% of links are removed,
    the diagonal is 0, and everything is divided by the maximum so the largest weight is 1."""
    rng = np.random.default_rng(seed)
    pos = rng.normal(size=(n_regions, 3))
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    w = np.exp(-dist / 1.0) * rng.lognormal(0.0, 0.8, size=(n_regions, n_regions))
    w = (w + w.T) / 2.0
    np.fill_diagonal(w, 0.0)
    thr = np.quantile(w[np.triu_indices(n_regions, 1)], 0.6)
    w[w < thr] = 0.0
    return w / w.max()


def load_connectome(cfg):
    """load_connectome(cfg): returns C as float32, normalised by its maximum, with a zero diagonal.
    If cfg["connectome"]["path"] points to a .npy or .csv file, that matrix is used.
    Otherwise the synthetic placeholder is used and a loud warning is printed."""
    ccfg = cfg["connectome"]
    path = ccfg.get("path")
    if path and os.path.exists(path):
        C = np.load(path) if path.endswith(".npy") else np.loadtxt(path, delimiter=",")
        assert C.ndim == 2 and C.shape[0] == C.shape[1], "connectome must be a square matrix"
        C = C.astype(np.float64)
        np.fill_diagonal(C, 0.0)
        C = C / C.max()
        print(f"[connectome] loaded {path}, shape {C.shape}")
    else:
        print("=" * 78)
        print("WARNING: using a SYNTHETIC placeholder connectome (not a real brain).")
        print("Fine for testing the pipeline. Replace it before real results (roadmap Step 3):")
        print("set connectome.path in configs/prototype.yaml to a real .npy matrix.")
        print("=" * 78)
        C = make_synthetic_connectome(ccfg["n_regions"], ccfg["synthetic_seed"])
    return C.astype(np.float32)

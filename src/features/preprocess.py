"""
FILE PURPOSE: everything between the saved dataset file and the network input: load HDF5, split into
train/validation/test, fit PCA + standardisation on TRAINING data only, and scale the parameter to [0, 1].
"""
import numpy as np
import joblib
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


"""
load_dataset(h5_path): reads the HDF5 file made by scripts/03_make_dataset.py and returns a dict of NumPy arrays:
theta [n,3] (G, P, sigma), fc_up [n,pairs], scalars [n,4], valid [n] (bool). Only the first n_done rows are returned.
"""
def load_dataset(h5_path):
    import h5py
    with h5py.File(h5_path, "r") as f:
        n_done = int(f.attrs["n_done"])
        return {k: f[k][:n_done] for k in ("theta", "fc_up", "scalars", "valid")}


"""
make_split(n, seed, fractions): random split of the indices 0..n-1 into train/val/test (default 80/10/10).
The seed makes the split identical in every script (NRE, hyperparameters, baseline), so comparisons are fair.
Returns a dict {"train": idx, "val": idx, "test": idx}.
"""
def make_split(n, seed, fractions=(0.8, 0.1, 0.1)):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_tr = int(round(fractions[0] * n))
    n_va = int(round(fractions[1] * n))
    return {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}


"""
scale_theta(g, low, high) / unscale_theta(u, low, high): map the parameter between its prior range [low, high]
and the interval [0, 1] that the network uses.
"""
def scale_theta(g, low, high):
    return (np.asarray(g) - low) / (high - low)


def unscale_theta(u, low, high):
    return low + np.asarray(u) * (high - low)


"""
FeaturePreprocessor: turns raw features into the final network input.
fit(fc_up, scalars): learns PCA (n_pca components) on the FC rows and a StandardScaler on [PCA scores + scalars].
transform(fc_up, scalars): applies them. Fit on TRAINING data only (no information leaks from val/test).
save(path) / load(path): store or restore it with joblib (needed later for real data, roadmap Step 13).
"""
class FeaturePreprocessor:
    def __init__(self, n_pca=50):
        self.n_pca = n_pca
        self.pca = None
        self.scaler = None

    def fit(self, fc_up, scalars):
        self.pca = PCA(n_components=self.n_pca, random_state=0).fit(fc_up)
        self.scaler = StandardScaler().fit(np.hstack([self.pca.transform(fc_up), scalars]))
        return self

    def transform(self, fc_up, scalars):
        z = np.hstack([self.pca.transform(fc_up), scalars])
        return self.scaler.transform(z).astype(np.float32)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)

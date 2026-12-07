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
theta [n,3] (G, P, sigma), fc_up [n,pairs], scalars [n,4], valid [n] (bool) and, if the file has EEG, eeg_bp [n, 310].
Only the first n_done rows are returned.
"""
def load_dataset(h5_path):
    import h5py
    with h5py.File(h5_path, "r") as f:
        n_done = int(f.attrs["n_done"])
        return {k: f[k][:n_done] for k in ("theta", "fc_up", "scalars", "valid", "eeg_bp", "eeg_fc") if k in f}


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
FeaturePreprocessor: turns raw features into the final network input, one array per data type (modality).
  modalities: list such as ["fmri"], ["eeg"] or ["fmri", "eeg"]; the output list has the same order.
  fMRI: PCA (n_pca components) on the FC rows, then a StandardScaler on [PCA scores + 4 scalars]  -> n_pca + 4 numbers.
  EEG : a StandardScaler on the 310 log relative band powers                                       -> 310 numbers,
        plus (if eeg_fc_pca > 0 and "eeg_fc" is given) PCA of the EEG channel correlations           -> + eeg_fc_pca numbers.
fit(feats): feats is a dict with the raw arrays ("fc_up", "scalars", "eeg_bp"). Fit on TRAINING data only.
transform(feats): returns a list of float32 arrays [n, f_k], one per modality.
save(path) / load(path): store or restore it with joblib (needed later for real data, roadmap Step 13).
"""
class FeaturePreprocessor:
    def __init__(self, n_pca=50, modalities=("fmri",), eeg_fc_pca=0):
        self.n_pca = n_pca
        self.eeg_fc_pca = eeg_fc_pca
        self.eeg_pca = None
        self.modalities = list(modalities)
        self.pca = None
        self.scaler = None
        self.eeg_scaler = None

    def fit(self, feats):
        unknown = set(self.modalities) - {"fmri", "eeg"}
        if unknown:
            raise ValueError(f"unknown modalities {sorted(unknown)} (use 'fmri' and/or 'eeg')")
        if "fmri" in self.modalities:
            missing = {"fc_up", "scalars"} - feats.keys()
            if missing:
                raise ValueError(f"fMRI features missing from dataset: {sorted(missing)}")
            self.pca = PCA(n_components=self.n_pca, random_state=0).fit(feats["fc_up"])
            self.scaler = StandardScaler().fit(np.hstack([self.pca.transform(feats["fc_up"]), feats["scalars"]]))
        if "eeg" in self.modalities:
            if "eeg_bp" not in feats:
                raise ValueError("EEG band-power features are missing from the dataset")
            if self.eeg_fc_pca:
                if "eeg_fc" not in feats:
                    raise ValueError("features.eeg_fc_pca > 0 requires EEG FC in the dataset; set eeg.fc: true and regenerate")
                self.eeg_pca = PCA(n_components=self.eeg_fc_pca, random_state=0).fit(feats["eeg_fc"])
            self.eeg_scaler = StandardScaler().fit(self._eeg_raw(feats))
        return self

    def _eeg_raw(self, feats):
        if self.eeg_pca is None:
            return feats["eeg_bp"]
        return np.hstack([feats["eeg_bp"], self.eeg_pca.transform(feats["eeg_fc"])])

    def transform(self, feats):
        out = []
        for m in self.modalities:
            if m == "fmri":
                z = np.hstack([self.pca.transform(feats["fc_up"]), feats["scalars"]])
                out.append(self.scaler.transform(z).astype(np.float32))
            elif m == "eeg":
                out.append(self.eeg_scaler.transform(self._eeg_raw(feats)).astype(np.float32))
            else:
                raise ValueError(f"unknown modality {m!r} (use 'fmri' or 'eeg')")
        return out

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)

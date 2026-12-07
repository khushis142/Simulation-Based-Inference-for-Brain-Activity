"""Tests for the associated project implementation."""
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from src.pipeline import build_model, get_modalities, prepare_data, posterior_for_split, to_tensors


class MultimodalPipelineTests(unittest.TestCase):
    """Test joint and single-modality preprocessing and posterior grid shapes."""
    def test_joint_dataset_prepares_and_scores_all_parameters(self):
        """Check joint and single-modality preprocessing plus 3D posterior output shapes."""
        n = 30
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "joint.h5"
            with h5py.File(dataset_path, "w") as f:
                f.attrs["n_done"] = n
                f.create_dataset("theta", data=np.column_stack([
                    rng.uniform(0, 1, n), rng.uniform(0.5, 2, n), rng.uniform(0.2, 0.8, n),
                ]).astype(np.float32))
                f.create_dataset("fc_up", data=rng.normal(size=(n, 6)).astype(np.float32))
                f.create_dataset("scalars", data=rng.normal(size=(n, 4)).astype(np.float32))
                f.create_dataset("eeg_bp", data=rng.normal(size=(n, 10)).astype(np.float32))
                f.create_dataset("valid", data=np.ones(n, dtype=bool))

            cfg = {
                "paths": {"dataset": str(dataset_path)},
                "seed": 3,
                "dataset": {"split": [0.6, 0.2, 0.2]},
                "features": {"n_pca": 3, "eeg_fc_pca": 0, "modalities": ["fmri", "eeg"]},
                "prior": {"infer": ["G", "P", "sigma"], "G": [0, 1], "P": [0.5, 2], "sigma": [0.2, 0.8]},
                "simulator": {"fixed_P": 1.25, "fixed_sigma": 0.5},
                "inference": {"n_grid": 5, "n_grid_per_dim": 3, "n_posterior_samples": 8},
            }
            self.assertEqual(get_modalities(cfg, "fmri,eeg"), ["fmri", "eeg"])
            data = prepare_data(cfg)
            self.assertEqual(data["names"], ["G", "P", "sigma"])
            self.assertEqual(data["x_dims"], [7, 10])
            self.assertEqual(prepare_data(cfg, ["fmri"])["x_dims"], [7])
            self.assertEqual(prepare_data(cfg, ["eeg"])["x_dims"], [10])
            theta, xs = to_tensors(data, "test")
            self.assertEqual(tuple(theta.shape), (6, 3))
            self.assertEqual([tuple(x.shape[1:]) for x in xs], [(7,), (10,)])

            hp = {"emb_dim": 8, "theta_hidden": 8, "x_hidden": 8, "head_hidden": 8}
            model = build_model(data, hp)
            logits = model(theta, xs)
            self.assertEqual(tuple(logits.shape), (6,))
            metrics, extras = posterior_for_split(model, data, "test", cfg, seed=5)
            self.assertEqual(set(metrics), {"G", "P", "sigma", "mean"})
            self.assertEqual(tuple(extras["samples"].shape), (6, 8, 3))
            self.assertEqual(len(extras["marginals"]), 3)
            self.assertTrue(np.isfinite(metrics["mean"]["nrmse"]))


if __name__ == "__main__":
    unittest.main()

"""Tests for the associated project implementation."""
import unittest

import numpy as np

from src.observation.eeg import make_synthetic_leadfield, project_to_sensors
from src.simulator.settings import eeg_recording_settings, simulation_settings
from src.simulator.wilson_cowan import simulate_wc


def small_config(fmri_enabled=True, eeg_enabled=True):
    """
    small_config(fmri_enabled, eeg_enabled): minimal simulator settings for testing modality timing.
    """
    return {
        "simulator": {"dt_ms": 2.0, "save_dt_s": 0.1},
        "fmri": {
            "enabled": fmri_enabled,
            "discard_s": 30.0,
            "n_tr": 300,
            "tr_s": 1.4,
        },
        "eeg": {
            "enabled": eeg_enabled,
            "discard_s": 5.0,
            "window_s": 20.0,
            "fs_hz": 250,
        },
    }


class MultimodalObservationTests(unittest.TestCase):
    """Test simulation timing, lead-field projection, and joint EEG/fMRI support."""
    def test_joint_simulation_covers_both_modalities(self):
        """Check that the requested EEG window fits inside the joint fMRI simulation."""
        cfg = small_config()
        n_steps, save_every, total_s = simulation_settings(cfg)
        every, start, samples = eeg_recording_settings(cfg)
        self.assertEqual(total_s, 451.4)
        self.assertEqual(n_steps, 225700)
        self.assertEqual(save_every, 50)
        self.assertEqual((every, start, samples), (2, 15000, 5000))

    def test_eeg_only_uses_short_recording_duration(self):
        """Check that EEG-only simulations do not inherit the long fMRI duration."""
        cfg = small_config(fmri_enabled=False)
        n_steps, save_every, total_s = simulation_settings(cfg)
        self.assertEqual(total_s, 25.0)
        self.assertEqual(n_steps, 12500)
        self.assertEqual(save_every, 50)

    def test_leadfield_and_projection_shapes_and_repeatability(self):
        """Check placeholder lead-field normalization and deterministic sensor projection."""
        leadfield = make_synthetic_leadfield(4, 3, seed=7)
        self.assertEqual(leadfield.shape, (4, 3))
        np.testing.assert_allclose(np.linalg.norm(leadfield, axis=1), 1.0)

        E = np.arange(2 * 3 * 8, dtype=np.float32).reshape(2, 3, 8)
        clean = project_to_sensors(E, leadfield, sensor_noise_rel=0.0)
        self.assertEqual(clean.shape, (2, 4, 8))
        noisy_a = project_to_sensors(E, leadfield, sensor_noise_rel=0.1, seed=11)
        noisy_b = project_to_sensors(E, leadfield, sensor_noise_rel=0.1, seed=11)
        np.testing.assert_array_equal(noisy_a, noisy_b)

    def test_invalid_modality_and_sampling_settings_raise(self):
        """Reject disabled modalities and an EEG rate that cannot be sampled by the simulator."""
        cfg = small_config(fmri_enabled=False, eeg_enabled=False)
        with self.assertRaises(ValueError):
            simulation_settings(cfg)

    def test_simulator_returns_low_and_high_rate_outputs(self):
        """Check both milestone-1 point recording and milestone-2 averaged fast capture."""
        theta = np.array([[0.5, 1.25, 0.5]], dtype=np.float32)
        connectome = np.zeros((2, 2), dtype=np.float32)
        averaged, recording = simulate_wc(
            theta, connectome, n_steps=20, dt=2.0, save_every=5, seed=3,
            record_every=2, record_start_step=4, record_n=5,
        )
        self.assertEqual(tuple(averaged.shape), (1, 2, 4))
        self.assertEqual(tuple(recording.shape), (1, 2, 5))
        averaged, fast = simulate_wc(
            theta, connectome, n_steps=20, dt=2.0, save_every=5, seed=3,
            fast_every=2, fast_start=4, fast_steps=10,
        )
        self.assertEqual(tuple(averaged.shape), (1, 2, 4))
        self.assertEqual(tuple(fast.shape), (1, 2, 5))
        cfg = small_config()
        cfg["eeg"]["fs_hz"] = 200
        with self.assertRaises(ValueError):
            simulation_settings(cfg)


if __name__ == "__main__":
    unittest.main()

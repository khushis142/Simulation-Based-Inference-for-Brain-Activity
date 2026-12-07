"""Tests for parameter-aware evaluation plots."""
import unittest
from unittest.mock import patch

import numpy as np

from src.eval import plots


class EvaluationPlotTests(unittest.TestCase):
    """Test that evaluation plots identify the parameter they display."""

    def test_calibration_plot_uses_requested_parameter_name(self):
        """Check custom parameter names appear in calibration labels and the default remains G."""
        figures = []
        with patch.object(plots, "_save", side_effect=lambda fig, path: figures.append(fig)):
            args = (np.array([0.2, 0.8]), np.array([0.5]), np.array([0.5]), "unused")
            plots.plot_calibration(*args, parameter_name="P")
            plots.plot_calibration(*args)

        try:
            self.assertEqual(figures[0].axes[0].get_xlabel(), "rank of true P in its posterior")
            self.assertEqual(figures[1].axes[0].get_xlabel(), "rank of true G in its posterior")
        finally:
            for figure in figures:
                plots.plt.close(figure)


if __name__ == "__main__":
    unittest.main()

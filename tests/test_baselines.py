import unittest

import numpy as np

from indusmind.baselines import check_split, metrics


class BaselineTests(unittest.TestCase):
    def test_equal_engine_weight_and_last_30(self):
        score = metrics([1, 1, 2], np.array([30, 29, 0]), [30, 31, 5])
        self.assertEqual(score["mae"], 3)
        self.assertAlmostEqual(score["rmse"], np.sqrt(13.5))
        self.assertEqual(score["final30_mae"], 3.5)

    def test_asymmetric_penalty(self):
        y = np.array([20])
        self.assertAlmostEqual(metrics([1], y, [7])["phm_sum"], np.expm1(1))
        self.assertAlmostEqual(metrics([1], y, [30])["phm_sum"], np.expm1(1))

    def test_overlapping_engines(self):
        with self.assertRaisesRegex(ValueError, "Shared"):
            check_split({"engine": [1, 2]}, {"engine": [2, 3]}, {})

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            metrics([1], np.array([1]), [np.nan])

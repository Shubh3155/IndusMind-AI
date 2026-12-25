import unittest

import numpy as np
import pandas as pd

from indusmind.features import SENSORS, features


class FeatureTests(unittest.TestCase):
    def setUp(self):
        t = np.arange(1, 14)
        self.d = pd.DataFrame({c: 100 + 2*t for c in SENSORS})
        self.d["engine"] = 1
        self.d["cycle"] = t

    def test_trailing_window(self):
        x = features(self.d)
        self.assertEqual(x.shape, (13, 74))
        self.assertTrue(np.isfinite(x).all().all())
        last = x.iloc[-1]
        self.assertAlmostEqual(last.sensor_2_mean10, 117)
        self.assertAlmostEqual(last.sensor_2_std10, np.sqrt(33))
        self.assertAlmostEqual(last.sensor_2_slope10, 2)
        self.assertEqual(last.sensor_2_delta, 2)
        self.assertEqual(last.sensor_2_lag5, 116)
        self.assertAlmostEqual(last.drift_pct, 100 * (117-102)/102 * 4/12)

    def test_history_only(self):
        before = features(self.d.iloc[:7])
        self.d.loc[7:, SENSORS] = 500
        self.d["rul"] = -999
        pd.testing.assert_frame_equal(before, features(self.d).iloc[:7])

    def test_engine_reset(self):
        other = self.d.copy()
        other["engine"] = 2
        other[SENSORS] = 7
        x = features(pd.concat([self.d, other], ignore_index=True))
        self.assertEqual(x.iloc[13].sensor_2_lag5, 7)
        self.assertEqual(x.iloc[13].sensor_2_mean10, 7)
        for c in ["sensor_2_std10", "sensor_2_delta", "sensor_2_slope10", "drift_pct"]:
            self.assertEqual(x.iloc[13][c], 0)

    def test_missing_cycle(self):
        with self.assertRaises(ValueError):
            features(self.d.drop(2))

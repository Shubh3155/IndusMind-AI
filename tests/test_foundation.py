import unittest

import numpy as np
import pandas as pd

from indusmind.foundation import SENSORS, examples
from indusmind.forecast_report import aggregate, summarize


class ForecastTests(unittest.TestCase):
    def setUp(self):
        ids = np.repeat([1, 2, 3], 84)
        cycle = np.tile(np.arange(1, 85), 3)
        self.data = pd.DataFrame({s: ids*100 + cycle for s in SENSORS})
        self.data["engine"], self.data["cycle"] = ids, cycle

    def test_exact_future_and_engine_boundaries(self):
        k, x, y = examples(self.data, [1], [2, 3])
        self.assertEqual(x.shape, (48, 64))
        self.assertEqual(y.shape, (48, 10))
        np.testing.assert_array_equal(x[:, -1], k.engine*100 + k.origin)
        np.testing.assert_array_equal(y[:, 0], x[:, -1]+1)
        np.testing.assert_array_equal(y[:, -1], x[:, -1]+10)
        np.testing.assert_allclose(k.scale, np.std(np.arange(84)))

    def test_no_future_or_label_input(self):
        k, x, y = examples(self.data, [1], [2, 3])
        self.data.loc[(self.data.engine > 1) & (self.data.cycle > 74), SENSORS] = 9999
        self.data["rul"] = 1234
        k2, x2, y2 = examples(self.data, [1], [2, 3])
        np.testing.assert_array_equal(x, x2)
        pd.testing.assert_frame_equal(k, k2)
        self.assertFalse(np.array_equal(y, y2))

    def test_disjoint_partitions(self):
        with self.assertRaises(ValueError):
            examples(self.data, [1, 2], [2, 3])

    def test_equal_engine_weight_and_coverage(self):
        k, x, y = examples(self.data.iloc[:-10], [1], [2, 3])
        offset = np.where(k.engine.to_numpy()[:, None] == 2, 0, 2)
        mid = y + offset
        q = np.stack([mid-1, mid, mid+1], axis=-1)
        rows = summarize(k, x, y, {"test": q})
        result = aggregate(rows, []).loc["test"]
        self.assertAlmostEqual(result.coverage, .5)
        self.assertAlmostEqual(result.scaled_mae, 1/k.scale.iloc[0])

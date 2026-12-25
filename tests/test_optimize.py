import unittest

import numpy as np
from sklearn.dummy import DummyRegressor

from indusmind.optimize import fit_predict, folds


class OptimizationTests(unittest.TestCase):
    def test_unseen_groups_once(self):
        d = {"engine": np.repeat(np.arange(10), 3), "raw": np.zeros((30, 2))}
        seen = []
        for a, b in folds(d):
            self.assertFalse(set(d["engine"][a]) & set(d["engine"][b]))
            seen.extend(b)
        self.assertEqual(sorted(seen), list(range(30)))

    def test_only_fit_labels_capped(self):
        x = np.ones((2, 1))
        y = np.array([50, 250])
        model = DummyRegressor()
        np.testing.assert_array_equal(fit_predict(model, x, y, x, 125), [87.5, 87.5])
        np.testing.assert_array_equal(y, [50, 250])
        np.testing.assert_array_equal(fit_predict(model, x, y, x), [150, 150])

    def test_nonnegative_predictions(self):
        x = np.ones((1, 1))
        pred = fit_predict(DummyRegressor(strategy="constant", constant=-1), x, [2], x)
        self.assertEqual(pred[0], 0)

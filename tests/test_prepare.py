import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from indusmind.prepare import SENSORS, prepare, transform, windows


class PreparationTests(unittest.TestCase):
    def test_windows_skip_gaps_and_boundaries(self):
        x = np.arange(9)[:, None]
        seq, end = windows(x, np.array([1]*6 + [2]*3),
                           np.array([1, 2, 3, 5, 6, 7, 1, 2, 3]), 3)
        np.testing.assert_array_equal(end, [2, 5, 8])
        np.testing.assert_array_equal(seq[:, :, 0], np.arange(9).reshape(3, 3))

    def test_short_history(self):
        with self.assertRaises(ValueError):
            windows(np.ones((2, 1)), np.ones(2), np.arange(2), 3)

    def test_split_scaling_and_alignment(self):
        ids = np.repeat(np.arange(1, 6), 32)
        cycle = np.tile(np.arange(1, 33), 5)
        d = pd.DataFrame({s: ids*100 + cycle for s in SENSORS})
        d["engine"], d["cycle"], d["rul"] = ids, cycle, 32-cycle
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            prepare(d, out)
            spec = json.loads((out / "preprocessing.json").read_text())
            self.assertFalse(set(spec["train_ids"]) & set(spec["validation_ids"]))
            self.assertEqual(len(spec["train_ids"]), 4)
            self.assertNotIn("rul", spec["columns"])
            self.assertNotIn("engine", spec["columns"])
            mask = d.engine.isin(spec["train_ids"])
            self.assertAlmostEqual(spec["mean"][1], d.sensor_2[mask].mean())
            with np.load(out / "validation.npz") as v:
                np.testing.assert_array_equal(v["sequence_y"], [2, 1, 0])
                np.testing.assert_array_equal(v["sequences"][:, -1], v["standardized"][v["end"], 1:13])
                raw = pd.DataFrame(v["raw"], columns=spec["columns"])
                np.testing.assert_allclose(transform(raw.iloc[:, ::-1], spec),
                                           v["standardized"], atol=1e-4)
                with self.assertRaises(ValueError):
                    transform(raw.drop(columns="cycle"), spec)

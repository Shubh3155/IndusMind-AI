import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from indusmind.cmapss import load


class TestFD001(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name) / "cycles.txt"
        self.truth = Path(tmp.name) / "offsets.txt"
        self.raw.write_text("".join(f"{e} {c}" + " 0"*24 + "\n"
                                    for e, c in [(1, 1), (1, 2), (2, 1)]))

    def test_training(self):
        self.assertEqual(load(self.raw).rul.tolist(), [1, 0, 0])

    def test_truncated(self):
        self.truth.write_text("12\n7\n")
        self.assertEqual(load(self.raw, self.truth).rul.tolist(), [13, 12, 7])

    def test_missing_truth(self):
        self.truth.write_text("12\n")
        with self.assertRaises(ValueError):
            load(self.raw, self.truth)

    def test_cycle_gap(self):
        self.raw.write_text(self.raw.read_text().replace("1 2 ", "1 3 "))
        with self.assertRaises(ValueError):
            load(self.raw)

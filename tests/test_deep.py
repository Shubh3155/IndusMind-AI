import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "Install requirements-deep.txt")
class DeepTests(unittest.TestCase):
    def test_models_have_finite_gradients(self):
        import torch
        from indusmind.networks import NAMES, Regressor
        for name in NAMES:
            net = Regressor(name)
            y = net(torch.ones(3, 30, 12))
            self.assertEqual(tuple(y.shape), (3,))
            y.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_tcn_causality(self):
        import torch
        from indusmind.networks import Regressor
        encoder = Regressor("TCN").eval().encoder
        x = torch.randn(2, 12, 30)
        before = encoder(x)
        x[:, :, 15:] += 100
        torch.testing.assert_close(before[:, :, :15], encoder(x)[:, :, :15])

    def test_target_alignment(self):
        import numpy as np
        import pandas as pd
        from indusmind.deep import prepare
        df = pd.DataFrame(dict(engine=np.repeat([1, 2], 31),
                               cycle=np.tile(np.arange(1, 32), 2),
                               y=np.tile(np.arange(30, -1, -1), 2)))
        raw = np.repeat(df.engine.to_numpy()[:, None], 12, axis=1)
        x, target = prepare(df, raw, df.index, 0, 1)
        self.assertEqual(target.y.tolist(), [1, 0, 1, 0])
        np.testing.assert_array_equal(x[:, 0, 0], [1, 1, 2, 2])

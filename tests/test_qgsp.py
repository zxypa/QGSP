"""Regression tests for QGSP training and online prediction."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
import torch

from qgsp import QGSP


class TestQGSP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(4)
        cls.errors = np.random.default_rng(11111).normal(size=(160, 2))

    def test_predict_then_update(self):
        model = QGSP()
        with self.assertRaises(RuntimeError):
            model.predict(0.0)
        model.fit(self.errors[:, 0])
        with self.assertRaises(RuntimeError):
            model.update(0.0)

        lo, hi = model.predict(2.0)
        self.assertEqual(lo.shape, (1,))
        self.assertLessEqual(lo[0], hi[0])
        self.assertAlmostEqual(model.alpha_, 0.1)
        with self.assertRaises(RuntimeError):
            model.predict(2.0)
        model.update(hi[0] + 1.0)
        self.assertAlmostEqual(model.alpha_, 0.1 + 0.01 * (0.1 - 1.0))
        with self.assertRaises(RuntimeError):
            model.update(0.0)

    def test_masked_feedback_and_non_crossing_quantiles(self):
        errors = self.errors.copy()
        errors[40, 0] = np.nan
        model = QGSP(extra_lags=(49,)).fit(errors, mask=np.isfinite(errors))
        grid = model._grid()
        self.assertEqual(grid.shape, (2, 13))
        self.assertTrue(np.isfinite(grid).all())
        self.assertTrue((np.diff(grid, axis=1) >= 0).all())

        lo, hi = model.predict([1.0, 2.0])
        self.assertTrue((lo <= hi).all())
        # The second series misses, but only the first is observed.
        model.update([(lo[0] + hi[0]) / 2, hi[1] + 1], mask=[True, False])
        self.assertAlmostEqual(model.alpha_, 0.101)
        model.predict([1.0, 2.0])
        model.update([np.nan, np.nan])
        self.assertAlmostEqual(model.alpha_, 0.101)
        self.assertTrue(np.isfinite(model._grid()).all())

    def test_history_gap_advances_without_feedback(self):
        model = QGSP().fit(self.errors[:120])
        online = deepcopy(model)
        model.extend_history(self.errors[120:])
        for row in self.errors[120:]:
            online.predict([0.0, 0.0])
            online.update(row, mask=[False, False])
        self.assertEqual(model.alpha_, model.target_alpha)
        np.testing.assert_array_equal(model._grid(), online._grid())

    def test_lbfgs_recomputes_gradients_at_every_evaluation(self):
        step = torch.optim.LBFGS.step
        calls = 0

        def checked_step(optimizer, closure):
            params = optimizer.param_groups[0]["params"]

            def checked_closure():
                nonlocal calls
                # Stale or accumulated gradients would remain non-finite.
                for param in params:
                    param.grad = torch.full_like(param, float("nan"))
                loss = closure()
                for param in params:
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(torch.isfinite(param.grad).all().item())
                calls += 1
                return loss

            return step(optimizer, checked_closure)

        with patch.object(torch.optim.LBFGS, "step", checked_step):
            QGSP().fit(self.errors)
        self.assertGreater(calls, 1)


if __name__ == "__main__":
    unittest.main()

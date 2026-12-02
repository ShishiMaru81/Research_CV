import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / name) for name in ("pilot", "development_blend", "development_ema")]

from external_ema import arm_name, contrasts_for, guard_role, nested_states
from pilot import bn_state, restore
from dev_ema import calibrate


class SnapshotTests(unittest.TestCase):
    def test_nested_ema_matches_an_independent_forward_trace_at_each_budget(self):
        batches = [torch.tensor([[float(i)], [float(i + 3)]]) for i in range(12)]
        model = nn.Sequential(nn.BatchNorm1d(1)).requires_grad_(False).eval()
        model[0].running_mean.fill_(4.0)
        model[0].running_var.fill_(9.0)
        model[0].num_batches_tracked.fill_(13)
        anchor = bn_state(model)
        for mode in ("reset", "retain"):
            actual = nested_states(model, anchor, batches, ("0",), mode, (3, 12), 2)
            for budget in (3, 12):
                restore(model, anchor)
                calibrate(model, batches[:budget], ("0",), mode)
                expected = bn_state(model)
                self.assertEqual(actual[budget].keys(), expected.keys())
                for key, tensor in expected.items():
                    torch.testing.assert_close(actual[budget][key], tensor, rtol=0, atol=0)


class IsolationTests(unittest.TestCase):
    def test_refuses_opposite_role_before_opening_any_rows(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "external_calibration_bundle.json").touch()
            guard_role(root, "calibration")
            (root / "score.csv").touch()
            with self.assertRaises(ValueError):
                guard_role(root, "calibration")


class ContrastTests(unittest.TestCase):
    def test_short_minus_long_uses_matching_initializations_and_draws(self):
        vectors = {"source_only": np.array([0.5, 0.6])}
        for seed, extra in ((101, 0.0), (202, 0.1)):
            for budget, reset, gain in ((3, 0.2, 0.3), (12, 0.4, 0.1)):
                vectors[arm_name(seed, "reset", budget)] = np.array([reset, reset + extra])
                vectors[arm_name(seed, "retain", budget)] = np.array([reset + gain, reset + extra + gain])
        effects = contrasts_for(vectors, (101, 202), (3, 12))
        np.testing.assert_allclose(effects["retain_minus_reset_3"], np.full((2, 2), 0.3))
        np.testing.assert_allclose(effects["short_minus_long_initialization"], np.full((2, 2), 0.2))
        np.testing.assert_allclose(effects["reset_12_vs_source"], [[-0.1, -0.2], [-0.1, -0.1]])


if __name__ == "__main__":
    unittest.main()

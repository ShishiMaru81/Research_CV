from pathlib import Path
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "development_blend"))

from dev_ema import calibrate, verify_initialization_pair


class CalibrationTests(unittest.TestCase):
    def make_model(self):
        model = nn.Sequential(nn.BatchNorm1d(1), nn.BatchNorm1d(1), nn.Dropout()).requires_grad_(False)
        model[0].running_mean.fill_(4.0)
        model[0].running_var.fill_(9.0)
        model[0].num_batches_tracked.fill_(7)
        return model.eval()

    def test_reset_and_source_initialization_on_the_same_batch(self):
        x = torch.tensor([[1.0], [3.0]])
        for initialization, mean, variance, count in (("reset", 0.2, 1.1, 1), ("retain", 3.8, 8.3, 8)):
            with self.subTest(initialization=initialization):
                model = self.make_model()
                self.assertEqual(calibrate(model, [x], ("0",), initialization), (1, 2))
                torch.testing.assert_close(model[0].running_mean, torch.tensor([mean]))
                torch.testing.assert_close(model[0].running_var, torch.tensor([variance]))
                self.assertEqual(model[0].num_batches_tracked.item(), count)
                self.assertEqual(model[1].num_batches_tracked.item(), 0)
                self.assertFalse(any(layer.training for layer in model.modules()))

    def test_updates_all_selected_layers_and_recovers_evaluation_mode(self):
        model = self.make_model()
        x = torch.tensor([[1.0], [3.0]])
        self.assertEqual(calibrate(model, [x, x], ("0", "1"), "retain"), (2, 4))
        self.assertEqual(model[0].num_batches_tracked.item(), 9)
        self.assertEqual(model[1].num_batches_tracked.item(), 2)
        self.assertFalse(any(layer.training for layer in model.modules()))

    def test_rejects_empty_calibration(self):
        model = self.make_model()
        with self.assertRaises(ValueError):
            calibrate(model, [], ("0",), "retain")
        self.assertFalse(any(layer.training for layer in model.modules()))


class RecurrenceTests(unittest.TestCase):
    def test_verification_detects_changes_to_the_batch_trajectory(self):
        def state(mean, variance, count):
            return {"0.running_mean": torch.tensor([mean]), "0.running_var": torch.tensor([variance]),
                    "0.num_batches_tracked": torch.tensor(count)}

        anchor, reset, retain = state(4.0, 9.0, 7), state(0.2, 1.1, 1), state(3.8, 8.3, 8)
        evaluated = verify_initialization_pair(anchor, reset, retain, ("0",), 1, 0.1)
        self.assertAlmostEqual(evaluated["initial_fraction"], 0.9)
        with self.assertRaises(AssertionError):
            verify_initialization_pair(anchor, reset, state(4.8, 8.3, 8), ("0",), 1, 0.1)


if __name__ == "__main__":
    unittest.main()

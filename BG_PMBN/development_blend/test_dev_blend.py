import tempfile
import unittest
import json
from pathlib import Path

import torch

from dev_blend import blend_first_bn, find_fit_bundle, logged_attempt, passes_oracle_screen


class BlendTests(unittest.TestCase):
    def setUp(self):
        self.source = {
            "bn1.running_mean": torch.tensor([0.0]),
            "bn1.running_var": torch.tensor([1.0]),
            "bn1.num_batches_tracked": torch.tensor(30),
        }
        self.target = torch.tensor([4.0], dtype=torch.float64), torch.tensor([9.0], dtype=torch.float64)

    def test_variance_includes_dispersion_between_source_and_target_means(self):
        result = blend_first_bn(self.source, self.target, 0.25)
        self.assertEqual(set(result), {"bn1.running_mean", "bn1.running_var"})
        torch.testing.assert_close(result["bn1.running_mean"], torch.tensor([1.0]))
        torch.testing.assert_close(result["bn1.running_var"], torch.tensor([6.0]))
        torch.testing.assert_close(self.source["bn1.running_var"], torch.tensor([1.0]))

    def test_full_and_zero_blend_preserve_declared_endpoints(self):
        for alpha, mean, var in [(0, 0.0, 1.0), (1, 4.0, 9.0)]:
            with self.subTest(alpha=alpha):
                result = blend_first_bn(self.source, self.target, alpha)
                torch.testing.assert_close(result["bn1.running_mean"], torch.tensor([mean]), rtol=0, atol=0)
                torch.testing.assert_close(result["bn1.running_var"], torch.tensor([var]), rtol=0, atol=0)

    def test_rejects_extrapolation(self):
        with self.assertRaises(ValueError):
            blend_first_bn(self.source, self.target, 1.1)

    def test_full_replacement_returns_target_even_for_distant_means(self):
        self.source["bn1.running_mean"] = torch.tensor([1e20])
        result = blend_first_bn(self.source, self.target, 1.0)
        torch.testing.assert_close(result["bn1.running_mean"], torch.tensor([4.0]), rtol=0, atol=0)


class FitMountTests(unittest.TestCase):
    def test_score_cohort_cannot_be_mounted_with_fit(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            fit = root / "fit"
            fit.mkdir()
            (fit / "pilot_fit_bundle.json").touch()
            self.assertEqual(find_fit_bundle(root), fit)
            (root / "pilot_score_bundle.json").touch()
            with self.assertRaises(ValueError):
                find_fit_bundle(root)


class OracleScreenTests(unittest.TestCase):
    def test_requires_a_consistent_oracle_gain_and_source_improvement(self):
        source = 0.5
        self.assertTrue(passes_oracle_screen([0.53, 0.54, 0.55], [0.5, 0.51, 0.52], source, 0.02))
        self.assertFalse(passes_oracle_screen([0.57, 0.54, 0.51], [0.5, 0.51, 0.52], source, 0.02))
        self.assertFalse(passes_oracle_screen([0.47, 0.48, 0.49], [0.44, 0.45, 0.46], source, 0.02))
        self.assertFalse(passes_oracle_screen([0.51, 0.52, 0.53], [0.5, 0.51, 0.52], source, 0.02))


class AttemptLogTests(unittest.TestCase):
    def test_failed_calibration_records_the_draw_before_raising(self):
        with tempfile.TemporaryDirectory() as workspace:
            path = Path(workspace) / "attempts.jsonl"
            with self.assertRaisesRegex(RuntimeError, "image failed"):
                with logged_attempt(path, "calibration", "202"):
                    raise RuntimeError("image failed")
            row = json.loads(path.read_text())
            self.assertEqual((row["stage"], row["id"], row["status"]), ("calibration", "202", "failed"))
            self.assertIn("image failed", row["error"])


if __name__ == "__main__":
    unittest.main()

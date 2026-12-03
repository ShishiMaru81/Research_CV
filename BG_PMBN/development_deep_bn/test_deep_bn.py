from pathlib import Path
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "development_blend"))

from deep_bn import blend_layer, input_moments


class MomentTests(unittest.TestCase):
    def test_reads_pre_bn_values_without_updating_running_statistics(self):
        layer = nn.BatchNorm2d(1)
        layer.running_mean.fill_(4)
        model = nn.Sequential(layer).eval()
        values = torch.tensor([[[[1., 3.]]], [[[2., 4.]]]])
        before = layer.running_mean.clone()
        mean, second = input_moments(model, "0", [values[:1], values[1:]])
        torch.testing.assert_close(mean, torch.tensor([[2.], [3.]], dtype=torch.float64))
        torch.testing.assert_close(second, torch.tensor([[5.], [10.]], dtype=torch.float64))
        self.assertTrue(torch.equal(layer.running_mean, before))
        self.assertEqual(layer.num_batches_tracked.item(), 0)

    def test_blend_targets_one_layer_and_includes_between_means_variance(self):
        layer = "layer3.0.bn1"
        source = {f"{layer}.running_mean": torch.tensor([1.]), f"{layer}.running_var": torch.tensor([4.])}
        target = torch.tensor([5.], dtype=torch.float64), torch.tensor([9.], dtype=torch.float64)
        patch = blend_layer(source, layer, target, 0.25)
        self.assertEqual(patch.keys(), source.keys())
        torch.testing.assert_close(patch[f"{layer}.running_mean"], torch.tensor([2.]))
        torch.testing.assert_close(patch[f"{layer}.running_var"], torch.tensor([8.25]))


if __name__ == "__main__":
    unittest.main()

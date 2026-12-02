import unittest
from collections import Counter

import numpy as np
import torch
from torch import nn

import curate
import pilot


class DataTests(unittest.TestCase):
    def test_candidate_components_quarantine_transitive_split_and_source_overlaps(self):
        rows = [
            dict(id="a", dataset="brri_rice_disease_pest", split="train", label="healthy",
                 byte_sha="source", pixel_sha="same", hashes=[0], capture=""),
            dict(id="b", dataset="riceleafbd", split="val", label="tungro",
                 byte_sha="reencoded", pixel_sha="same", hashes=[15], capture=""),
            dict(id="c", dataset="riceleafbd", split="test", label="healthy",
                 byte_sha="near", pixel_sha="near", hashes=[255], capture=""),
            dict(id="d", dataset="riceleafbd", split="test", label="tungro",
                 byte_sha="new", pixel_sha="new", hashes=[(1 << 64) - 1], capture=""),
        ]

        curate.mark_groups(rows)

        self.assertEqual(len({row["group"] for row in rows[:3]}), 1)
        self.assertTrue(all(row["quarantine"] for row in rows[:3]))
        self.assertEqual(curate.pilot_role(rows[2]), "")
        self.assertEqual(curate.pilot_role(rows[3]), "test")

    def test_split_validator_rejects_a_group_shared_by_adaptation_and_test(self):
        entries = [
            dict(id="opaque-a", group="shared", role="adapt"),
            dict(id="opaque-b", group="shared", role="test"),
        ]
        with self.assertRaisesRegex(ValueError, "Group overlap"):
            curate.check_roles(entries)

    def test_panels_have_fixed_size_shared_rankings_and_stable_labels(self):
        labels = {str(i): i % 2 for i in range(300)}
        panels = curate.make_panels(labels, seeds=[101, 202], size=96,
                                    priors={"matched": 0.716, "shifted": 0.322})
        for level, n_healthy in (("matched", 69), ("shifted", 31)):
            ids = panels["101"][level]
            self.assertEqual(len(set(ids)), 96)
            self.assertEqual(Counter(labels[i] for i in ids), {0: n_healthy, 1: 96 - n_healthy})
        matched, shifted = (panels["101"][prior] for prior in ("matched", "shifted"))
        self.assertEqual(len(set(matched) & set(shifted)), 58)
        self.assertNotEqual(panels["101"], panels["202"])

    def test_backgrounds_retain_the_same_foreground_and_sham_is_identical(self):
        rgb = np.full((11, 11, 3), [30, 70, 20], dtype=np.uint8)
        mask = np.zeros((11, 11), dtype=bool)
        mask[3:8, 3:8] = True
        field = np.full_like(rgb, [100, 70, 30])
        views = curate.composite_views(rgb, mask, field)
        np.testing.assert_array_equal(views["sham"], rgb)
        for name in ("white", "field"):
            np.testing.assert_array_equal(views[name][mask], rgb[mask])
        np.testing.assert_array_equal(views["field"][0, 0], field[0, 0])
        np.testing.assert_array_equal(views["white"][0, 0], [245, 245, 245])


class MomentTests(unittest.TestCase):
    def test_class_mixture_variance_includes_between_class_dispersion(self):
        first = torch.tensor([[0.0], [2.0], [10.0], [10.0]])
        second = torch.tensor([[0.0], [4.0], [100.0], [100.0]])
        mean, var = pilot.pooled_moments(first, second, [0, 0, 1, 1], [0.75, 0.25])
        self.assertAlmostEqual(mean.item(), 3.25)
        self.assertAlmostEqual(var.item(), 15.9375)

    def test_pooled_marginal_moments_are_order_independent_and_use_every_image(self):
        first = torch.tensor([[2.0], [1.0], [3.0]])
        second = torch.tensor([[4.0], [1.0], [9.0]])
        mean, var = pilot.pooled_moments(first, second)
        a, b = pilot.pooled_moments(first[[2, 0, 1]], second[[2, 0, 1]])
        self.assertAlmostEqual(mean.item(), 2.0)
        self.assertAlmostEqual(var.item(), 2 / 3)
        torch.testing.assert_close(mean, a)
        torch.testing.assert_close(var, b)

    def test_oracle_requires_all_registered_classes(self):
        x = torch.ones(3, 1)
        with self.assertRaisesRegex(ValueError, "empty class"):
            pilot.pooled_moments(x, x, [0, 0, 0], [0.5, 0.5])

    def test_ema_updates_only_selected_bn_buffers_and_restores_eval_mode(self):
        model = nn.Sequential(nn.BatchNorm2d(1), nn.Dropout(), nn.BatchNorm2d(1)).eval()
        original = {k: v.clone() for k, v in model.state_dict().items()}
        pilot.forward_ema(model, [torch.ones(2, 1, 2, 2) * 6.0], ["0"])
        self.assertAlmostEqual(model[0].running_mean.item(), 0.6)
        for key, value in model.state_dict().items():
            if key not in {"0.running_mean", "0.running_var", "0.num_batches_tracked"}:
                torch.testing.assert_close(value, original[key])
        self.assertFalse(any(module.training for module in model.modules()))

    def test_each_prior_panel_sees_identical_field_donor_counts(self):
        panels = {"matched": ["a", "b", "c", "d"], "shifted": ["c", "d", "e", "f"]}
        choices = pilot.assign_donors(panels, ["donor-1", "donor-2", "donor-3"], 101)
        matched = Counter(choices[i] for i in panels["matched"])
        shifted = Counter(choices[i] for i in panels["shifted"])
        self.assertEqual(matched, shifted)
        self.assertEqual(sorted(matched.values()), [1, 1, 2])

    def test_frozen_oracle_patch_requires_both_first_bn_buffers(self):
        reference = {"bn1.running_mean": torch.zeros(1), "bn1.running_var": torch.ones(1),
                     "bn1.num_batches_tracked": torch.tensor(0)}
        with self.assertRaisesRegex(ValueError, "BN buffer keys"):
            pilot.validate_patch({"bn1.running_mean": torch.zeros(1)}, reference, "oracle")


if __name__ == "__main__":
    unittest.main()

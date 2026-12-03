import unittest

from curate_paddy import choose_partition, make_draws


POLICY = {
    "classes": ["healthy", "tungro"], "batch_size": 4,
    "score_minimum_per_class": 5, "score_minimum_cultivars": 2,
    "calibration_seeds": [101, 202, 303], "healthy_per_batch": [2, 2],
}


def examples(cultivar, support):
    return [{"cultivar": cultivar, "label": label, "id": f"{cultivar}-{label}-{i}"}
            for label in POLICY["classes"] for i in range(support)]


class PartitionTests(unittest.TestCase):
    def test_whole_cultivar_partition_maximizes_score_after_support_checks(self):
        rows = examples("A", 18) + examples("B", 15) + examples("C", 36)
        fit, score, disjoint = choose_partition(rows, POLICY)
        self.assertTrue(disjoint)
        self.assertEqual({row["cultivar"] for row in fit}, {"B"})
        self.assertEqual({row["cultivar"] for row in score}, {"A", "C"})
        plan = make_draws(fit, POLICY, disjoint)
        chosen = [image for batches in plan.values() for batch in batches for image in batch]
        self.assertEqual(len(chosen), len(set(chosen)))

    def test_reuses_draw_pool_only_after_disjoint_draws_are_infeasible(self):
        rows = examples("A", 7) + examples("B", 6) + examples("C", 10)
        fit, score, disjoint = choose_partition(rows, POLICY)
        self.assertFalse(disjoint)
        self.assertEqual({row["cultivar"] for row in fit}, {"B"})
        draws = make_draws(fit, POLICY, disjoint)
        for batches in draws.values():
            flattened = sum(batches, [])
            self.assertEqual(len(flattened), len(set(flattened)))


if __name__ == "__main__":
    unittest.main()

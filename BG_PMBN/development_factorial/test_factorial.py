from pathlib import Path
import tempfile
import unittest

import numpy as np

from factorial import BACKGROUNDS, METHODS, PRIORS, contrast_vectors, locate_development_input


class ContrastTests(unittest.TestCase):
    def test_initialization_change_uses_paired_cell_order_and_draws(self):
        vectors = {"source_only": np.array([0.4, 0.4])}
        cells = [(background, prior) for background in BACKGROUNDS for prior in PRIORS]
        for seed in (101, 202):
            for method in METHODS:
                for background, prior in cells:
                    vectors[f"{seed}_{background}_{prior}_{method}"] = np.array([0.4, 0.4])

        values = {
            (101, "ema_all_reset"): [0.2, 0.5, 0.2, 0.3],
            (101, "ema_all_retain"): [0.6, 0.5, 0.5, 0.7],
            (202, "ema_all_reset"): [0.4, 0.5, 0.2, 0.3],
            (202, "ema_all_retain"): [0.5, 0.7, 0.5, 0.6],
            (101, "pooled"): [0.3, 0.2, 0.4, 0.2],
            (101, "oracle"): [0.3, 0.2, 0.4, 0.4],
        }
        for (seed, method), scores in values.items():
            for (background, prior), value in zip(cells, scores):
                vectors[f"{seed}_{background}_{prior}_{method}"] = np.array([value, value])
        outcomes = contrast_vectors(vectors, (101, 202))
        np.testing.assert_allclose(outcomes["initialization_change_all"][:, 0], [0.5, -0.1], atol=1e-14)
        np.testing.assert_allclose(outcomes["oracle_interaction_change"][:, 0], [0.2, 0], atol=1e-14)
        self.assertAlmostEqual(outcomes["ema_all_retain_vs_source:field:shifted"][0, 0], 0.3)
        self.assertEqual(len(outcomes), 50)


class InputIsolationTests(unittest.TestCase):
    def test_historical_and_external_score_inputs_are_rejected(self):
        for name in ("score.csv", "external_score.zip"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                fit = root / "fit"
                fit.mkdir()
                (fit / "pilot_fit_bundle.json").write_text("{}", encoding="utf-8")
                self.assertEqual(locate_development_input(root), fit)
                (root / name).touch()
                with self.assertRaisesRegex(ValueError, "held-out"):
                    locate_development_input(root)


if __name__ == "__main__":
    unittest.main()

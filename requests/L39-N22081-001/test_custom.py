"""Synthetic tests only; no evaluation-prompt activations are measured."""
import unittest

import numpy as np

import run_custom as run
from screen_overlap import find_matches


class CustomTests(unittest.TestCase):
    def setUp(self):
        self.old_boot = run.BOOTSTRAP_N
        run.BOOTSTRAP_N = 100
        self.sizes = (20, 18, 11)
        self.acts = np.zeros((sum(self.sizes) + 1, 101))
        self.acts[:20, 0] = 2
        self.acts[-1, 0] = 2
        self.thresholds = np.ones(101)

    def tearDown(self):
        run.BOOTSTRAP_N = self.old_boot

    def evaluate(self, stability_ok=True):
        return run.evaluate(self.acts, self.thresholds, np.random.default_rng(42),
                            list(range(101)), self.sizes, stability_ok)

    def test_success_and_dynamic_cutoffs(self):
        self.acts[16:20, 0] = 1  # equal to q99 is not above; 16/20 passes
        result = self.evaluate()
        self.assertEqual(result["outcome"], "confirmed")
        self.assertEqual(result["summary"]["positive_total"], 20)
        self.acts[15, 0] = 1
        self.assertEqual(self.evaluate()["outcome"], "refuted")

    def test_failed_sanity_and_stability_are_inconclusive(self):
        self.assertEqual(self.evaluate(False)["outcome"], "inconclusive")
        self.acts[-1, 0] = 1
        self.assertEqual(self.evaluate()["outcome"], "inconclusive")

    def test_ties_and_worst_group(self):
        self.assertEqual(run.auroc_by_neuron(np.array([[1.]]), np.array([[1.]]))[0], 0.5)
        self.assertEqual(run.specificity_scores(np.array([[1.]]), np.array([[0.]]),
                                               np.array([[2.]]))[0], 0)

    def test_minimum_group_size(self):
        with self.assertRaises(ValueError):
            run.evaluate(np.zeros((40, 101)), self.thresholds,
                         np.random.default_rng(0), list(range(101)), (9, 15, 15))

    def test_exact_complete_prefix_only(self):
        contexts = [(0, [4, 5, 6, 7]), (1, [3, 5, 6]), (2, [5, 6, 8])]
        self.assertEqual(find_matches([5, 6], contexts), [1])
        self.assertEqual(find_matches([4, 5, 6, 7], contexts), [0])
        self.assertEqual(find_matches([9, 5, 6], contexts), [])

    def test_stability_drift_and_classification_flips(self):
        original = np.array([[0.5, 0.99]])
        self.assertTrue(run.stability_check(original, np.array([[0.54, 0.98]]), np.ones(2))["passed"])
        self.assertFalse(run.stability_check(original, np.array([[0.56, 0.98]]), np.ones(2))["passed"])
        result = run.stability_check(original, np.array([[0.5, 1.01]]), np.ones(2))
        self.assertFalse(result["passed"])
        self.assertEqual(result["q99_classification_flips"], 1)


if __name__ == "__main__":
    unittest.main()

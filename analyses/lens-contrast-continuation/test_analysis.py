"""Checks the helpers in analyze.py and that the saved results.json agrees with the rules in its README."""
import json
import unittest
from pathlib import Path

import numpy as np

from analyze import NEURONS, control_rate, followers, in_top, raised_ranks, spearman, verdict


class HelperTests(unittest.TestCase):
    def test_raised_order_by_pole(self):
        lens = np.array([0.5, -2.0, 3.0, 0.5])
        np.testing.assert_array_equal(raised_ranks(lens, "+"), [2, 4, 1, 3])  # tie broken by token id
        np.testing.assert_array_equal(raised_ranks(lens, "-"), [2, 1, 4, 3])

    def test_followers_at_end(self):
        self.assertEqual(followers([1, 2, 3, 4], 1), (3, 4))
        self.assertEqual(followers([1, 2, 3], 1), (3, None))
        self.assertEqual(followers([1, 2], 1), (None, None))

    def test_in_top(self):
        rank = np.array([1, 11, 10])
        self.assertTrue(in_top(rank, 0, 10))
        self.assertFalse(in_top(rank, 1, 10))
        self.assertTrue(in_top(rank, 2, 10))
        self.assertFalse(in_top(rank, None, 10))

    def test_control_rate(self):
        tails = [[1, 2], [2, 3], [4, 5]]
        self.assertAlmostEqual(control_rate([2], tails), 2 / 3)
        self.assertAlmostEqual(control_rate([2, 9], tails), 1 / 3)
        self.assertIsNone(control_rate([None], tails))

    def test_verdict_margins(self):
        self.assertEqual(verdict(0.5, 0.4, 0.5, 0.25), (True, True))
        self.assertEqual(verdict(0.49, 0.4, 0.5, 0.3), (False, False))
        self.assertEqual(verdict(None, 0.0, 1.0, 0.0), (False, True))

    def test_spearman(self):
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertIsNone(spearman([1, 1, 1], [1, 2, 3]))


class SavedResultTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf-8"))

    def test_neurons_and_counts(self):
        self.assertEqual(list(self.data["neurons"]), NEURONS)
        for nid, v in self.data["neurons"].items():
            self.assertEqual(len(v["rows"]), v["n_pairs"], nid)
            self.assertEqual(v["outcome"], "confirmed", nid)

    def test_rates_recomputed_from_rows(self):
        for nid, v in self.data["neurons"].items():
            rows = v["rows"]
            n = len(rows)
            self.assertAlmostEqual(v["high_t1_top10"], sum(r["high"]["t1_rank"] <= 10 for r in rows) / n, msg=nid)
            self.assertAlmostEqual(v["low_t1_top10"], sum(r["low"]["t1_rank"] <= 10 for r in rows) / n, msg=nid)
            def near(p):
                return any(x is not None and x <= 10 for x in (p["t1_rank"], p["t2_rank"]))
            any_hi = sum(near(r["high"]) for r in rows) / n
            any_lo = sum(near(r["low"]) for r in rows) / n
            self.assertAlmostEqual(v["high_any_top10"], any_hi, msg=nid)
            self.assertAlmostEqual(v["low_any_top10"], any_lo, msg=nid)
            self.assertEqual(v["pairs_same_t1"], sum(r["high"]["t1_id"] == r["low"]["t1_id"] for r in rows), nid)
            aligned, discrim = verdict(v["high_t1_top10"], v["control_high_t1_top10"], any_hi, any_lo)
            self.assertEqual((v["aligned"], v["discriminating"]), (aligned, discrim), nid)

    def test_readme_groups(self):
        got = {nid: (v["aligned"], v["discriminating"]) for nid, v in self.data["neurons"].items()}
        self.assertEqual([n for n, g in got.items() if g == (True, True)], ["L38-N24400", "L42-N8668", "L43-N22771"])
        self.assertEqual([n for n, g in got.items() if g == (True, False)], [])
        self.assertEqual([n for n, g in got.items() if g == (False, True)], [])
        self.assertEqual([n for n, g in got.items() if g == (False, False)], ["L49-N23999"])


if __name__ == "__main__":
    unittest.main()

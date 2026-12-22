import unittest

import numpy as np

from roofshift.effort import (
    OUT, OVERHEADS, REFERENCE_VERTICES, TRIALS, UNITS, completed, observed, queues, read, vertices,
)
from roofshift.data import Patch


class EffortTests(unittest.TestCase):
    def test_charge_each_vertex_once_and_include_holes(self):
        outside = [0, 0, 4, 0, 4, 4, 0, 4, 0, 0]
        hole = [1, 1, 3, 1, 2, 2]
        self.assertEqual(vertices([outside, hole]), 7)
        with self.assertRaises(ValueError):
            vertices([[1, 1, 2]])

    def test_reject_test_data_before_loading_polygons(self):
        with self.assertRaisesRegex(ValueError, "Test patches"):
            observed([Patch("test", "val", "t", 1, "x")])

    def test_stop_at_first_incomplete_patch_even_if_later_ones_fit(self):
        order = np.array([1, 0, 2])
        prices = np.array([100, 5, 1])
        for cap, expect, spent in [(4, [], 0), (5, [1], 5), (10, [1], 5),
                                   (105, [1, 0], 105), (106, [1, 0, 2], 106)]:
            picks, total = completed(order, prices, cap)
            self.assertEqual(picks.tolist(), expect)
            self.assertEqual(total, spent)

    def test_ratio_uses_estimated_price_and_a_fixed_overhead(self):
        estimated = np.array([120., 20., 200.])
        ambiguity = np.array([.8, .2, .5])
        low = list(queues(ambiguity, estimated, 0))
        high = list(queues(ambiguity, estimated, 300))
        self.assertEqual(low[2][2][0], 1)
        self.assertEqual(high[2][2][0], 0)
        np.testing.assert_array_equal(low[0][2], high[0][2])
        np.testing.assert_array_equal(low[1][2], high[1][2])

    def test_report_matches_billed_prefixes_and_test_pixels(self):
        patches = read(OUT / "patches.csv")
        runs = read(OUT / "metrics.csv")
        for target in ("vienna", "austin"):
            pool = [p for p in patches if p["target"] == target]
            self.assertEqual(len(set(p["name"] for p in pool)), 87)
            truth = np.array([int(p["vertices"]) for p in pool])
            predicted = np.array([float(p["estimate"]) for p in pool])
            u = np.array([float(p["ambiguity"]) for p in pool])
            positives = set()
            remaining = {(h, n, p, s): order for h in OVERHEADS for n in UNITS
                         for p, s, order in queues(u, predicted, h)}
            for record in (r for r in runs if r["target"] == target):
                h, n, cap = (int(record[k]) for k in ("overhead", "units", "cap"))
                self.assertEqual(cap, n * (h + REFERENCE_VERTICES))
                order = remaining.pop((h, n, record["policy"], int(record["seed"])))
                done, spent = completed(order, truth + h, cap)
                self.assertEqual((len(done), spent),
                                 (int(record["labels"]), int(record["completed_cost"])))
                tp, fp, fn = (int(record[k]) for k in ("tp", "fp", "fn"))
                positives.add(tp + fn)
                self.assertAlmostEqual(float(record["iou"]), tp / (tp + fp + fn))
            self.assertFalse(remaining)
            self.assertEqual(len(positives), 1)
            self.assertEqual(sum(r["target"] == target and r["policy"] == "random" for r in runs),
                             TRIALS * len(UNITS))

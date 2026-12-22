import csv
import unittest
from unittest.mock import patch
from pathlib import Path

from roofshift.explore import scenarios, study, summarize


class ExplorerTests(unittest.TestCase):
    def test_pools_counts_before_averaging_runs(self):
        def row(seed, tp, fp, fn):
            return dict(policy="random", seed=seed, tp=tp, fp=fp, fn=fn)

        rows = [row(0, 3, 0, 0), row(0, 0, 1, 0), row(1, 0, 0, 1), row(1, 0, 0, 1)]
        stats = summarize(rows)["random"]
        self.assertAlmostEqual(stats["iou"], 37.5)
        self.assertEqual(stats["n"], 2)

    def test_recomputes_all_tile_exclusions(self):
        with Path("reports/tiles.csv").open(newline="") as stream:
            results = scenarios(list(csv.DictReader(stream)))
        self.assertEqual(sorted(results), [4, 12, 24])
        for budget in results.values():
            self.assertEqual(len(budget["pooled"]), 8)
            for summary in budget["pooled"].values():
                self.assertEqual(summary["random"]["n"], 30)
        pooled = results[24]["pooled"]
        for key, expected in (("none", 1.61), ("vienna5.tif", 0.64)):
            stats = pooled[key]
            self.assertAlmostEqual(stats["spread"]["iou"] - stats["random"]["iou"], expected, places=2)

    def test_rounds_have_matched_geography_and_start_together(self):
        for root, gain, shared in (("reports", 2.34, 16), ("reports/reverse", .38, 22)):
            results = study(Path(root))
            for direction in ("uncertainty", "spread"):
                self.assertEqual(results[4]["shared"][direction], 4)
                for stats in results[4]["tiles"].values():
                    self.assertEqual(stats[direction], stats[direction + "_active"])
            self.assertEqual(results[24]["shared"]["uncertainty"], shared)
            scores = results[24]["pooled"]["none"]
            self.assertAlmostEqual(scores["uncertainty_active"]["iou"] -
                                   scores["uncertainty"]["iou"], gain, places=2)
            for summary in results[24]["pooled"].values():
                self.assertGreater(summary["uncertainty_active"]["iou"], summary["uncertainty"]["iou"])

    def test_refuses_missing_or_duplicated_active_tiles(self):
        fixed = [dict(policy="spread", seed="0", budget="4", tile="vienna2.tif")]
        active = dict(fixed[0], policy="spread_active")
        for broken in ([], [active, active]):
            with patch("roofshift.explore.read", side_effect=[fixed, broken, []]):
                with self.assertRaisesRegex(ValueError, "same tiles"):
                    study(Path("reports"))

import csv
import unittest
from pathlib import Path

from roofshift.explore import scenarios, summarize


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

import unittest

from roofshift.active import read
from roofshift.experiment import BUDGETS, REPORTS
from roofshift.sensitivity import SEEDS, paired_rows


class SeedSensitivityTests(unittest.TestCase):
    def test_incomplete_queues_cannot_enter_the_summary(self):
        rows = [dict(policy=p, budget=4) for p in ("uncertainty", "uncertainty_active")]
        with self.assertRaisesRegex(ValueError, "Missing picks"):
            list(paired_rows(17, [], rows))

    def test_paired_counts_share_test_masks_and_first_batch(self):
        for root in (REPORTS, REPORTS / "reverse"):
            rows = read(root / "active/model_seeds.csv")
            self.assertCountEqual([(int(r["model_seed"]), int(r["budget"])) for r in rows],
                                  [(seed, b) for seed in SEEDS for b in BUDGETS])
            reference = read(root / "metrics.csv") + read(root / "active/metrics.csv")
            expected = {(r["policy"], int(r["budget"])): float(r["iou"]) for r in reference}
            positives = set()
            for row in rows:
                budget, seed = int(row["budget"]), int(row["model_seed"])
                self.assertGreaterEqual(int(row["shared"]), 4)
                self.assertLessEqual(int(row["shared"]), budget)
                for prefix, policy in (("fixed", "uncertainty"), ("adaptive", "uncertainty_active")):
                    tp, fp, fn = (int(row[prefix + "_" + k]) for k in ("tp", "fp", "fn"))
                    positives.add(tp + fn)
                    iou = float(row[prefix + "_iou"])
                    self.assertAlmostEqual(iou, tp / (tp + fp + fn))
                    if seed == 17:
                        self.assertEqual(iou, expected[policy, budget])
                delta = 100 * (float(row["adaptive_iou"]) - float(row["fixed_iou"]))
                self.assertAlmostEqual(float(row["change_pp"]), delta)
                if int(row["shared"]) == budget:
                    self.assertEqual(delta, 0)
            self.assertEqual(len(positives), 1)

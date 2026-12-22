import unittest
from unittest.mock import patch

import numpy as np

from roofshift.active import BATCH, POLICIES, acquire, campaign, read
from roofshift.data import Patch
from roofshift.experiment import BUDGETS, REPORTS
from roofshift.selection import spread


class CampaignTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.initial = rng.random(28)
        self.descriptors = rng.normal(size=(28, 10))

    def test_only_committed_batches_can_affect_future_scores(self):
        seen, rescored = set(), []

        def update(batch):
            self.assertTrue(seen.isdisjoint(batch))
            self.assertEqual(len(batch), BATCH)
            seen.update(batch)
            return len(seen)

        def rescore(model, remaining):
            self.assertEqual(model, len(seen))
            self.assertSetEqual(set(remaining), set(range(28)) - seen)
            rescored.append(model)
            # Reverse the priority after the first batch.
            return 1 - self.initial[remaining]

        rows, models = campaign("uncertainty", self.descriptors, self.initial, update, rescore)
        order = [row["index"] for row in rows]
        expected = np.argsort(-self.initial)
        self.assertEqual(order[:4], expected[:4].tolist())
        self.assertEqual(order[4:8], expected[::-1][:4].tolist())
        self.assertEqual(rescored, [4, 8, 12, 16, 20])
        self.assertEqual(models, {4: 4, 12: 12, 24: 24})

    def test_constant_scores_keep_all_previous_diversity_centers(self):
        for policy in POLICIES:
            order = (spread(self.descriptors, self.initial) if policy == "spread"
                     else np.argsort(-self.initial))
            decisions, _ = campaign(policy, self.descriptors, self.initial, lambda _: None,
                                    lambda _, ids: self.initial[ids])
            self.assertEqual([r["index"] for r in decisions], order[:24].tolist())

    def test_reject_duplicate_before_label_request(self):
        with patch("roofshift.active.choose", return_value=np.array([0, 0, 2, 3])):
            with self.assertRaisesRegex(ValueError, "unseen"):
                campaign("spread", self.descriptors, self.initial, lambda _: self.fail())

    def test_masks_are_requested_only_for_each_new_batch(self):
        patches = [Patch("pool", "train", "t", i, str(i)) for i in range(28)]
        patches.append(Patch("source", "train", "s", 28, "28"))
        pixels = np.arange(29)[:, None]
        images = np.broadcast_to(np.arange(29)[:, None, None, None], (29, 1, 1, 13))
        calls = []

        def reveal(batch):
            ids = [p.image_id for p in batch]
            calls.append(ids)
            return np.array(ids)[:, None, None]

        def train(x, y, sampled, indices, *, model_seed):
            self.assertEqual(model_seed, 123)
            # The source follows the pool, as in the actual reverse direction.
            np.testing.assert_array_equal(x[:, 0, 0, 0], y.ravel())
            np.testing.assert_array_equal(sampled.ravel(), y.ravel())
            np.testing.assert_array_equal(indices, np.arange(len(y)))
            return len(y)

        with (patch("roofshift.active.features", return_value=images),
              patch("roofshift.active.masks", side_effect=reveal),
              patch("roofshift.active.fit", side_effect=train),
              patch("roofshift.active.predict", side_effect=lambda n, x: x[..., 0] / (30 + n)),
              patch("builtins.print")):
            log, models = acquire(patches, pixels, model_seed=123)
        self.assertEqual(calls[0], [28])
        self.assertEqual(len(calls), 1 + 4 * 6)
        for i, batch in enumerate(calls[1:]):
            self.assertEqual(batch, [int(r["name"]) for r in log[i*4:i*4+4]])
        for (_, budget), n_labels in models.items():
            self.assertEqual(n_labels, 1 + budget)

    def test_held_out_images_are_rejected_before_feature_extraction(self):
        test = Patch("test", "val", "tile", 1, "test.tif")
        with self.assertRaisesRegex(ValueError, "Held-out"):
            acquire([test], None)


class ActiveReportTests(unittest.TestCase):
    def test_paths_retain_split_budgets_and_shared_first_batch(self):
        for base in (REPORTS, REPORTS / "reverse"):
            pool = {r["name"] for r in read(base / "patches.csv") if r["role"] == "pool"}
            orders = read(base / "orders.csv")
            decisions = read(base / "active/decisions.csv")
            for policy in POLICIES:
                fixed = [r["name"] for r in orders if r["policy"] == policy]
                rows = [r for r in decisions if r["policy"] == policy + "_active"]
                chosen = [r["name"] for r in rows]
                self.assertEqual(len(chosen), 24)
                self.assertEqual(len(set(chosen)), 24)
                self.assertTrue(set(chosen) <= pool)
                self.assertEqual(chosen[:4], fixed[:4])
                for i, row in enumerate(rows):
                    self.assertEqual(int(row["rank"]), i + 1)
                    self.assertEqual(int(row["round"]), i // 4 + 1)
                    self.assertEqual(int(row["fixed_rank"]), fixed.index(row["name"]) + 1)

    def test_same_test_pixels_and_exact_first_checkpoint(self):
        for base in (REPORTS, REPORTS / "reverse"):
            fixed = read(base / "tiles.csv")
            totals = read(base / "active/metrics.csv")
            tiles = read(base / "active/tiles.csv")
            self.assertCountEqual([(r["policy"], int(r["budget"])) for r in totals],
                                  [(p + "_active", b) for p in POLICIES for b in BUDGETS])
            for row in totals:
                policy, b = row["policy"], row["budget"]
                reference = {r["tile"]: r for r in fixed if r["policy"] + "_active" == policy
                             and r["budget"] == b}
                rows = [r for r in tiles if r["policy"] == policy and r["budget"] == b]
                self.assertCountEqual([r["tile"] for r in rows], list(reference))
                for r in rows:
                    ref = reference[r["tile"]]
                    self.assertEqual(int(r["tp"]) + int(r["fn"]), int(ref["tp"]) + int(ref["fn"]))
                    if int(b) == BATCH:
                        self.assertEqual(r, {**ref, "policy": policy})
                for k in ("tp", "fp", "fn"):
                    self.assertEqual(int(row[k]), sum(int(r[k]) for r in rows))
                for r in rows + [row]:
                    union = sum(int(r[k]) for k in ("tp", "fp", "fn"))
                    self.assertAlmostEqual(float(r["iou"]), int(r["tp"]) / union)

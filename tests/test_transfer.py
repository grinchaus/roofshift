"""Check geographic separation, acquisition timing and the published transfer results."""

import unittest
from collections import Counter, defaultdict
from unittest.mock import patch

import numpy as np

from roofshift.active import read
from roofshift.data import Patch
from roofshift.experiment import BUDGETS, REPORTS
from roofshift.transfer import ACTIVE, FIXED, OUT, SEEDS, train_models
from roofshift.transfer_data import TARGETS


class TransferTests(unittest.TestCase):
    def test_only_selected_labels_enter_active_refits(self):
        pool = [Patch("pool", "train", "t", i, str(i)) for i in range(1, 41)]
        x = np.arange(41)[:, None, None, None]
        loaded, fits = [], []

        def reveal(items):
            ids = [p.image_id for p in items]
            loaded.append(ids)
            return np.array(ids)[:, None, None]

        def refit(features, y, pixels, indices, *, model_seed):
            self.assertEqual(model_seed, 17)
            np.testing.assert_array_equal(features.ravel(), y.ravel())
            np.testing.assert_array_equal(pixels.ravel(), y.ravel())
            np.testing.assert_array_equal(indices, np.arange(len(y)))
            fits.append(y.ravel().tolist())
            return len(y)

        with (patch("roofshift.transfer.features", return_value=x[1:]),
              patch("roofshift.transfer.masks", side_effect=reveal),
              patch("roofshift.transfer.fit", side_effect=refit),
              patch("roofshift.transfer.predict", side_effect=lambda n, images: images[..., 0] / (41 + n))):
            models, orders = train_models(pool, 1, x[:1], x[:1, ..., 0], np.arange(41)[:, None])
        active = [int(r["name"]) for r in orders if r["policy"] == ACTIVE]
        for i in range(6):
            self.assertEqual(loaded[i], active[4*i:4*i+4])
            self.assertEqual(fits[i], [0] + sorted(active[:4*i+4]))
        for (policy, _, budget), n in models.items():
            self.assertEqual(n, budget + 1, policy)

    def test_reject_test_images_before_feature_extraction(self):
        with self.assertRaisesRegex(ValueError, "training-pool"):
            train_models([Patch("test", "val", "t", 1, "test")], None, None, None, None)


class TransferReportTests(unittest.TestCase):
    def test_fixed_source_disjoint_targets_and_equal_sampling(self):
        patches = read(OUT / "patches.csv")
        original = [r["name"] for r in read(REPORTS / "patches.csv") if r["role"] == "source"]
        for target in TARGETS:
            rows = [r for r in patches if r["target"] == target]
            self.assertEqual(len({r["name"] for r in rows}), 187)
            self.assertEqual([r["name"] for r in rows if r["role"] == "source"], original)
            pool = Counter(r["tile"] for r in rows if r["role"] == "pool")
            test = Counter(r["tile"] for r in rows if r["role"] == "test")
            self.assertEqual(sorted(pool.values()), [3] * 29)
            self.assertEqual(sorted(test.values()), [6] * 7)
            self.assertFalse(pool.keys() & test.keys())
            for row in rows:
                city = "austin" if row["role"] == "source" else target
                self.assertTrue(row["name"].startswith(city + "/"))
                self.assertEqual(row["split"], "val" if row["role"] == "test" else "train")

    def test_orders_and_paired_random_seeds(self):
        patches = read(OUT / "patches.csv")
        orders = defaultdict(list)
        for row in read(OUT / "orders.csv"):
            order = orders[row["target"], row["policy"], int(row["seed"])]
            self.assertEqual(int(row["rank"]), len(order) + 1)
            order.append(row["name"])
        for target in TARGETS:
            pool = [r["name"] for r in patches if r["target"] == target and r["role"] == "pool"]
            for policy in (FIXED, ACTIVE):
                names = orders[target, policy, 0]
                self.assertEqual(len(names), 24)
                self.assertEqual(len(set(names) & set(pool)), 24)
            self.assertEqual(orders[target, FIXED, 0][:4], orders[target, ACTIVE, 0][:4])
            for seed in SEEDS:
                ids = np.random.default_rng(seed).permutation(len(pool))[:24]
                self.assertEqual(orders[target, "random", seed], [pool[i] for i in ids])

    def test_pooled_metrics_and_vienna_reproduction(self):
        def key(r):
            return r["target"], r["policy"], r["seed"], r["budget"]

        expected = read(REPORTS / "tiles.csv") + read(REPORTS / "active/tiles.csv")
        by_key = {(r["policy"], r["seed"], r["budget"], r["tile"]): r for r in expected}
        groups = defaultdict(list)
        for row in read(OUT / "tiles.csv"):
            groups[key(row)].append(row)
            if row["target"] == "vienna":
                reference = by_key[row["policy"], row["seed"], row["budget"], row["tile"]]
                self.assertEqual(row, dict(target="vienna", **reference))
        totals = read(OUT / "metrics.csv")
        self.assertEqual(len(totals), len(TARGETS) * (1 + len(BUDGETS) * (2 + len(SEEDS))))
        for row in totals:
            parts = groups[key(row)]
            self.assertEqual(len({r["tile"] for r in parts}), 7)
            for k in ("tp", "fp", "fn"):
                self.assertEqual(int(row[k]), sum(int(r[k]) for r in parts))
            union = sum(int(row[k]) for k in ("tp", "fp", "fn"))
            self.assertAlmostEqual(float(row["iou"]), int(row["tp"]) / union)

    def test_summary_recomputes_paired_differences_and_sample_sd(self):
        rows = read(OUT / "metrics.csv")
        summaries = read(OUT / "summary.csv")
        self.assertEqual(len(summaries), len(TARGETS) * len(BUDGETS))
        for row in summaries:
            target = row["target"]
            selected = [r for r in rows if r["target"] == target and r["budget"] == row["budget"]]
            source, = [float(r["iou"]) for r in rows if r["target"] == target and r["policy"] == "source"]
            fixed, = [float(r["iou"]) for r in selected if r["policy"] == FIXED]
            active, = [float(r["iou"]) for r in selected if r["policy"] == ACTIVE]
            random = [float(r["iou"]) for r in selected if r["policy"] == "random"]
            self.assertEqual(len(random), len(SEEDS))
            if row["budget"] == "4":
                self.assertEqual(fixed, active)
            expected = [source, fixed, active, np.mean(random), np.std(random, ddof=1),
                        active - fixed, active - np.mean(random)]
            names = ["source", "fixed", "active", "random_mean", "random_sd",
                     "delta_fixed", "delta_random"]
            np.testing.assert_allclose([float(row[k]) for k in names], expected, atol=1e-12)

import unittest

import numpy as np
from PIL import Image

from roofshift.data import sample
from roofshift.experiment import counts
from roofshift.features import describe, rasterize
from roofshift.selection import ambiguity, policies, spread


class ExperimentTests(unittest.TestCase):
    def test_patch_choice_ignores_row_order_and_shifted_edges(self):
        rows = [dict(city="vienna", split="train", source_tile="tile1", x0=x, y0=0,
                     image_id=i, file_name=f"{x}.tif")
                for i, x in enumerate([0, 512, 1024, 1536, 4488])]
        chosen = sample(rows)
        self.assertEqual(len(chosen), 3)
        self.assertEqual(chosen, sample(reversed(rows)))
        self.assertNotIn("4488.tif", {p.name for p in chosen})

    def test_mixed_tile_raises(self):
        rows = [dict(city="vienna", split=split, source_tile="same", x0=0, y0=0,
                     image_id=1, file_name="test.tif") for split in ("train", "val")]
        with self.assertRaisesRegex(ValueError, "leakage"):
            sample(rows)

    def test_holes_do_not_erase_nested_buildings(self):
        outer = [1, 1, 14, 1, 14, 14, 1, 14]
        hole = [4, 4, 11, 4, 11, 11, 4, 11]
        shed = [6, 6, 9, 6, 9, 9, 6, 9]
        mask = np.array(rasterize([[shed], [outer, hole]], size=16))
        self.assertEqual(mask[0, 0], 0)
        self.assertEqual(mask[2, 2], 255)
        self.assertEqual(mask[5, 5], 0)
        self.assertEqual(mask[7, 7], 255)

    def test_descriptor_shape_and_texture(self):
        black = Image.new("RGB", (512, 512))
        x = describe(black)
        self.assertEqual(x.shape, (128, 128, 13))
        self.assertFalse(x.any())

    def test_uncertainty_peaks_at_half(self):
        probabilities = np.array([0, .25, .5, .75, 1])[:, None, None]
        np.testing.assert_allclose(ambiguity(probabilities), [0, .5, 1, .5, 0])

    def test_diversity_centroid_and_uncertain_starts(self):
        features = np.array([[0, 1], [1, 1], [1.5, 1]])
        self.assertEqual(spread(features).tolist(), [1, 0, 2])
        self.assertEqual(spread(features, np.array([0, 0, 1]))[0], 2)

    def test_ties_and_repeats_are_reproducible_permutations(self):
        x = np.zeros((6, 2, 2, 13))
        p = np.zeros((6, 2, 2))
        first = list(policies(x, p, 2))
        second = list(policies(x, p, 2))
        for (_, _, a), (_, _, b) in zip(first, second, strict=True):
            np.testing.assert_array_equal(np.sort(a), np.arange(len(x)))
            np.testing.assert_array_equal(a, b)

    def test_iou_counts_foreground_only(self):
        pred = np.array([True, False, True, False])
        truth = np.array([True, True, False, False])
        self.assertEqual(counts(pred, truth), dict(tp=1, fp=1, fn=1, iou=1/3))

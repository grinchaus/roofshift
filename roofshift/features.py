"""Convert RGB imagery and polygon rings to aligned 128 × 128 grids."""

import json
from collections import defaultdict

import numpy as np
from PIL import Image, ImageChops, ImageDraw
from scipy.ndimage import uniform_filter

from .data import ROOT

SIDE = 128


def rasterize(polygons, size=512):
    mask = Image.new("L", (size, size))
    for outer, *holes in polygons:
        # Draw on a fresh canvas; a courtyard may contain another building.
        instance = Image.new("L", mask.size)
        pen = ImageDraw.Draw(instance)
        pen.polygon(outer, fill=255)
        for hole in holes:
            pen.polygon(hole, fill=0)
        mask = ImageChops.lighter(mask, instance)
    return mask


def masks(patches):
    out = np.empty((len(patches), SIDE, SIDE), dtype=bool)
    for split in {p.split for p in patches}:
        wanted = {p.image_id: i for i, p in enumerate(patches) if p.split == split}
        with (ROOT / f"building/{split}.json").open() as stream:
            coco = json.load(stream)
        names = {im["id"]: im["file_name"] for im in coco["images"]}
        by_id = defaultdict(list)
        for ann in coco["annotations"]:
            if ann["image_id"] in wanted:
                by_id[ann["image_id"]].append(ann["segmentation"])
        del coco
        for image_id, i in wanted.items():
            if names[image_id] != patches[i].name:
                raise ValueError(f"Image ID mismatch for {patches[i].name}")
            mask = rasterize(by_id[image_id])
            occupancy = mask.resize((SIDE, SIDE), Image.Resampling.BOX)
            out[i] = np.asarray(occupancy) >= 128
    return out


def describe(image):
    small = image.resize((SIDE, SIDE), Image.Resampling.BOX)
    rgb = np.asarray(small, dtype=np.float32) / 255
    red, green, blue = rgb.transpose(2, 0, 1)
    gray = rgb.mean(axis=-1)
    features = [red, green, blue, 2 * green - red - blue, np.ptp(rgb, axis=-1)]
    for width in (5, 15):
        means = uniform_filter(rgb, size=(width, width, 1))
        variance = uniform_filter(gray**2, width) - means.mean(axis=-1)**2
        features.extend(means.transpose(2, 0, 1))
        features.append(np.sqrt(np.maximum(0, variance)))
    return np.stack(features, axis=-1)


def features(patches):
    out = np.empty((len(patches), SIDE, SIDE, 13), dtype=np.float32)
    for i, patch in enumerate(patches):
        with Image.open(ROOT / patch.path) as image:
            out[i] = describe(image)
    return out

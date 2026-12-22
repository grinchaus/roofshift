"""Replay fixed queues under a polygon-vertex budget instead of a patch count."""

import csv
import json

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor

from .data import ROOT, catalog
from .experiment import REPORTS, counts, fit, pixel_sample, predict, write_csv
from .features import features, masks
from .selection import ambiguity, summaries

OUT = REPORTS / "effort"
OVERHEADS = (0, 100, 300)
REFERENCE_VERTICES = 200
UNITS = (8, 24)
TRIALS = 10


def vertices(rings):
    """Count outer boundary and hole vertices. Do not bill the closing point twice."""
    total = 0
    for ring in rings:
        if len(ring) < 6 or len(ring) % 2:
            raise ValueError("Malformed polygon")
        total += len(ring) // 2 - int(ring[:2] == ring[-2:])
    return total


def observed(patches):
    """Annotation-derived metadata. Use for source training or retrospective billing."""
    if any(p.split != "train" or p.role not in {"source", "pool"} for p in patches):
        raise ValueError("Test patches cannot be priced")
    with (ROOT / "building/train.json").open() as stream:
        coco = json.load(stream)
    names = {im["id"]: im["file_name"] for im in coco["images"]}
    costs = {p.image_id: 0 for p in patches}
    for ann in coco["annotations"]:
        i = ann["image_id"]
        if i in costs:
            costs[i] += vertices(ann["segmentation"])
    if any(names[p.image_id] != p.name or not costs[p.image_id] for p in patches):
        raise ValueError("Missing or mismatched annotation")
    return np.array([costs[p.image_id] for p in patches])


def estimate(source_x, source_vertices, pool_x):
    """The cost model only learns from imagery and already available source labels."""
    model = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=3, random_state=17, n_jobs=1)
    model.fit(summaries(source_x), source_vertices)
    return model.predict(summaries(pool_x))


def queues(uncertainty, estimated, overhead):
    """Only predictions are available here. Every queue is fixed before billing."""
    if (len(uncertainty) != len(estimated) or overhead < 0 or np.any(estimated <= 0)
            or not np.isfinite(uncertainty).all() or not np.isfinite(estimated).all()):
        raise ValueError("Expected finite scores and positive predicted costs")
    ratio = uncertainty / (estimated + overhead)
    yield "uncertainty", 0, np.argsort(-uncertainty, kind="stable")
    yield "cheapest", 0, np.argsort(estimated, kind="stable")
    yield "ratio", 0, np.argsort(-ratio, kind="stable")
    if overhead == 100:
        for seed in range(TRIALS):
            yield "random", seed, np.random.default_rng(seed).permutation(len(estimated))


def completed(order, prices, cap):
    """Stop at the first unfinished patch. No skipping or shopping by realized price."""
    if cap < 0 or np.any(prices <= 0):
        raise ValueError("Invalid budget or patch price")
    spent = np.cumsum(prices[order])
    n = int(np.searchsorted(spent, cap, side="right"))
    return order[:n], int(spent[n-1]) if n else 0


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def run(reverse):
    root = REPORTS / "reverse" if reverse else REPORTS
    target = "austin" if reverse else "vienna"
    patches = catalog(reverse)
    roles = np.array([p.role for p in patches])
    source, pool, test = [np.flatnonzero(roles == r) for r in ("source", "pool", "test")]
    sampled = pixel_sample(len(patches))
    source_patches = [patches[i] for i in source]
    pool_patches = [patches[i] for i in pool]
    sx, sy = features(source_patches), masks(source_patches)
    px = features(pool_patches)
    base = fit(sx, sy, sampled[source], np.arange(len(source)))
    uncertainty = ambiguity(predict(base, px))
    source_vertices = observed(source_patches)
    estimates = estimate(sx, source_vertices, px)
    orders = {h: list(queues(uncertainty, estimates, h)) for h in OVERHEADS}
    reference = [r["name"] for r in read(root / "orders.csv") if r["policy"] == "uncertainty"]
    if [pool_patches[i].name for i in orders[100][0][2]] != reference:
        raise ValueError("The fixed reference order has changed")

    # The candidate masks and their prices become available only after ranking.
    truth = observed(pool_patches)
    by_image = [dict(target=target, name=p.name, ambiguity=float(u), estimate=float(e),
                     vertices=int(v)) for p, u, e, v in zip(pool_patches, uncertainty, estimates, truth)]
    plans = []
    for h, options in orders.items():
        for unit in UNITS:
            cap = (REFERENCE_VERTICES + h) * unit
            for policy, seed, order in options:
                done, spent = completed(order, truth + h, cap)
                info = dict(target=target, overhead=h, units=unit, cap=cap, policy=policy,
                            seed=seed, labels=len(done), completed_cost=spent)
                plans.append((info, done))

    train = np.r_[source, pool]
    x = np.concatenate((sx, px))
    y = np.concatenate((sy, masks(pool_patches)))
    train_order = np.argsort(train)
    x, y = x[train_order], y[train_order]
    pixels = sampled[train[train_order]]
    inverse = np.argsort(train_order)
    del sx, px
    test_patches = [patches[i] for i in test]
    tx, ty = features(test_patches), masks(test_patches)
    baseline = counts(predict(base, tx) >= .5, ty)
    saved = next(r for r in read(root / "metrics.csv") if r["policy"] == "source")
    if any(int(saved[k]) != baseline[k] for k in ("tp", "fp", "fn")):
        raise ValueError("Unexpected source control")

    # Memoization uses the set of training patches. Fit order follows the original catalog.
    cache = {(): baseline}
    metrics = []
    for info, picks in plans:
        key = tuple(sorted(picks))
        if key not in cache:
            indices = inverse[np.r_[np.arange(len(source)), len(source) + picks]]
            model = fit(x, y, pixels, indices)
            cache[key] = counts(predict(model, tx) >= .5, ty)
        metrics.append({**info, **cache[key]})

    check = dict(target=target, pool_size=len(truth), source_median=float(np.median(source_vertices)),
                 mae=float(np.abs(estimates - truth).mean()),
                 constant_mae=float(np.abs(np.median(source_vertices) - truth).mean()),
                 spearman=float(spearmanr(estimates, truth).statistic))
    print(target, check, flush=True)
    return check, by_image, metrics


def main():
    checks, images, rows = [], [], []
    for reverse in (False, True):
        check, pool, metrics = run(reverse)
        checks.append(check)
        images.extend(pool)
        rows.extend(metrics)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, records in (("cost_model", checks), ("patches", images), ("metrics", rows)):
        write_csv(OUT / (name + ".csv"), records)


if __name__ == "__main__":
    main()

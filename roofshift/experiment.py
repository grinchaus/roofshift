"""Compare annotation strategies between Austin and Vienna on a CPU."""

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from .data import catalog
from .features import SIDE, features, masks
from .selection import policies

BUDGETS = (4, 12, 24)
TRIALS = 30
PIXELS = 384
REPORTS = Path("reports")


def pixel_sample(n_patches):
    rng = np.random.default_rng(42)
    return np.stack([rng.choice(SIDE**2, PIXELS, replace=False) for _ in range(n_patches)])


def fit(x, y, sampled, indices, *, model_seed=17):
    chosen = np.sort(indices)
    rows = chosen[:, None]
    pixels = sampled[chosen]
    train_x = x.reshape(len(x), -1, x.shape[-1])[rows, pixels]
    train_y = y.reshape(len(y), -1)[rows, pixels]
    model = ExtraTreesClassifier(
        n_estimators=32, max_depth=15, min_samples_leaf=4, class_weight="balanced",
        random_state=model_seed, n_jobs=2,
    )
    model.fit(train_x.reshape(-1, x.shape[-1]), train_y.ravel())
    # Reduce tree predictions in a fixed order, including near the decision boundary.
    model.set_params(n_jobs=1)
    return model


def predict(model, x):
    probabilities = model.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1]
    return probabilities.reshape(x.shape[:-1])


def counts(predicted, truth):
    tp = np.count_nonzero(predicted & truth)
    fp = np.count_nonzero(predicted & ~truth)
    fn = np.count_nonzero(~predicted & truth)
    union = tp + fp + fn
    return dict(tp=tp, fp=fp, fn=fn, iou=tp / union if union else np.nan)


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main(reverse=False):
    out = REPORTS / "reverse" if reverse else REPORTS
    out.mkdir(exist_ok=True, parents=True)
    patches = catalog(reverse)
    roles = np.asarray([p.role for p in patches])
    source, pool, test = [np.flatnonzero(roles == role) for role in ("source", "pool", "test")]
    tiles = np.asarray([patches[i].tile for i in test])
    print(f"Preparing {len(source)} source, {len(pool)} candidate and {len(test)} test patches", flush=True)
    y = masks(patches)
    x = features(patches)
    sampled = pixel_sample(len(x))
    baseline = fit(x, y, sampled, source)
    pool_x = x[pool]
    orders = list(policies(pool_x, predict(baseline, pool_x), TRIALS))
    del pool_x
    write_csv(out / "patches.csv", [vars(p) for p in patches])
    write_csv(out / "orders.csv", [
        dict(policy=policy, seed=seed, rank=rank, name=patches[pool[j]].name)
        for policy, seed, order in orders
        for rank, j in enumerate(order, start=1)
    ])

    metrics, per_tile = [], []
    test_x, test_y = x[test], y[test]

    def evaluate(model, policy, seed, budget):
        binary = predict(model, test_x) >= 0.5
        row = dict(policy=policy, seed=seed, budget=budget)
        scores = counts(binary, test_y)
        metrics.append({**row, **scores})
        for tile in np.unique(tiles):
            group = tiles == tile
            per_tile.append({**row, "tile": tile, **counts(binary[group], test_y[group])})
        print(f"{policy:12s} seed={seed:2d} budget={budget:2d} IoU={scores['iou']:.4f}", flush=True)

    evaluate(baseline, "source", 0, 0)
    for policy, seed, order in orders:
        for budget in BUDGETS:
            labels = np.r_[source, pool[order[:budget]]]
            evaluate(fit(x, y, sampled, labels), policy, seed, budget)
    evaluate(fit(x, y, sampled, np.r_[source, pool]), "all", 0, len(pool))
    write_csv(out / "metrics.csv", metrics)
    write_csv(out / "tiles.csv", per_tile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true", help="Train in Vienna and evaluate in Austin")
    main(parser.parse_args().reverse)

"""Compare six-round uncertainty sampling across all four non-Austin regions."""

from collections import defaultdict
from statistics import mean, stdev

import numpy as np

from .active import campaign, read
from .experiment import BUDGETS, REPORTS, counts, fit, pixel_sample, predict, write_csv
from .features import features, masks
from .selection import ambiguity
from .transfer_data import TARGETS, split

OUT = REPORTS / "transfer"
SEEDS = range(10)
FIXED = "uncertainty"
ACTIVE = "uncertainty_active"


def train_models(pool, base, source_x, source_y, pixels):
    """Freeze every choice before the test data is opened."""
    if any(p.role != "pool" or p.split != "train" for p in pool):
        raise ValueError("Only training-pool images can be queried")
    pool_x = features(pool)
    x = np.concatenate((source_x, pool_x))
    source = np.arange(len(source_x))
    revealed = {}

    def reveal(ids):
        labels = masks([pool[i] for i in ids])
        revealed.update(zip(ids, labels, strict=True))

    def train(ids):
        # Keep the original catalog order even when labels arrive out of order.
        ids = sorted(ids)
        rows = np.r_[source, len(source) + np.asarray(ids)]
        y = np.concatenate((source_y, np.stack([revealed[i] for i in ids])))
        return fit(x[rows], y, pixels[rows], np.arange(len(rows)), model_seed=17)

    def update(batch):
        reveal(batch)
        return train(revealed)

    def rescore(model, ids):
        return ambiguity(predict(model, pool_x[ids]))

    initial = rescore(base, np.arange(len(pool)))
    orders = {(FIXED, 0): np.argsort(-initial, kind="stable")}
    for seed in SEEDS:
        orders["random", seed] = np.random.default_rng(seed).permutation(len(pool))

    log, active = campaign(FIXED, None, initial, update, rescore)
    models = {("source", 0, 0): base}
    for budget, model in active.items():
        models[ACTIVE, 0, budget] = model

    # These queues are final. Decode their selected masks in one pass, then
    # pass only the requested prefix to each independent, from-scratch fit.
    needed = set().union(*(order[:max(BUDGETS)] for order in orders.values()))
    reveal(sorted(needed.difference(revealed)))
    for (policy, seed), order in orders.items():
        for budget in BUDGETS:
            models[policy, seed, budget] = train(order[:budget])
    orders[ACTIVE, 0] = [row["index"] for row in log]
    return models, [
        dict(policy=policy, seed=seed, rank=rank, name=pool[idx].name)
        for (policy, seed), order in orders.items()
        for rank, idx in enumerate(order[:max(BUDGETS)], start=1)
    ]


def evaluate(models, test):
    x, y = features(test), masks(test)
    tiles = np.asarray([p.tile for p in test])
    metrics, per_tile = [], []
    for (policy, seed, budget), model in models.items():
        binary = predict(model, x) >= 0.5
        row = dict(policy=policy, seed=seed, budget=budget)
        metrics.append({**row, **counts(binary, y)})
        for tile in np.unique(tiles):
            group = tiles == tile
            per_tile.append({**row, "tile": tile, **counts(binary[group], y[group])})
    return metrics, per_tile


def summary(metrics):
    scores = defaultdict(list)
    for row in metrics:
        scores[row["policy"], row["budget"]].append(row["iou"])
    for b in BUDGETS:
        fixed, = scores[FIXED, b]
        active, = scores[ACTIVE, b]
        random = scores["random", b]
        yield dict(budget=b, source=scores["source", 0][0], fixed=fixed, active=active,
                   random_mean=mean(random), random_sd=stdev(random),
                   delta_fixed=active - fixed, delta_random=active - mean(random))


def verify_vienna(tiles):
    reference = read(REPORTS / "tiles.csv") + read(REPORTS / "active/tiles.csv")
    lookup = {(r["policy"], int(r["seed"]), int(r["budget"]), r["tile"]): r for r in reference}
    for row in tiles:
        match = lookup[row["policy"], row["seed"], row["budget"], row["tile"]]
        if any(row[k] != int(match[k]) for k in ("tp", "fp", "fn")):
            raise ValueError(f"Vienna control mismatch: {row}")


def main():
    outputs = defaultdict(list)
    samples = {target: split(target) for target in TARGETS}
    source = [p for p in samples["vienna"] if p.role == "source"]
    pixels = pixel_sample(len(samples["vienna"]))
    source_x, source_y = features(source), masks(source)
    base = fit(source_x, source_y, pixels[:len(source)], np.arange(len(source)), model_seed=17)
    for target, patches in samples.items():
        print(f"Austin → {target}", flush=True)
        pool = [p for p in patches if p.role == "pool"]
        test = [p for p in patches if p.role == "test"]
        if patches != source + pool + test:
            raise ValueError("Source sample or pixel sampling order changed")
        models, orders = train_models(pool, base, source_x, source_y, pixels)
        metrics, tiles = evaluate(models, test)
        del models
        if target == "vienna":
            verify_vienna(tiles)
        scores = list(summary(metrics))
        for row in scores:
            print(f"  {row['budget']:2d} fixed {row['fixed']:.4f} active {row['active']:.4f}"
                  f" random {row['random_mean']:.4f} ± {row['random_sd']:.4f}", flush=True)
        for name, rows in (("metrics", metrics), ("tiles", tiles), ("orders", orders),
                           ("patches", map(vars, patches)), ("summary", scores)):
            outputs[name].extend(dict(target=target, **r) for r in rows)

    OUT.mkdir(exist_ok=True)
    for name, rows in outputs.items():
        write_csv(OUT / f"{name}.csv", rows)


if __name__ == "__main__":
    main()

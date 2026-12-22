"""Replay six four-patch annotation rounds with fixed and adaptive scoring."""

import argparse
import csv

import numpy as np

from .data import catalog
from .experiment import BUDGETS, REPORTS, counts, fit, pixel_sample, predict, write_csv
from .features import features, masks
from .selection import ambiguity, spread, summaries

BATCH = 4
POLICIES = ("uncertainty", "spread")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def choose(policy, descriptors, scores, picked, size):
    """Select a complete batch without feedback from any of its members."""
    if policy == "spread":
        order = spread(descriptors, scores, prefix=picked, limit=len(picked) + size)
        return order[len(picked):]
    if policy == "uncertainty":
        ids = np.setdiff1d(np.arange(len(scores)), picked)
        return ids[np.argsort(-scores[ids], kind="stable")[:size]]
    raise ValueError(f"Unknown policy: {policy}")


def campaign(policy, descriptors, initial, update, rescore=None):
    """Only update() can reveal labels. It receives the committed batch."""
    picked, decisions, checkpoints = [], [], {}
    scores = initial.copy()
    fixed_order = choose(policy, descriptors, initial, [], len(initial))
    fixed_rank = np.argsort(fixed_order) + 1
    for end in range(BATCH, max(BUDGETS) + 1, BATCH):
        batch = choose(policy, descriptors, scores, picked, BATCH)
        if len(batch) != BATCH or len(set(picked).union(batch)) != end:
            raise ValueError("A batch must contain four previously unseen patches")
        for idx in batch:
            picked.append(idx)
            decisions.append(dict(
                policy=policy, round=end // BATCH, rank=len(picked), index=idx,
                fixed_rank=fixed_rank[idx], source_ambiguity=initial[idx],
                decision_ambiguity=scores[idx],
            ))
        model = update(batch)
        if end in BUDGETS:
            checkpoints[end] = model
        if rescore is not None and end < max(BUDGETS):
            remaining = np.setdiff1d(np.arange(len(initial)), picked)
            scores[remaining] = rescore(model, remaining)
    return decisions, checkpoints


def acquire(train, pixels, *, model_seed=17, policies=POLICIES):
    """Build trajectories without test images, masks or previous test scores."""
    if any(p.role not in {"source", "pool"} or p.split != "train" for p in train):
        raise ValueError("Held-out patches cannot enter acquisition")
    x = features(train)
    source = np.array([i for i, p in enumerate(train) if p.role == "source"])
    pool = np.array([i for i, p in enumerate(train) if p.role == "pool"])
    source_y = masks([train[i] for i in source])
    base = fit(x[source], source_y, pixels[source], np.arange(len(source)),
               model_seed=model_seed)
    descriptors = summaries(x[pool])

    def rescore(model, ids):
        return ambiguity(predict(model, x[pool[ids]]))

    initial = rescore(base, np.arange(len(pool)))
    models, log = {}, []
    for policy in policies:
        for active in (False, True):
            label = policy + ("_active" if active else "")
            known = dict(zip(source, source_y, strict=True))
            print(f"  {label} · 6 batches of {BATCH}", flush=True)

            def update(batch):
                ids = pool[batch]
                revealed = masks([train[i] for i in ids])
                known.update(zip(ids, revealed, strict=True))
                # Match the original fit order even when source follows pool in the catalog.
                rows = sorted(known)
                y = np.stack([known[i] for i in rows])
                return fit(x[rows], y, pixels[rows], np.arange(len(rows)),
                           model_seed=model_seed)

            records, checkpoints = campaign(
                policy, descriptors, initial, update, rescore if active else None
            )
            for record in records:
                record["policy"] = label
                record["name"] = train[pool[record.pop("index")]].name
            log.extend(records)
            for budget, model in checkpoints.items():
                models[label, budget] = model
    return log, models


def evaluate(test, models):
    x, y = features(test), masks(test)
    tiles = np.array([p.tile for p in test])
    metrics, per_tile = [], []
    for (policy, budget), model in models.items():
        binary = predict(model, x) >= 0.5
        row = dict(policy=policy, seed=0, budget=budget)
        scores = counts(binary, y)
        metrics.append({**row, **scores})
        for tile in np.unique(tiles):
            group = tiles == tile
            per_tile.append({**row, "tile": tile, **counts(binary[group], y[group])})
        print(f"  {policy:20s} {budget:2d} patches  IoU {scores['iou']:.4f}", flush=True)
    return metrics, per_tile


def check_replay(path, patches, decisions, tiles):
    """Require the fixed runs to reproduce the original controls exactly."""
    expected = [dict(vars(p), image_id=str(p.image_id)) for p in patches]
    if read(path / "patches.csv") != expected:
        raise ValueError("Patch catalog or pixel sampling order changed")
    old_orders = read(path / "orders.csv")
    for policy in POLICIES:
        fixed = [row["name"] for row in decisions if row["policy"] == policy]
        original = [row["name"] for row in old_orders if row["policy"] == policy]
        if fixed != original[:max(BUDGETS)]:
            raise ValueError(f"Fixed queue changed for {policy}")

    def control(rows):
        return {(r["policy"], int(r["budget"]), r["tile"]):
                tuple(int(r[k]) for k in ("tp", "fp", "fn"))
                for r in rows if r["policy"] in POLICIES}

    if control(tiles) != control(read(path / "tiles.csv")):
        raise ValueError("Fixed tile counts differ from the original experiment")


def run(reverse):
    print("Vienna → Austin" if reverse else "Austin → Vienna", flush=True)
    path = REPORTS / "reverse" if reverse else REPORTS
    patches = catalog(reverse)
    training = [i for i, p in enumerate(patches) if p.role in {"pool", "source"}]
    pixels = pixel_sample(len(patches))[training]
    log, models = acquire([patches[i] for i in training], pixels)
    metrics, tiles = evaluate([p for p in patches if p.role == "test"], models)
    check_replay(path, patches, log, tiles)
    out = path / "active"
    out.mkdir(exist_ok=True)
    # Keep one authoritative copy of the fixed controls in the parent directory.
    for name, rows in (("metrics", metrics), ("tiles", tiles), ("decisions", log)):
        write_csv(out / f"{name}.csv", [r for r in rows if r["policy"].endswith("_active")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("vienna", "austin", "both"), default="both")
    target = parser.parse_args().target
    if target in {"vienna", "both"}:
        run(False)
    if target in {"austin", "both"}:
        run(True)

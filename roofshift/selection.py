"""Batch acquisition. No target masks enter this module."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata


def ambiguity(probabilities):
    """Mean pixel uncertainty is largest for predictions at 0.5."""
    return (1 - 2 * np.abs(probabilities - 0.5)).mean(axis=(1, 2))


def summaries(features):
    # RGB levels and local texture (grayscale std over 5×5 and 15×15).
    cues = features[..., [0, 1, 2, 8, 12]]
    return np.hstack([cues.mean((1, 2)), cues.std((1, 2))])


def spread(descriptors, scores=None, *, prefix=(), limit=None):
    """Farthest-first traversal, optionally mixed with uncertainty rank."""
    std = descriptors.std(axis=0)
    z = (descriptors - descriptors.mean(axis=0)) / np.maximum(std, 1e-6)
    distances = cdist(z, z)
    remaining = np.ones(len(z), dtype=bool)
    nearest = np.full(len(z), np.inf)
    # A new round keeps the same visual scale and all previous coverage.
    order = list(prefix)
    if order:
        remaining[order] = False
        nearest = distances[order].min(axis=0)
    stop = len(z) if limit is None else limit
    while len(order) < stop:
        ids = np.flatnonzero(remaining)
        if scores is None:
            # Start at the sample closest to the standardized pool centroid.
            utility = nearest[ids] if order else -np.linalg.norm(z, axis=1)
        else:
            # At the first step, all distances tie and uncertainty decides.
            utility = rankdata(scores[ids]) + rankdata(nearest[ids])
        chosen = ids[utility.argmax()]
        order.append(chosen)
        nearest = np.minimum(nearest, distances[chosen])
        remaining[chosen] = False
    return np.asarray(order)


def policies(features, probabilities, repeats):
    scores = ambiguity(probabilities)
    yield "uncertainty", 0, np.argsort(-scores, kind="stable")
    descriptors = summaries(features)
    yield "diversity", 0, spread(descriptors)
    yield "spread", 0, spread(descriptors, scores)
    for seed in range(repeats):
        yield "random", seed, np.random.default_rng(seed).permutation(len(scores))

"""Rebuild the figure directly from the published CSV files."""

import csv
import os
from pathlib import Path

os.environ.setdefault("XDG_CACHE_HOME", str(Path(".cache").resolve()))
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORTS = Path("reports")
INK = "#133445"
TEAL = "#00867a"
ORANGE = "#c45517"
BLUE = "#4667aa"


def read(name):
    with (REPORTS / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def stats(rows, policy, budget):
    values = np.array([100 * float(r["iou"]) for r in rows
                       if r["policy"] == policy and int(r["budget"]) == budget])
    return values.mean(), values.std(ddof=1) if len(values) > 1 else 0


def pooled(rows, policy):
    """Mean over seeds of IoU pooled over the remaining test tiles."""
    selected = [r for r in rows if r["policy"] == policy]
    scores = []
    for seed in sorted({r["seed"] for r in selected}):
        run = [r for r in selected if r["seed"] == seed]
        intersection = sum(int(r["tp"]) for r in run)
        union = sum(int(r[k]) for k in ("tp", "fp", "fn") for r in run)
        scores.append(100 * intersection / union)
    return np.mean(scores)


def main():
    scores = read("metrics.csv")
    details = read("tiles.csv")
    budgets = sorted({int(r["budget"]) for r in scores if r["policy"] == "random"})
    largest = budgets[-1]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5.2), width_ratios=(1.34, 1))
    fig.subplots_adjust(left=.075, right=.95, top=.79, bottom=.27, wspace=.34)
    fig.text(.075, .91, "Building segmentation   /   Austin → Vienna", weight="bold", color=INK, fontsize=17)
    for ax in left, right:
        ax.tick_params(length=0, pad=6, labelcolor=INK, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)

    left.set_title("Building IoU (%)", color=INK, loc="left", fontsize=12, pad=10)
    left.grid(axis="y", color="#dce5eb")
    left.set_xticks([0] + budgets)
    left.set_xlabel("Vienna patches labelled", color=INK, labelpad=6)
    for policy, title, color, marker in [
        ("spread", "Uncertainty + diversity", TEAL, "o"),
        ("uncertainty", "Uncertainty", ORANGE, "s"),
        ("diversity", "Diversity", "#8256a5", "^"),
        ("random", "Random ± 1 SD", BLUE, "D"),
    ]:
        summary = [stats(scores, "source", 0)] + [stats(scores, policy, b) for b in budgets]
        means, deviations = np.asarray(summary).T
        left.plot([0] + budgets, means, marker=marker, lw=2, color=color, label=title, ms=6)
        if policy == "random":
            left.fill_between([0] + budgets, means - deviations, means + deviations,
                              color=color, alpha=.13, linewidth=0)
    left.legend(ncol=2, loc="upper left", bbox_to_anchor=(-.04, -.22), frameon=False,
                fontsize=9, columnspacing=1.2, labelcolor=INK)

    tiles = sorted({r["tile"] for r in details}, key=lambda t: int(t[6:-4]))
    print(f"Combined minus random at budget {largest} (percentage points)")
    changes = []
    for tile in tiles:
        rows = [r for r in details if r["tile"] == tile]
        changes.append(stats(rows, "spread", largest)[0] - stats(rows, "random", largest)[0])
        other = [r for r in details if r["tile"] != tile and int(r["budget"]) == largest]
        delta = pooled(other, "spread") - pooled(other, "random")
        print(f"{tile:14} on this tile {changes[-1]:+.2f}    excluding this tile {delta:+.2f}")
    right.set_title(f"Combined vs. random at {largest} labels", loc="left", color=INK, fontsize=12, pad=10)
    right.axvline(0, color=INK, lw=.9)
    right.grid(axis="x", color="#dce5eb")
    bars = right.barh([t.removesuffix(".tif") for t in tiles], changes, height=.6,
                      color=[TEAL if v >= 0 else ORANGE for v in changes])
    right.bar_label(bars, fmt="%+.2f", padding=4, color=INK, fontsize=9)
    right.invert_yaxis()
    right.margins(x=.24)
    right.set_xlabel("IoU change per held-out tile (pp)", color=INK, labelpad=6)
    fig.savefig(REPORTS / "transfer.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

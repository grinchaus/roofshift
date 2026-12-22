"""Display sensitivity of the 24-patch result to individual held-out tiles."""

import numpy as np

from .plot import INK, ORANGE, TEAL, plt, pooled, read

LABELS = {
    "chicago": "Chicago",
    "kitsap": "Kitsap County",
    "tyrol-w": "Western Tyrol",
    "vienna": "Vienna",
}


def difference(rows, control):
    return pooled(rows, "uncertainty_active") - pooled(rows, control)


def sensitivity(rows, control):
    tiles = {r["tile"] for r in rows}
    omitted = [difference([r for r in rows if r["tile"] != t], control) for t in tiles]
    return difference(rows, control), min(omitted), max(omitted)


def main():
    rows = [r for r in read("transfer/tiles.csv") if r["budget"] == "24"]
    panels = [("uncertainty", "Against the fixed queue"), ("random", "Against random selection")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.65), sharex=True, sharey=True)
    fig.subplots_adjust(left=.16, right=.95, top=.7, bottom=.22, wspace=.16)
    fig.text(.035, .89, "Re-ranking after each batch   /   Austin as the source",
             weight="bold", color=INK, fontsize=17)
    fig.text(.035, .81, "Building IoU difference after 24 labelled patches, in percentage points",
             color=INK, fontsize=11)
    for ax, (control, title) in zip(axes, panels):
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7, labelsize=10, labelcolor=INK)
        ax.spines[:].set_visible(False)
        ax.set_title(title, fontsize=12, color=INK, pad=9, loc="left")
        ax.axvline(0, color=INK, lw=1)
        ax.grid(axis="x", color="#dce5eb")
        for i, target in enumerate(LABELS):
            data = [r for r in rows if r["target"] == target]
            value, lo, hi = sensitivity(data, control)
            print(f"{target:10} vs {control:12} {value:+.2f} pp  omit one [{lo:+.2f}, {hi:+.2f}]")
            color = TEAL if value >= 0 else ORANGE
            ax.hlines(i, lo, hi, lw=3, color=color, alpha=.72)
            ax.vlines([lo, hi], i - .075, i + .075, color=color, lw=1.5)
            ax.scatter(value, i, color=color, s=60, edgecolors="white", zorder=3)
            ax.annotate(f"{value:+.2f}", (max(hi, value), i), xytext=(10, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=10)
        ax.set_yticks(np.arange(len(LABELS)), LABELS.values())
        ax.set_ylim(len(LABELS) - .5, -.5)
        ax.margins(x=.23)
    fig.text(.035, .081, "Dots show pooled results. Lines span seven re-evaluations, each omitting one test tile.",
             fontsize=10, color=INK)
    fig.text(.035, .031, "Positive values favour re-ranking. Random selection uses the mean IoU of ten permutations.",
             fontsize=10, color=INK)
    fig.savefig("reports/transfer/regions.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

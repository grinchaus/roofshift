"""Compare six-round acquisition with the original fixed queues, offline."""

from pathlib import Path

import numpy as np

from .plot import BLUE, INK, ORANGE, REPORTS, TEAL, plt, pooled, read, stats


def compare(rows, policy):
    """Test sensitivity to removing one geographic tile at the final budget."""
    active = policy + "_active"

    def delta(subset):
        return pooled(subset, active) - pooled(subset, policy)

    tiles = {r["tile"] for r in rows}
    wins = sum(delta([r for r in rows if r["tile"] == t]) > 0 for t in tiles)
    omitted = [delta([r for r in rows if r["tile"] != t]) for t in tiles]
    return wins, min(omitted), max(omitted)


def main():
    directions = [(Path("."), "Austin → Vienna"), (Path("reverse"), "Vienna → Austin")]
    policies = [("uncertainty", "Uncertainty"), ("spread", "Uncertainty + diversity")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey="col")
    fig.subplots_adjust(left=.085, right=.97, top=.76, bottom=.12, hspace=.51, wspace=.23)
    fig.text(.085, .93, "Does a fresh ranking improve building IoU?", weight="bold", color=INK,
             fontsize=18)
    for col, (base, city) in enumerate(directions):
        active = base / "active"
        scores = read(base / "metrics.csv") + read(active / "metrics.csv")
        tiles = read(base / "tiles.csv") + read(active / "tiles.csv")
        decisions = read(active / "decisions.csv")
        budgets = sorted({int(r["budget"]) for r in scores if r["policy"] == "random"})
        last = [r for r in tiles if int(r["budget"]) == budgets[-1]]
        random, sd = np.array([stats(scores, "random", b) for b in budgets]).T
        print(city)
        for row, (policy, name) in enumerate(policies):
            ax = axes[row, col]
            updated = policy + "_active"
            fixed = np.array([stats(scores, policy, b)[0] for b in budgets])
            adaptive = np.array([stats(scores, updated, b)[0] for b in budgets])
            overlap = sum(int(r["fixed_rank"]) <= budgets[-1] for r in decisions
                          if r["policy"] == updated)
            wins, lo, hi = compare(last, policy)
            change = adaptive[-1] - fixed[-1]
            print(f"  {name}  fixed {fixed[-1]:.2f}%  adaptive {adaptive[-1]:.2f}%  "
                  f"change {change:+.2f} pp  wins {wins}/7  omit one [{lo:+.2f}, {hi:+.2f}]  "
                  f"shared {overlap}/{budgets[-1]}")
            ax.set_title(f"{city}   /   {name}", loc="left", fontsize=11, color=INK, pad=10)
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6, labelcolor=INK, labelsize=10)
            ax.grid(axis="y", color="#dce5eb")
            ax.set_xticks(budgets)
            ax.set_xlim(2, 26)
            ax.margins(y=.16)
            ax.fill_between(budgets, random - sd, random + sd, color=BLUE, alpha=.12, lw=0)
            ax.plot(budgets, random, color=BLUE, ls=":", lw=1.6, label="Random mean ± 1 SD")
            ax.plot(budgets, fixed, color=ORANGE, ls="--", marker="s", ms=7, lw=2,
                    markerfacecolor="white", label="Fixed queue")
            ax.plot(budgets, adaptive, color=TEAL, lw=2.2, marker="o", ms=5, label="Re-ranked")
            ax.set_xlabel(f"At {budgets[-1]} labels     {change:+.2f} pp     ·     {overlap} shared patches",
                          color=INK, fontsize=10, labelpad=8)
            if col == 0:
                ax.set_ylabel("Building IoU (%)", color=INK, labelpad=9)

    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.075, .91),
               frameon=False, labelcolor=INK, ncol=3, fontsize=10)
    fig.text(.085, .015, "Horizontal axis shows labelled target patches. Changes are relative to the fixed queue.",
             fontsize=9, color=INK)
    fig.savefig(REPORTS / "active/rounds.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

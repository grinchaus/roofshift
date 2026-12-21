"""Build an offline budget and geography explorer from per-tile pixel counts."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def summarize(rows):
    """Pool pixels within each run before averaging IoUs over selection seeds."""
    by_run = defaultdict(list)
    for row in rows:
        by_run[row["policy"], row["seed"]].append(row)
    by_policy = defaultdict(list)
    for (policy, _), group in by_run.items():
        tp, fp, fn = (sum(int(r[field]) for r in group) for field in ("tp", "fp", "fn"))
        by_policy[policy].append((100 * tp / (tp + fp + fn), fp, fn))

    stats = {}
    for policy, runs in by_policy.items():
        iou, fp, fn = zip(*runs)
        stats[policy] = dict(iou=mean(iou), sd=stdev(iou) if len(iou) > 1 else 0,
                             fp=round(mean(fp)), fn=round(mean(fn)), n=len(iou))
    return stats


def scenarios(rows):
    tiles = sorted({r["tile"] for r in rows}, key=lambda t: int(t[6:-4]))
    budgets = sorted({int(r["budget"]) for r in rows if r["policy"] == "random"})
    output = {}
    for budget in budgets:
        selected = [r for r in rows if int(r["budget"]) == budget or r["policy"] in {"all", "source"}]
        pooled = {"none": summarize(selected)}
        by_tile = {}
        for tile in tiles:
            pooled[tile] = summarize([r for r in selected if r["tile"] != tile])
            scores = summarize([r for r in selected if r["tile"] == tile])
            by_tile[tile] = scores["spread"]["iou"] - scores["random"]["iou"]
        output[budget] = dict(pooled=pooled, tiles=by_tile)
    return output


def main():
    data = {}
    for direction, path in (("forward", "reports/tiles.csv"), ("reverse", "reports/reverse/tiles.csv")):
        with Path(path).open(newline="") as stream:
            data[direction] = scenarios(list(csv.DictReader(stream)))
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    dest = Path("local/roofshift.html")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(template.replace("/*DATA*/null", payload), encoding="utf-8")
    print(f"Open {dest} in a browser")


if __name__ == "__main__":
    main()

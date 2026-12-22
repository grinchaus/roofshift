"""Vary only the Extra Trees seed for the paired uncertainty comparison."""

from statistics import mean

from .active import acquire, evaluate, read
from .data import catalog
from .experiment import BUDGETS, REPORTS, pixel_sample, write_csv

SEEDS = range(17, 22)
POLICY = "uncertainty"


def paired_rows(seed, decisions, metrics):
    scores = {(r["policy"], r["budget"]): r for r in metrics}
    for budget in BUDGETS:
        fixed = scores[POLICY, budget]
        active = scores[POLICY + "_active", budget]
        picks = [{r["name"] for r in decisions if r["policy"] == p and r["rank"] <= budget}
                 for p in (POLICY, POLICY + "_active")]
        if any(len(s) != budget for s in picks):
            raise ValueError(f"Missing picks for model seed {seed}, budget {budget}")
        row = dict(model_seed=seed, budget=budget, shared=len(picks[0] & picks[1]))
        for name, result in (("fixed", fixed), ("adaptive", active)):
            row.update({name + "_" + key: result[key] for key in ("tp", "fp", "fn", "iou")})
        row["change_pp"] = 100 * (active["iou"] - fixed["iou"])
        yield row


def run(reverse):
    root = REPORTS / "reverse" if reverse else REPORTS
    print("Vienna → Austin" if reverse else "Austin → Vienna", flush=True)
    patches = catalog(reverse)
    indices = [i for i, p in enumerate(patches) if p.role in {"pool", "source"}]
    train = [patches[i] for i in indices]
    pixels = pixel_sample(len(patches))[indices]

    # Rebuild the source model, both queues and every refit for each seed.
    # No test masks or scores are requested until all queues have been set.
    trials = []
    for seed in SEEDS:
        print(f"Model seed {seed}", flush=True)
        log, models = acquire(train, pixels, model_seed=seed, policies=(POLICY,))
        trials.append((seed, log, models))

    rows = []
    for seed, log, models in trials:
        metrics, _ = evaluate([p for p in patches if p.role == "test"], models)
        if seed == 17:
            reference = read(root / "metrics.csv") + read(root / "active/metrics.csv")
            lookup = {(r["policy"], int(r["budget"])): float(r["iou"]) for r in reference}
            for row in metrics:
                if row["iou"] != lookup[row["policy"], row["budget"]]:
                    raise ValueError("Reference IoU changed for model seed 17")
        rows.extend(paired_rows(seed, log, metrics))

    write_csv(root / "active/model_seeds.csv", rows)
    for budget in BUDGETS:
        d = [r["change_pp"] for r in rows if r["budget"] == budget]
        print(f"{budget:2d} labels · mean {mean(d):+.2f} pp · range [{min(d):+.2f}, {max(d):+.2f}]"
              f" · positive in {sum(x > 0 for x in d)}/{len(d)}")


if __name__ == "__main__":
    for reverse_direction in (False, True):
        run(reverse_direction)

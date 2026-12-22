# When one patch takes more work than another

If two annotation queues both request 24 images, are they equally expensive? The selected Vienna pool contains patches with **4 to 863 polygon vertices**. A fixed number of images can hide large differences in geometry.

## A retrospective effort model

Charge one unit per vertex in the reference building outlines, including interior rings and excluding a repeated closing point. Add a fixed overhead *h* per patch for opening and inspecting it. The main scenario uses *h* = 100. A reference patch has 200 vertices by convention, so a budget of 24 reference patches is 7,200 units. Real annotation time is unknown. A vertex in a clipped map polygon need not correspond to a manual click.

**Estimate the cost before asking for labels.** An Extra Trees regressor (128 trees, at least three examples per leaf, seed 17) learns vertex counts from the 58 labelled source patches. Inputs are the same ten RGB and local texture statistics as the diversity baseline. The target cost estimates use imagery alone. The target evaluation masks are excluded from pricing.

| Target | Mean absolute error in vertices | Constant source median | Spearman rank correlation |
| --- | ---: | ---: | ---: |
| Vienna | 147.67 | 157.86 | 0.55 |
| Austin | 85.21 | 114.42 | 0.40 |

Errors are substantial even though the regressor beats a constant trained on the same source. [Cost model scores](../reports/effort/cost_model.csv) · [Estimates and realized vertex counts](../reports/effort/patches.csv).

## A fair comparison under a spending cap

1. Build four fixed queues. **Uncertainty** uses mean pixel ambiguity. **Cheapest** takes the smallest predicted costs first. **Ratio** ranks by ambiguity divided by predicted vertices plus *h*. **Random** uses ten permutations, seeds 0–9.
2. Freeze every queue before looking up actual target costs. Simulate completing patches in sequence. If a budget ends midway through a patch, that patch remains unfinished. No skipping expensive examples or reordering by realized cost.
3. Refit the same segmenter on source data plus completed patches only. Pool test pixels from the same seven held-out tiles as in the main experiment. Keep model seed 17 and the original pixel samples. Fixed uncertainty must exactly reproduce the original queue, and the source-only test counts must match.

### Main results

Cells show **completed patches / building IoU (%)**. Random is the average over ten trials.

| Target | Cap | Uncertainty | Cheapest | Ratio | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vienna | 2,400 | 7 / 43.65 | 12 / 42.82 | 9 / **45.79** | 6.6 / 43.64 |
| Vienna | 7,200 | 20 / 44.74 | 30 / 45.66 | 25 / **46.60** | 20.6 / 45.08 |
| Austin | 2,400 | 7 / 27.38 | 13 / **28.29** | 13 / 27.93 | 9.6 / 27.18 |
| Austin | 7,200 | 23 / 30.03 | 33 / **30.77** | 34 / 30.64 | 28.4 / 29.61 |

In Vienna the ratio achieved the highest IoU at both caps. Cheapest selected more patches there, but quality was lower. In Austin, cheapest was slightly ahead of the ratio. This separates the benefit of acquiring more examples from the question of which examples are helpful.

### Sensitivity to the cost assumption

Keep the same 24 reference patches, but change the cost of opening an image. The cap adjusts to `24 × (200 + h)` in each scenario. Compare policies **within** a row. Changing overhead changes both relative prices and the cap. Random controls are run only for the main scenario.

| Target | Overhead | Cap | Uncertainty IoU | Cheapest IoU | Ratio IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vienna | 0 | 4,800 | 44.45 | 46.39 | 46.04 |
| Vienna | 100 | 7,200 | 44.74 | 45.66 | 46.60 |
| Vienna | 300 | 12,000 | 44.71 | 46.10 | 46.94 |
| Austin | 0 | 4,800 | 30.03 | 30.47 | 31.32 |
| Austin | 100 | 7,200 | 30.03 | 30.77 | 30.64 |
| Austin | 300 | 12,000 | 30.03 | 30.28 | 29.68 |

In Austin at the higher overhead the ratio trails plain uncertainty. The choice of proxy affects the result. This comparison concerns fixed queues, two cities and one model seed. The separate [geographic experiment](transfer.md) tests feedback across regions at equal patch counts. Measuring work time with human mappers would be necessary to claim real cost savings.

## Reproduce

From the repository root with the dependencies installed and original reports present, run the following. Both dataset commands verify or populate the local cache.

```sh
python -m roofshift.data
python -m roofshift.data --reverse
python -m roofshift.effort
python -m unittest discover -s tests -p test_effort.py
```

[Implementation](../roofshift/effort.py) · [Per-run pixel counts, completed patches and billed costs](../reports/effort/metrics.csv) · [Tests](../tests/test_effort.py) · [Data credit](../README.md#scope-and-data-credit)

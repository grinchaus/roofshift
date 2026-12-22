# RoofShift

[Кратко на русском · PDF, 1 страница](docs/overview-ru.pdf)   ·   [Study design](docs/transfer.md)   ·   [Annotation budget](docs/effort.md)

A building segmenter trained on aerial images of Austin has to work in a new region. A mapper can label 24 of 87 candidate patches. Should they decide the entire queue up front, or let the model change its priorities after each batch?

**With 24 labels, updating the queue every four patches improved building IoU in all four target regions. With 12 labels it helped in only two.** IoU measures the overlap between predicted and labelled building pixels. Each pair of strategies uses the same source model, candidate pool, test tiles and sampled training pixels.

![Change in building IoU over fixed uncertainty and random selection in four regions](reports/transfer/regions.png)

## Experiments

| Question | Finding | Evidence |
| --- | --- | --- |
| Does re-ranking help outside Vienna? | At 24 labels the gain over fixed uncertainty ranges from +0.47 to +2.34 percentage points across Chicago, Kitsap County, Western Tyrol and Vienna. | [Four-region protocol](docs/transfer.md) |
| What if some patches take more work? | In Vienna a model that estimates geometry cost selected 25 patches instead of 20 at the same simulated budget. IoU went from 44.74% to 46.60%. In Austin the cheapest-first rule edged ahead. | [Cost experiment](docs/effort.md) |
| Does the training seed change the outcome? | In the two-way Austin/Vienna experiment, feedback helped at 24 labels in four of five Vienna runs and all five Austin runs. | [Seed comparison](#how-much-does-training-randomness-matter) |

The geographic test uses one model seed and seven test tiles per target. The two-city cost study treats polygon vertices as a proxy for annotation effort. Human labelling time was never measured.

## Austin and Vienna in both directions

The figure shows Extra Trees seed 17. When visual diversity enters the score, updating the queue slightly reduces final IoU in both cities on this run.

![Fixed and adaptive selection compared with random batches in both cities](reports/active/rounds.png)

## What changes when the model gets feedback?

Each pair below shows **fixed → adaptive** building IoU in percent for the original run. At four labels, each adaptive policy exactly matches its fixed counterpart. At 12 and 24, they can disagree. The last column counts patches selected by both versions at budget 24.

| Target | Policy | 12 labels | 24 labels | Change at 24, pp | Shared patches |
| --- | --- | ---: | ---: | ---: | ---: |
| Vienna | Uncertainty | 44.12 → 43.82 | 45.16 → **47.50** | +2.34 | 16 / 24 |
| Vienna | Uncertainty + diversity | 45.54 → 46.06 | 47.00 → 46.62 | −0.38 | 21 / 24 |
| Austin | Uncertainty | 27.98 → 28.93 | 29.86 → **30.24** | +0.38 | 22 / 24 |
| Austin | Uncertainty + diversity | 25.99 → 25.99 | 27.52 → 27.34 | −0.18 | 19 / 24 |

At 24 labels, updated uncertainty finished 2.10 points above the random mean in Vienna and 0.84 above it in Austin. At 12 labels in Vienna, it trailed both the fixed queue and random selection. The useful choice depends on when labelling stops.

**One decision in detail.** A Vienna patch called `vienna25-x0512-y4096.tif` started 15th in the uncertainty queue. After the first batch, its ambiguity rose from 0.668 to 0.759. The new model picked it fifth. The decision logs for [Vienna](reports/active/decisions.csv) and [Austin](reports/reverse/active/decisions.csv) record each pick's original rank and its ambiguity before and after feedback.

### Protocol and checks

1. Start each policy with the same source model and a pool of 87 candidate images. Keep the model seed and sampled pixels identical within each paired comparison.
2. Commit to four unseen patches before revealing any of their masks. Refit from scratch on the source plus all target masks acquired so far. Repeat for six batches.
3. The fixed queue keeps the original scores. The adaptive policy re-scores the remaining pool after each of the first five batches. The combined policy keeps the original visual scale and measures novelty against every patch already picked, including earlier choices in the same batch.
4. Save models at 4, 12 and 24 labels. Only after all four trajectories in that direction are complete, load the test images and masks. Check that the fixed queues reproduce the original choices and per-tile pixel counts at every checkpoint. The same 30 random permutations serve as controls.

At 24 labels the gain from updating uncertainty appeared on four of seven Vienna tiles and six of seven Austin tiles. Omitting one tile at a time leaves the gain positive, ranging from +0.26 to +2.75 points in Vienna and +0.16 to +0.47 in Austin. The smaller Austin difference for the combined policy changes sign under some omissions.

For the main run, see [Vienna scores](reports/active/metrics.csv), [Vienna tiles](reports/active/tiles.csv), [Austin scores](reports/reverse/active/metrics.csv) and [Austin tiles](reports/reverse/active/tiles.csv).

## How much does training randomness matter?

For uncertainty alone, [repeat the entire selection process](roofshift/sensitivity.py) with Extra Trees seeds 17 through 21. For each seed, fit the source model, rebuild both queues and refit the segmenter at every round. Both queues start with the same four patches within each run. Positive changes favor adaptive selection. Each difference is measured in percentage points on all seven target test tiles.

| Target | Labels | Adaptive wins | Mean change | Min to max |
| --- | ---: | ---: | ---: | ---: |
| Vienna | 12 | 1 / 5 | −0.32 | −0.90 to +0.11 |
| Vienna | 24 | 4 / 5 | +1.65 | −0.13 to +2.34 |
| Austin | 12 | 4 / 5 | +0.75 | −0.14 to +1.24 |
| Austin | 24 | 5 / 5 | +0.61 | +0.18 to +0.99 |

The [Vienna](reports/active/model_seeds.csv) and [Austin](reports/reverse/active/model_seeds.csv) tables include the pixel counts behind every comparison. The five seeds use the same test geography. They measure training variability and cannot establish how the method would transfer to a third city. The combined policy was tested only at the reference seed.

## Fixed queues and random controls

![IoU by label budget and the combined policy’s gain over random on each of seven held-out Vienna tiles](reports/transfer.png)

### Austin → Vienna

Scores are foreground intersection over union in percent. Random selection shows the mean and sample standard deviation over 30 permutations. The other policies use fixed selection rules. All runs share a model seed, a pixel sample per patch and the same test images.

| Vienna patches labelled | Random | Uncertainty | Diversity | Uncertainty + diversity |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 43.07 ± 0.74 | **43.76** | 42.95 | 43.62 |
| 12 | 44.23 ± 0.66 | 44.12 | 43.64 | **45.54** |
| 24 | 45.39 ± 0.94 | 45.16 | 44.01 | **47.00** |

The Austin-only model scores **42.51%**. Training with all 87 candidate masks gives **48.49%**.

At budget 24, the combined policy reduces false positive pixels from a random mean of 196,991 to 172,648. It also misses more building pixels, with 39,504 false negatives versus a random mean of 34,969. This trade-off matters if the map will guide a search for unmapped buildings.

The combined policy beats the random mean on **five of seven** held-out tiles. The largest gain is +5.29 percentage points on `vienna5.tif`. Recomputing pooled IoU without that tile reduces the overall gain from +1.61 to +0.64 points. Dropping each tile in turn gives gains ranging from +0.64 to +1.92 points. This is a sensitivity check on one city pair. The random band measures variation in which patches were selected, with geography held fixed.

### Vienna → Austin

Does the winning strategy transfer? A second run swaps the cities and keeps the model, sample sizes, selection rules, pixel budgets and random seeds fixed. This is a follow-up check on the same pair of cities. Each direction has its own held-out test set.

| Austin patches labelled | Random | Uncertainty | Diversity | Uncertainty + diversity |
| ---: | ---: | ---: | ---: | ---: |
| 4 | **26.99 ± 0.68** | 26.93 | 26.16 | 26.94 |
| 12 | 27.88 ± 0.58 | **27.98** | 26.98 | 25.99 |
| 24 | 29.40 ± 0.83 | **29.86** | 28.75 | 27.52 |

The Vienna-only model scores 25.41%. With all 87 Austin candidates it reaches 32.86%. At 24 labels, combining uncertainty with diversity beats the random mean on just one of seven Austin tiles. Its pooled difference from random is −1.87 percentage points before rounding the two IoUs. Omitting any single Austin tile leaves the difference negative. The ranking of policies depends on the target city in this test. These two directions cannot establish why.

Inspect the [reverse split](reports/reverse/patches.csv), [acquisition orders](reports/reverse/orders.csv), [results](reports/reverse/metrics.csv) and [per-tile counts](reports/reverse/tiles.csv).

## Explore the numbers offline

From the repository root, run `python3 -m roofshift.explore` and open `local/roofshift.html`. This step only uses the Python standard library and the included CSVs. The default compares adaptive uncertainty with the fixed uncertainty queue at 24 labels. Swap directions, budgets or strategies to compare active learning with a fixed queue or random selection. Omit a test tile to see how false positives and missed building pixels change. The training seed comparison appears when comparing adaptive and fixed uncertainty on all test tiles.

## Reproduce the experiment

Tested with Python 3.14 on macOS arm64. The downloader uses `curl`. The dataset cache takes about 347 MiB for one direction and 400 MiB for both. After download, the fixed baselines take about two minutes per direction. Replaying all four active learning comparisons in both directions took another 109 seconds on the test machine.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m roofshift.data
python -m roofshift.experiment
python -m roofshift.plot
python -m roofshift.data --reverse
python -m roofshift.experiment --reverse
python -m roofshift.active
python -m roofshift.active_plot
python -m roofshift.sensitivity
python -m roofshift.explore
python -m unittest discover -s tests -v
```

To extend this cache to all four target regions, run `python -m roofshift.transfer_data`, `python -m roofshift.transfer` and `python -m roofshift.transfer_plot`. The two-city cost study runs separately with `python -m roofshift.effort`. Both procedures rely on the original control CSVs included here.

**Shortcuts.** With both datasets cached and the original CSVs in place, run `python -m roofshift.active` to replay the main comparison. The five-seed check runs separately with `python -m roofshift.sensitivity`. For one direction only, use `python -m roofshift.active --target vienna` or `python -m roofshift.active --target austin`. For offline analysis of the checked-in results, run `python -m roofshift.active_plot` to regenerate the figure and print the effect of omitting individual tiles.

Tests cover split leakage, label requests, duplicate picks, first-batch equality, diversity across rounds, mask holes, and agreement between per-tile and pooled scores.

## How the Austin → Vienna replay works

**Fix the geography.** The [sample](reports/patches.csv) comes from the Inria portion of PolyTopoBench. Each 512 × 512 patch belongs to a 5000 × 5000 original tile. Within each tile the sampler skips shifted border patches that could overlap neighbors and takes the lowest SHA-256 hashes of file names.

| Role | City | Catalog split | Original tiles | Patches per tile | Total |
| --- | --- | --- | ---: | ---: | ---: |
| Initial training | Austin | train | 29 | 2 | 58 |
| Candidate pool | Vienna | train | 29 | 3 | 87 |
| Held-out evaluation | Vienna | val | 7 | 6 | 42 |

**Train the source model.** Rasterize the exterior and holes of each footprint separately, then union the buildings. Reduce RGB and masks to 128 × 128 by box averaging and threshold mask occupancy at half. A balanced Extra Trees classifier learns from 384 uniformly sampled pixels per labelled patch. Features include RGB, green contrast, channel range, and local color means and intensity variation over 5 × 5 and 15 × 15 windows. The classifier uses 32 trees, a depth limit of 15, and at least four samples per leaf.

**Rank the pool once.** Each [selection policy](roofshift/selection.py) sees only candidate imagery and Austin model predictions. The existing target annotations simulate a mapper revealing the selected masks. Each budget takes a prefix of the same [ranking](reports/orders.csv).

- **Random** shuffles the pool with seeds 0 through 29.
- **Uncertainty** ranks patches by mean pixel ambiguity, `1 − 2|p − 0.5|`, where `p` is the model's building probability.
- **Diversity** describes a patch by means and standard deviations of RGB and two local texture channels. It standardizes these ten numbers across the pool, starts closest to the centroid and repeatedly selects the patch farthest from its nearest selected neighbor.
- **Combined** (`spread`) starts at maximum uncertainty. At each step it adds the ranks of ambiguity and nearest-selected distance among remaining candidates and picks the largest sum.

**Evaluate.** Refit from scratch on Austin plus the selected Vienna patches. Predict building at probability ≥ 0.5. Sum pixel counts over all 42 held-out patches and compute `TP / (TP + FP + FN)`. The [run scores](reports/metrics.csv) and [per-tile counts](reports/tiles.csv) allow independent recalculation.

## Scope and data credit

A patch costs one unit regardless of the number or complexity of its buildings. Actual annotation time was never measured. The upstream training split already excludes patches without buildings, so this pool underrepresents empty land. Resolution reduction discards fine boundaries. Each test uses just seven original tiles from one city, and nearby geography can still be correlated.

The downloader pins [PolyTopoBench, Liu et al.](https://huggingface.co/datasets/PingL/PolyTopoBench/tree/91319835ea7fcbdad25105cbe90af58258259250/inria) and verifies checksums for both polygon catalogs and the split manifest. Imagery comes from the [Inria Aerial Image Labeling Dataset](https://project.inria.fr/aerialimagelabeling/), Maggiori et al. (2017). Building polygons are PolyTopoBench's aligned and corrected OpenStreetMap derivatives, © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The images and masks stay in the local cache.

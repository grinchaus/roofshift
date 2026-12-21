# RoofShift

A building segmenter trained on aerial images of Austin needs to work in Vienna. If a mapper can label 24 of 87 available patches, which should they pick?

In this retrospective simulation, a batch chosen for both uncertainty and visual diversity reached **47.00% building IoU**. Random batches averaged **45.39%**. Swapping the cities reverses the result. In Austin, the combined policy reached **27.52%**, below the random mean of **29.40%**.

![IoU by label budget and the combined policy’s gain over random on each of seven held-out Vienna tiles](reports/transfer.png)

## Austin → Vienna

Scores are foreground intersection over union in percent. Random selection shows the mean and sample standard deviation over 30 permutations. The other policies use fixed selection rules. All runs share a model seed, a pixel sample per patch and the same test images.

| Vienna patches labelled | Random | Uncertainty | Diversity | Uncertainty + diversity |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 43.07 ± 0.74 | **43.76** | 42.95 | 43.62 |
| 12 | 44.23 ± 0.66 | 44.12 | 43.64 | **45.54** |
| 24 | 45.39 ± 0.94 | 45.16 | 44.01 | **47.00** |

The Austin-only model scores **42.51%**. Training with all 87 candidate masks gives **48.49%**.

At budget 24, the combined policy reduces false positive pixels from a random mean of 196,991 to 172,648. It also misses more building pixels, with 39,504 false negatives versus a random mean of 34,969. This trade-off matters if the map will guide a search for unmapped buildings.

The combined policy beats the random mean on **five of seven** held-out tiles. The largest gain is +5.29 percentage points on `vienna5.tif`. Recomputing pooled IoU without that tile reduces the overall gain from +1.61 to +0.64 points. Dropping each tile in turn gives gains ranging from +0.64 to +1.92 points. This is a sensitivity check on one city pair. The random band measures variation in which patches were selected, with geography held fixed.

## Vienna → Austin

Does the winning strategy transfer? A second run swaps the cities and keeps the model, sample sizes, selection rules, pixel budgets and random seeds fixed. This is a follow-up check on the same pair of cities. Each direction has its own held-out test set.

| Austin patches labelled | Random | Uncertainty | Diversity | Uncertainty + diversity |
| ---: | ---: | ---: | ---: | ---: |
| 4 | **26.99 ± 0.68** | 26.93 | 26.16 | 26.94 |
| 12 | 27.88 ± 0.58 | **27.98** | 26.98 | 25.99 |
| 24 | 29.40 ± 0.83 | **29.86** | 28.75 | 27.52 |

The Vienna-only model scores 25.41%. With all 87 Austin candidates it reaches 32.86%. At 24 labels, combining uncertainty with diversity beats the random mean on just one of seven Austin tiles. Its pooled difference from random is −1.87 percentage points before rounding the two IoUs. Omitting any single Austin tile leaves the difference negative. The ranking of policies depends on the target city in this test. These two directions cannot establish why.

Inspect the [reverse split](reports/reverse/patches.csv), [acquisition orders](reports/reverse/orders.csv), [results](reports/reverse/metrics.csv) and [per-tile counts](reports/reverse/tiles.csv).

## Explore the numbers offline

From the repository root, run `python3 -m roofshift.explore` and open `local/roofshift.html`. This step only uses the Python standard library and the included [per-tile counts](reports/tiles.csv). Swap the cities, change the label budget or remove one test tile to recompute the comparison. Look at false positives and missed pixels to see how the two errors trade off.

## Reproduce the experiment

Tested with Python 3.14 on macOS arm64. The downloader uses `curl`. The dataset cache takes about 347 MiB for one direction and 400 MiB for both. Each direction takes 101 CPU fits and about two minutes on the test machine after download.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m roofshift.data
python -m roofshift.experiment
python -m roofshift.plot
python -m roofshift.data --reverse
python -m roofshift.experiment --reverse
python -m roofshift.explore
python -m unittest discover -s tests -v
```

To inspect the included results offline, skip the data and experiment commands. The plot command reads the CSVs and prints the change after omitting each test tile. Tests check the split, rankings, mask holes, IoU, and agreement between per-tile counts and pooled scores.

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

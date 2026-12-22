# One source, four target regions

Does feedback help an Austin building segmenter adapt outside Vienna? This follow-up holds the source model fixed and replays the same labelling experiment in **Chicago, Kitsap County, Western Tyrol and Vienna**. These are all remaining regions in the Inria portion of PolyTopoBench. Each target starts from the original Austin model, with no transfer of labels between targets.

## Results at 24 labels

At model seed 17, **re-ranking every four labels beat the fixed uncertainty queue and the mean of ten random permutations in all four regions**. The first four columns of scores show building IoU in percent. Random selection includes one sample standard deviation. Differences below use unrounded scores.

| Region | Austin only | Random | Fixed | Active | Active − fixed, pp | Shared picks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chicago | 32.31 | 37.35 ± 0.58 | 39.02 | **40.55** | +1.53 | 19 / 24 |
| Kitsap County | 20.25 | 25.09 ± 0.71 | 28.56 | **29.03** | +0.47 | 21 / 24 |
| Western Tyrol | 21.94 | 28.72 ± 0.41 | 27.91 | **30.14** | +2.23 | 7 / 24 |
| Vienna | 42.51 | 45.40 ± 1.14 | 45.16 | **47.50** | +2.34 | 16 / 24 |

![Gain over fixed and random control queues at 24 labels. Every region retains a positive gain after omitting any one test tile.](../reports/transfer/regions.png)

Removing any single test tile leaves the gains positive. The largest sensitivity appears in Vienna, where the gain over the fixed queue ranges from +0.26 to +2.75 points. In Western Tyrol, only seven of the final 24 patches overlap between queues. In Kitsap County the queues share 21 patches.

**The same metric can improve for different reasons.** In Chicago, re-ranking recovers 7,344 missed building pixels at the cost of 7,713 additional false positives. In Vienna it removes 25,318 false positives while missing 2,129 more building pixels. A map reviewer interested in missed buildings might prefer a different trade-off.

### What if annotation stops earlier?

At four labels both strategies share the same batch. At twelve labels, updating uncertainty helps in two of four regions. In Chicago the random mean still has a small lead over both queues.

| Region | 4 random | 4 fixed and active | 12 random | 12 fixed | 12 active |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chicago | 34.00 | 32.57 | 36.15 | 35.52 | 36.08 |
| Kitsap County | 21.65 | 25.00 | 23.10 | 27.95 | 27.70 |
| Western Tyrol | 26.01 | 26.12 | 27.68 | 27.48 | 29.28 |
| Vienna | 43.19 | 43.76 | 44.01 | 44.12 | 43.82 |

## Protocol

- **Sampling.** One shared set of 58 Austin patches covers 29 source tiles. Each target supplies 87 candidates from 29 train tiles and 42 test patches from seven different validation tiles. The sampler excludes shifted border patches, hashes file names and takes three candidates or six test patches per tile. The same source patches and pixel positions appear in every comparison. See the [manifest](../reports/transfer/patches.csv).
- **Model.** A balanced Extra Trees classifier with 32 trees and seed 17 uses the same [pixel features and rasterisation](../roofshift/features.py) as the original experiment. Each labelled patch contributes 384 pixels sampled once with seed 42. A model predicts a building at probability 0.5 or higher.
- **Fixed uncertainty.** Rank patches once using mean pixel ambiguity, `1 − 2|p − 0.5|`, from the Austin model. Refit from scratch on Austin and the selected prefix at 4, 12 and 24 labels.
- **Active uncertainty.** Commit to four patches, reveal their masks, refit on all labels acquired so far plus Austin, and update ambiguity on the remaining pool. Repeat for six batches. Both policies select the same first four patches.
- **Random control.** Average ten random permutations per region, reusing seeds 0 through 9 and nested prefixes. Fixed and random choices are independent of target masks. Once active selection has finished, decode the masks needed for the precommitted control queues and pass only the current prefix to each fit. The [orders](../reports/transfer/orders.csv) record every choice. The `seed` column identifies the permutation for random runs. Deterministic rows use 0.
- **Evaluation.** Open test images and labels after every model for that region has been fitted. Pool foreground pixel counts over all 42 patches to calculate `TP / (TP + FP + FN)`. The code checks that the Vienna pixel counts on every held-out tile match the earlier experiment for all 37 shared runs. The main [RoofShift results](../README.md) average 30 random draws in Vienna. This comparison uses the first ten in every region.

## Reproduce

From the repository root, use the Python environment described in the [project README](../README.md). The download requires `curl`. Already cached images are validated and reused. Extending an Austin/Vienna cache costs about 290 MiB for 387 new images.

```sh
python -m roofshift.transfer_data
python -m roofshift.transfer
python -m roofshift.transfer_plot
python -m unittest discover -s tests -p 'test_transfer.py' -v
```

The model run took 206 seconds on the development machine after download. The last two commands work offline with the included CSVs. The plot command reports the change after omitting each test tile in turn. Review the [summary](../reports/transfer/summary.csv), [individual runs](../reports/transfer/metrics.csv) or [per-tile counts](../reports/transfer/tiles.csv). CSV scores and differences are fractions. Multiply by 100 for percentages and percentage points.

## Boundaries

Vienna informed the original policy choice. The other three regions provide a follow-up check under the same settings. One source city, one model seed and one split per region limit generalisation. Nearby tiles may be correlated. The random standard deviation describes which patches were selected. The leave-one-tile-out range measures sensitivity to evaluation geography. Neither provides a confidence interval for a new city.

The upstream training split excludes patches without buildings. Its candidate pools therefore underrepresent empty land. Every patch costs one unit regardless of footprint density, shape or labelling time. The comparison measures how far a patch budget goes, without timing human annotation.

Imagery comes from the [Inria Aerial Image Labeling Dataset](https://project.inria.fr/aerialimagelabeling/), Maggiori et al. (2017). [PolyTopoBench](https://huggingface.co/datasets/PingL/PolyTopoBench/tree/91319835ea7fcbdad25105cbe90af58258259250/inria) supplies the catalog and corrected vector building labels, © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Images and masks stay in the local cache.

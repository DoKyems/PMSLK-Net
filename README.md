# PMSLK-Net research data

This repository contains the numerical evidence behind the PMSLK-Net classification experiments, the image split assignments, and the implementation of the proposed architecture and pruning methods. The main BRISC2025 comparison and the common-recipe comparison are in separate files.

## Reproduce the reported comparisons

1. Download the repository and run `python verify_release.py` from its directory. Python 3.9 or later is sufficient for the checksum, split, and numerical checks.
2. Open `brisc_main_model_specific.csv` for the main comparison and `brisc_supp_common.csv` for the supplementary common-recipe comparison. Both include 14 baselines and PMSLK-Net before and after pruning. The model-specific table reports the highest five-seed mean **test accuracy** among the evaluated recipes for each model. The test set therefore also informed recipe ranking. Within each BRISC2025 training run, the saved checkpoint was selected by minimum raw validation cross-entropy.
3. To reaggregate a recipe, group `brisc_recipe_seeds.csv` by `model`, `condition`, and `configuration_id`. Multiply accuracies and macro-F1 scores by 100, then compute the arithmetic mean and sample standard deviation (denominator *n* − 1). Use the same keys in `brisc_recipe_settings.csv` to retrieve the training settings. PMSLK-Net settings refer to the initial training stage. All four PMSLK-Net candidates used 50% pruning for the 9×9 branches, 70% for the 15×15 branches, and fixed-mask retraining with a fresh AdamW optimizer (learning rate 0.0001, weight decay 0, batch size 64).

The seed values for the five-run comparisons were 1, 10, 11, 100, and 110. BRISC2025 used 224×224 RGB inputs scaled to [0, 1], training from scratch, and no augmentation. Early stopping used a five-epoch moving average of validation loss, patience 10, and a maximum of 500 epochs. The validation and test evaluations used FP32. Synthetic-task records have their own experimental protocol.

## Data dictionary

| Files | Contents |
| --- | --- |
| `brisc_recipe_comparison.csv`, `brisc_recipe_seeds.csv`, `brisc_recipe_settings.csv` | Aggregate metrics, 230 seed-level measurements, and optimizer, learning-rate, batch-size, schedule, weight-decay, and precision settings for 46 evaluated recipes. |
| `brisc_main_model_specific.csv`, `brisc_supp_common.csv` | Model-level accuracy and macro-F1 in percent, sample SD across seeds, and parameter counts. Empty retained-position counts mean that no count was reported for that baseline. |
| `brisc_model_specific_contrasts.csv`, `brisc_common_contrasts.csv` | Between-model differences in percentage points, pointwise confidence intervals, two-sided and Holm-adjusted p-values for each comparison family. |
| `brisc_confusion_counts.csv` | BRISC2025 confusion counts by training seed, stage, true class and predicted class. Class IDs follow `split_counts.csv`. Each seed and stage covers the same 894 test images. |
| `common_experiments_seeds.csv` | Common-recipe pruning sweep, architecture ablations, synthetic task, reduced-data and additional dataset results. Filter by `scope`, dataset, model and phase before aggregating. Empty fields are inapplicable to that experiment. |
| `global_pruning_stem_excluded_seeds.csv`, `global_pruning_masks.csv` | Performance and mask allocations for the global pruning comparisons that excluded the stem. |
| `filter_pruning_seeds.csv`, `dense_macs.csv` | Paired filter and weight pruning results at four ratios, physical parameter counts, retained positions, and dense multiply–accumulate counts. `_pct` means percent, `_pp` means percentage points. MACs are operation counts. |
| `transfer_seeds.csv`, `transfer_summary.csv` | Model-specific comparisons on reduced BRISC2025, PMRAM, Imagenette-4, and Imagewoof-4. Follow-up models were trained on the respective datasets. |
| `pbc_seeds.csv`, `pbc_summary.csv` | Separate training and evaluation on the five-class Barcelona PBC maturation subset, including each recorded PMSLK-Net stage. |
| `erf_cohort.csv`, `erf_seeds.csv`, `erf_figure_mean_maps.npz` | Cohort digests and class IDs, per-run ERF areas, and the eight positive-gradient maps used in the main comparison. Each 224×224 array averages the five unit-mass run maps over a shared 128-image cohort. Load with `numpy.load(..., allow_pickle=False)`. Keys combine model and sampling stride. |
| `split_membership.csv`, `split_counts.csv` | SHA-256 of each prepared **image file**, its dataset, partition and class, plus counts by class. One image may recur in distinct reduced-data experiments. |
| `pmslk_model.py`, `weight_pruning.py`, `filter_pruning.py`, `synthetic_data.py` | Canonical single-stem model, selective 50/70 fixed-mask functions, filter compaction, and the synthetic spatial-relation dataset. The implementation modules use PyTorch. The synthetic generator also uses NumPy. |

Accuracy and macro-F1 in seed files are fractions unless the column name states percent. ERF A50, A90, and A95 are percentages of input pixels required to contain the indicated proportion of gradient mass. In `erf_seeds.csv`, the current baseline rows have `recipe_scope=model-specific`. For the proposed model in the main figure, select `model=MSLKNet`, `method=positive` and the `initial` stage from `early_stride2_20260921` or the `matched28` stage from `matched28_20260921`. Other scopes preserve the corresponding comparison protocols. For the canonical four-class architecture call `pmslk_model.get_mslknet()`.

## Obtain the source images

Download the original datasets under the providers' conditions, then use the SHA-256 of the prepared file to match its assignment. Re-encoding an image changes its file digest. File identity detects exact duplicate bytes and does not establish patient-level independence. No source images, patient identifiers, individual prediction lists, or weight checkpoints are distributed here.

| Dataset | Official access and attribution |
| --- | --- |
| BRISC2025 | [Dataset and version](https://doi.org/10.5281/zenodo.17524350) · [Dataset paper](https://www.nature.com/articles/s41597-026-06753-y). The provider's metadata lists CC BY 4.0 and also gives a research/educational-use and commercial-permission notice. Consult the original record for the terms applicable to the images. |
| PMRAM | [Original dataset, version 1](https://data.mendeley.com/datasets/m7w55sw88b/1). Use the attribution and CC BY 4.0 terms listed by the authors. |
| Barcelona PBC | Acevedo et al., [peripheral blood cell images, version 1](https://data.mendeley.com/datasets/snkd93bnjr/1), CC BY 4.0. This study used promyelocytes, myelocytes, metamyelocytes, band neutrophils, and segmented neutrophils. |
| Imagenette-4 and Imagewoof-4 | Four-class subsets of [fastai Imagenette and Imagewoof](https://github.com/fastai/imagenette). See [ImageNet access conditions](https://image-net.org/challenges/LSVRC/2013/2013-downloads.php). Selected classes and split counts are in `split_counts.csv`. |

When citing or reusing data, credit the original providers as well as the relevant study. Terms for source images are set by their providers. This deposit contains derived results and core implementation modules. It is not a checkpoint archive or an end-to-end training environment.

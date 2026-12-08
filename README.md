# PMSLK-Net

Research data and reference code for a shallow multi-scale CNN with selective magnitude pruning. The repository supports verification of the reported results, inspection of the model, and FP32 evaluation of a supplied canonical four-class checkpoint.

## Find a result

| Question | Files |
| --- | --- |
| Which models performed best on BRISC2025? | [Main model-specific comparison](results/brisc2025/brisc_main_model_specific.csv) · [Supplementary common-recipe comparison](results/brisc2025/brisc_supp_common.csv) |
| What settings and seeds produced each result? | [46 training configurations](configs/brisc_recipes.json) · [Recipe settings table](configs/brisc_recipe_settings.csv) · [230 seed-level measurements](results/brisc2025/brisc_recipe_seeds.csv) |
| What changed after pruning or modifying a branch? | [Architecture and pruning experiments](results/ablations/) · [Filter pruning, parameter counts and MACs](results/ablations/filter_pruning_seeds.csv) |
| How was spatial sensitivity measured? | [ERF seed results and mean maps](results/erf/) · [Shared cohort](data/splits/erf_cohort.csv) · [Synthetic task generator and difficulty presets](data/synthetic/) |
| What happened on smaller training sets and other datasets? | [Reduced BRISC2025, PMRAM and natural-image comparisons](results/follow_up/transfer_summary.csv) · [Separate five-class Barcelona PBC experiment](results/follow_up/pbc_summary.csv) |
| Where are dataset access links, split definitions and units? | [Data dictionary and source permissions](docs/data_dictionary.md) · [Split membership and counts](data/splits/) |

## Verify the numbers

Run this from the repository root. The verifier uses the Python standard library.

```shell
python scripts/verify_release.py
```

The verifier checks SHA-256 file digests, partition counts and overlap, seed identities, and both BRISC2025 rankings. It recalculates five-run accuracy and macro-F1 means and sample SDs, confirms confusion-derived metrics for PMSLK-Net, and checks the differences between filter and weight pruning.

The main comparison reports the highest five-seed mean **test accuracy** among each model's evaluated recipes. The test set therefore informed this descriptive ranking. Within each fit, the checkpoint was selected by the lowest raw validation cross-entropy. The supplementary table compares all models under the common recipe. Seed identities were 1, 10, 11, 100 and 110.

## Use the reference code

See [models](models/) for the single 3×3 stride-2 stem, three parallel 3×3, 9×9 and 15×15 branches, selective fixed-mask pruning, and filter compaction. The canonical four-class model has 10,845,028 parameters. At 50/70, weight pruning leaves 4,154,212 unmasked parameter positions. The dense operation count is unchanged. Filter pruning physically removes filters and their corresponding fusion inputs.

Install the libraries in [requirements.txt](requirements.txt) for model or synthetic-data use. To evaluate an existing dense or fixed-mask four-class checkpoint on all 894 test images, point the script at your own files.

```shell
python scripts/evaluate_brisc.py --images /path/to/prepared/images --checkpoint /path/to/state_dict.pt
```

The evaluator matches prepared files to released SHA-256 digests, converts images to RGB, resizes to 224×224 and reports accuracy, macro-F1 and the four-class confusion matrix. Use `--device cuda` for GPU evaluation. For the synthetic task, import `HeterogeneousLesionPairDataset` from `data.synthetic.synthetic_data`. Aggregate ERF maps can be loaded using `numpy.load(path, allow_pickle=False)`.

The release contains derived measurements, prepared-file split identities, recorded settings, and reference implementation modules. Original image access is governed by the [individual providers](docs/data_dictionary.md#obtain-the-source-images). Trained weights, the original image-preparation pipeline, baseline training drivers and per-image predictions are outside this release. File-level split checks do not establish patient-level independence.

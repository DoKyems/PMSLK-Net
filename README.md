# PMSLK-Net

PMSLK-Net combines early multi-scale convolutions with selective magnitude pruning and fixed-mask retraining. This repository accompanies the BRISC2025 experiments and evaluations on PMRAM, Barcelona PBC, Imagenette-4, and Imagewoof-4.

![Network diagram showing the input, single stem, three stages with parallel 3 by 3, 9 by 9 and 15 by 15 kernels, and the classifier](docs/architecture.png)

## Reproduce an experiment

| Task | Start here |
| --- | --- |
| Prepare images and train from scratch | [Training guide](training/README.md) · [Experiment directories](training/experiments/) · [Download the complete training source](training.zip). |
| Choose a fitted checkpoint | [Checkpoint and mask archives](../../releases/tag/repro-v1). The training download includes searchable indices for every seed and stage. |
| Inspect the result without a GPU | Run `python scripts/verify_release.py` from the repository root. |
| Find the source images, access terms and split membership | [Dataset guide](docs/data_dictionary.md) and [split tables](data/splits/). |

## BRISC2025 classification

Five independent training seeds were evaluated on the same 894 test images. The table shows means and sample SDs. For each architecture, the main comparison uses the evaluated recipe with the highest five-seed mean test accuracy. The [common-recipe table](results/brisc2025/brisc_supp_common.csv) reports the controlled comparison.

| Model | Model-specific recipe | Accuracy (%) | Macro-F1 (%) |
| --- | --- | ---: | ---: |
| PMSLK-Net 50/70 | original_adamw_lr1e3_50_70 | 97.90 ± 0.22 | 97.94 ± 0.25 |
| Inception-ResNet-v2 | inception_resnet_v2__rmsprop_tf_lr0p0045_b64_family | 97.16 ± 0.54 | 97.14 ± 0.55 |
| DenseNet-121 | adamw_lr1e4_b32 | 97.11 ± 0.44 | 97.14 ± 0.42 |
| Xception | xception__adam_lr1e3_b32_medical | 96.91 ± 0.94 | 96.97 ± 0.93 |
| ResNet-18 | resnet18__adam_lr1e3_b128_medical | 96.24 ± 0.58 | 96.20 ± 0.59 |
| MobileNetV2 | mobilenetv2__rmsprop_tf_lr0p045_b96_family | 96.00 ± 0.50 | 95.98 ± 0.45 |
| EfficientNet-B0 | efficientnetb0__rmsprop_tf_lr0p0004_b64_family | 95.30 ± 1.29 | 95.25 ± 1.33 |
| Swin-Tiny | swin_tiny | 90.94 ± 0.57 | 90.83 ± 0.56 |
| MobileViTv2-1.0 | original_adamw_lr1e3 | 90.78 ± 1.43 | 90.97 ± 1.38 |
| TinyViT-5M | original_adamw_lr1e3 | 90.34 ± 1.15 | 90.39 ± 1.24 |
| InceptionNeXt-Tiny | original_adamw_lr1e3 | 88.99 ± 2.61 | 88.79 ± 2.75 |
| DeiT-Tiny | deit_tiny_patch16_224 | 88.03 ± 1.30 | 88.11 ± 1.30 |
| SLaK-T | original_adamw_lr1e3 | 86.62 ± 4.54 | 86.92 ± 4.06 |
| ConvNeXt-Pico | convnext_pico | 85.50 ± 0.58 | 85.33 ± 0.69 |
| UniRepLKNet-P | unireplknet_p | 85.21 ± 0.81 | 85.25 ± 0.76 |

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

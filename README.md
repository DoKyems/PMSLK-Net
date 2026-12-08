# PMSLK-Net

**A Pruned Multi-Scale Large-Kernel CNN for Data-Limited Brain Tumor MRI Classification**  
Do-Gyeom Kim and Sung Hoon Jung · Hansung University

[Model](#model) · [BRISC2025 results](#brisc2025-results) · [Experiments](#experiments) · [Reproduce a result](#reproduce-a-result) · [Checkpoint index](training/checkpoints/checkpoint_index.csv)

## Model

PMSLK-Net processes fine detail and the surrounding image region in parallel while feature maps still have high spatial resolution. A single 3 × 3 stride-2 stem feeds three multi-scale stages. Each stage concatenates the outputs of 3 × 3, 9 × 9 and 15 × 15 branches and fuses them with a 1 × 1 convolution.

[![Figure 1. PMSLK-Net architecture, multi-scale block and selective pruning masks](docs/architecture.png)](docs/figures/Figure_1.pdf)

In **PMSLK-Net-50/70**, magnitude pruning removes 50% of the weights in each 9 × 9 tensor and 70% in each 15 × 15 tensor. The 3 × 3 pathways stay dense. Retraining updates the surviving weights under fixed masks. This leaves 4,154,212 unmasked parameter positions in a network with 10,845,028 parameters. [Model implementation](models/pmslk_model.py) · [Weight pruning](models/weight_pruning.py) · [Filter pruning](models/filter_pruning.py)

## BRISC2025 results

Four classes were evaluated on the same 894 test images. The table shows the proposed model, the three highest-scoring baselines by mean accuracy, and PMSLK-Net before pruning. Values are mean ± sample SD across five training seeds.

| Model | Accuracy (%) | Macro-F1 (%) |
| --- | ---: | ---: |
| PMSLK-Net-50/70 | 97.90 ± 0.22 | 97.94 ± 0.25 |
| Inception-ResNet-v2 | 97.16 ± 0.54 | 97.14 ± 0.55 |
| DenseNet-121 | 97.11 ± 0.44 | 97.14 ± 0.42 |
| Xception | 96.91 ± 0.94 | 96.97 ± 0.93 |
| PMSLK-Net before pruning | 95.44 ± 0.66 | 95.42 ± 0.74 |

The main comparison uses each architecture’s evaluated recipe with the highest five-seed mean **test accuracy**. Within each training run, validation loss selects the checkpoint. The supplementary comparison applies the common recipe to all models. [Full comparison with all 14 baselines](results/brisc2025/brisc_main_model_specific.csv) · [Common-recipe comparison](results/brisc2025/brisc_supp_common.csv) · [Optimizer, learning rate and batch size](configs/brisc_recipe_settings.csv) · [Per-seed results](results/brisc2025/brisc_recipe_seeds.csv)

## Experiments

**Pruning.** Figure 4 shows all twelve pruning pairs ordered by retained parameter count. Each shaded segment spans one sample SD on either side of the five-seed mean. At 50/70, unstructured weight pruning retains the original 61.07 G dense MACs per image. Removing whole filters produces a compact network with 4.06 M parameters and 22.78 G dense MACs at the same nominal pruning ratios. [Pruning sweep](results/ablations/common_experiments_seeds.csv) · [Paired filter-pruning results](results/ablations/filter_pruning_seeds.csv)

[![Figure 4. Accuracy, macro-F1 and retained parameter counts across twelve pruning pairs](docs/figures/Figure_4.png)](docs/figures/Figure_4.pdf)

**Additional datasets.** Figure 5 pairs accuracy and macro-F1 for Imagenette-4, PMRAM brain MRI, Imagewoof-4 and the five-stage Barcelona PBC neutrophil maturation task. Models were trained separately on each dataset with the selected BRISC2025 recipes. [MRI and natural-image results](results/follow_up/transfer_summary.csv) · [Barcelona PBC results](results/follow_up/pbc_summary.csv)

[![Figure 5. Accuracy and macro-F1 for the four additional datasets](docs/figures/Figure_5.png)](docs/figures/Figure_5.pdf)

<details>
<summary>Spatial sensitivity and the controlled spatial-relation task · Figures 2 and 3</summary>

[![Figure 2. Effective receptive fields for four architectures at early and later stages](docs/figures/Figure_2.png)](docs/figures/Figure_2.pdf)

Figure 2 compares input sensitivity at two spatial sampling intervals using 128 shared images. A90 is the fraction of input pixels needed to contain 90% of the gradient mass. [Per-seed ERF measurements](results/erf/erf_seeds.csv) · [Aggregate maps](results/erf/erf_figure_mean_maps.npz)

[![Figure 3. Synthetic cue pairs and classification accuracy across cue distances and readouts](docs/figures/Figure_3.png)](docs/figures/Figure_3.pdf)

Figure 3 tests whether shallow models can distinguish spatial relationships between separated cues. The panels vary cue distance, contrast and readout. [Synthetic task and experiment code](training/experiments/synthetic/spatial_relation/)

</details>

| Additional analysis | Code or results |
| --- | --- |
| Branch composition and pruning scope | [Architecture experiments](results/ablations/common_experiments_seeds.csv) · [Global pruning with the stem excluded](results/ablations/global_pruning_stem_excluded_seeds.csv) |
| Reduced training and validation sets | [Split membership](data/splits/split_membership.csv) · [Training code](training/experiments/selected_baseline_transfer_20261119/) · [Seed-level results](results/follow_up/transfer_seeds.csv) |
| Baseline training and recipe sensitivity | [Training guide](training/README.md) · [Experiment directories](training/experiments/) · [Recipe comparison](results/brisc2025/brisc_recipe_comparison.csv) |

## Reproduce a result

**1. Verify the published tables.** Run this from the repository root with Python. The check uses the standard library and can run without a GPU or image downloads.

```shell
python scripts/verify_release.py
```

**2. Prepare the images.** Obtain BRISC2025 from the provider linked in the [data guide](docs/data_dictionary.md). Follow the [installation and preprocessing instructions](training/README.md) using the provider’s original file bytes. The cleaned split contains 3,969 training, 993 validation and 894 test images. The recorded environment used Python 3.13.4, PyTorch 2.11.0, CUDA 12.8 and timm 1.0.26.

**3. Evaluate PMSLK-Net-50/70 for one seed.** From the repository root, use this command to identify the archive and member for seed 1. The checkpoint index retains the historical identifier `MSLKNet` for the single-stem model.

```shell
python training/get_checkpoint.py --experiment main_sweep --model MSLKNet --condition 50/70 --stage retrained --seed 1
```

Download the indicated archive from [GitHub Releases](https://github.com/DoKyems/PMSLK-Net-CMIG/releases) into a local `weights/` directory. The extraction command verifies both the archive and checkpoint digests.

```shell
python training/get_checkpoint.py --experiment main_sweep --model MSLKNet --condition 50/70 --stage retrained --seed 1 --archives weights --output pmslk-50-70-seed1.pt
python scripts/evaluate_brisc.py --images training/data/brisc2025/cleaned_test_dedup_v2/classification_task/test --checkpoint pmslk-50-70-seed1.pt --device cuda --batch-size 32
```

For this checkpoint, the expected output is 894 test images, accuracy 0.978747 and macro-F1 0.979273. The BRISC2025 table above averages five seeds.

**4. Train or evaluate the baselines.** The [training guide](training/README.md) gives the common-recipe training command, model-specific recipe commands, and checkpoint replay for both tables. The five seed IDs are 1, 10, 11, 100 and 110. On the recorded environment, replay of both BRISC2025 comparisons reproduced the stored accuracy and macro-F1 for all 140 baseline entries (14 architectures × 5 seeds × 2 tables). Some entries in the two tables use the same checkpoint.

## Data and weights

The [data dictionary](docs/data_dictionary.md) links the data providers, access terms, split definitions and metric units. The [checkpoint index](training/checkpoints/checkpoint_index.csv) maps an experiment, condition, seed and stage to a release archive. The [archive manifest](training/checkpoints/weight_assets.csv) gives byte counts and SHA-256 digests. For 78 synthetic-task entries, the source inventory retained metrics only. [Checkpoint provenance](training/checkpoints/checkpoint_distribution.csv)

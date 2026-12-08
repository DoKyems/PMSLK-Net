# Training and checkpoint guide

## Installation and BRISC2025 preprocessing

Extract this archive in the root of the code and results repository. Run the following commands from the extracted `training/` directory. The recorded training environment used Windows, Python 3.13.4, PyTorch 2.11.0 with CUDA 12.8 and timm 1.0.26.

```shell
conda create -n medicalaifinal python=3.13.4
conda activate medicalaifinal
python -m pip install -r requirements.txt
python tools/prepare_brisc2025.py --raw-root /path/to/BRISC2025 --apply
```

The input root must contain the provider's original classification_task tree and official manifest. Exact decoded RGB matches within partitions and between development and test are removed before splitting. The published output fingerprint is `97c210041db9e015d2e9c57a8bc1bdfe32971b498b74cd7ff0000ce793369dae`. Counts are 3,969 training, 993 validation and 894 test images. These are image-level partitions. Provider terms and original access links are in the repository's `docs/data_dictionary.md`.

## BRISC2025 training

Common-recipe test inference used batches of 64 for the original ten baselines. The separate FP32 evaluation of MobileNetV2, DenseNet-121, TinyViT-5M and DeiT-Tiny used batches of 32. Model-specific runs use the batch size in their own recipe. For TinyViT-5M seed 110, changing the evaluation batch from 32 to 64 changed one of the 894 predicted labels on the recorded GPU.

| Experiment | Directory or entry point |
| --- | --- |
| All fourteen common-recipe baselines and PMSLK-Net before pruning | `tools/train.py`, `configs/brisc2025.py`, `models/model_zoo.py` |
| Five CNNs with model-specific optimization | `experiments/baseline_cnn_hardware_20261030/`. The Xception Adam condition originates in `baseline_cnn_sensitivity_20261029/`. |
| DenseNet-121 learning-rate and batch-size sensitivity | `experiments/densenet_recipe_sensitivity_20261029/` |
| Eight additional architectures and the two FP32 comparisons | `experiments/baseline_adapted8_20261028/` and `experiments/baseline_precision_fp32_20261028/` |
| PMSLK-Net dense training, 50/70 pruning and fixed-mask retraining | `tools/prune.py`, `tools/retrain.py` and `experiments/pmslk_recipe_sensitivity_20261030/` |
| Architecture, pruning ratio, global-scope and filter ablations | `tools/ablation.py`, `tools/evaluate_main_sweep.py`, `experiments/global_pruning_no_stem_20261031/` and both `filter_pruning*` directories. Released compact-filter channel indices are grouped by pair and seed. |
| Reduced-data and external datasets | `experiments/selected_baseline_transfer_20261119/`, `pmram_replication_20261024/`, `pbc_neutrophil_maturation_20261120/` and `natural_images/` |
| Spatial sensitivity and synthetic task | `tools/analyze_erf*.py`, `experiments/selected_baseline_transfer_20261119/erf.py` and `experiments/synthetic/spatial_relation/` |

```shell
python tools/train.py --models baselines --seeds 1,10,11,100,110
python reproduce_recipe.py densenet_recipe_sensitivity_20261029 --list
python reproduce_recipe.py densenet_recipe_sensitivity_20261029 --recipe adamw_lr1e4_b32 --seed 1 --images data/brisc2025/cleaned_test_dedup_v2/classification_task --output new_runs/densenet-seed-1
```

The first command trains fourteen architectures from scratch under the shared recipe. SLaK-T requires its native CUTLASS extension. On the recorded Windows setup, install the CUDA 12.8 toolkit and the MSVC build tools, then run `python tools/build_slak_cutlass.py --help` for the local build options. Each model-specific run hashes its development and test image manifests, writes a fresh run identity and performs full- and partial-batch optimization preflights before fitting. Use `--preflight-only` with a separate output directory to stop after the preflight. Test image hashes are checked for identity. Validation drives checkpoint selection within the fit.

## Retrieve or verify a checkpoint

The three indices in `checkpoints/` link (1) dataset, model, condition, stage and seed to one archive member, (2) archive names to sizes and SHA-256 digests, and (3) original checkpoint hashes to distributed hashes. Reused weights have a single physical copy. Ten checkpoints have private absolute paths converted to project-relative paths in serialized metadata. Original tensors and all other storage members are preserved. The 78 synthetic rows marked `recorded_metrics_only` have no recorded checkpoint in the source inventory.

```shell
python get_checkpoint.py --model densenet121 --condition densenet_recipe_sensitivity_20261029:adamw_lr1e4_b32 --seed 1
python get_checkpoint.py --model densenet121 --condition densenet_recipe_sensitivity_20261029:adamw_lr1e4_b32 --seed 1 --archives /path/to/downloaded-archives --output densenet-seed1.pt
python replay_baselines.py --archives /path/to/downloaded-archives --index checkpoints/checkpoint_index.csv --images data/brisc2025/cleaned_test_dedup_v2/classification_task --expected ../results/brisc2025/brisc_recipe_seeds.csv --report common-seed1.csv
```

Download only the ZIPs listed by the lookup. To evaluate the manuscript's model-specific comparison, add `--primary ../results/brisc2025/brisc_main_model_specific.csv` to the replay command. The evaluator checks all 894 test-image digests before inference and compares accuracy and macro-F1 with the recorded seed-level metrics. Run from a fresh directory or choose new output file names for independent runs.

## Other datasets

| Dataset | Inputs and preparation |
| --- | --- |
| PMRAM | Place the original archive at `experiments/pmram_replication_20261024/data/downloads/PMRAM_m7w55sw88b_v1_Raw.zip`. Run `python experiments/pmram_replication_20261024/prepare_pmram.py`. Duplicate and cross-dataset checks use decoded pixel hashes. |
| Barcelona PBC | After preparing PMRAM, place `PBC_dataset_normal_DIB.zip` in `experiments/pbc_neutrophil_maturation_20261120/data/`. Run `python experiments/pbc_neutrophil_maturation_20261120/prepare.py`. Five labeled cell maturation stages are selected. Published reference-image hashes for cross-dataset comparison are provided. |
| Imagenette-4 and Imagewoof-4 | Use the provider's extracted `imagenette2` and `imagewoof2` trees in `data/natural_images/raw/`. The class lists and partition procedure are in `experiments/natural_images/config.py` and `preprocess_datasets.py`. |
| Synthetic spatial relations | Generation, fixed seed definitions and the experiment driver are in `experiments/synthetic/spatial_relation/`. |

The study-specific ablation and transfer orchestration scripts refer to prior-stage checkpoints, experiment seals and their recorded directory layout. They are included for inspection alongside the per-experiment recipes. The portable training entry point above covers BRISC2025; a fresh end-to-end training run of each external-data and ablation queue has not been certified.

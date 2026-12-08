import argparse
import json
import math
import os
import re
import shutil
import sys
import traceback
from pathlib import Path
from dataclasses import dataclass
from contextlib import contextmanager
from datetime import datetime, timezone


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import torch.optim as optim
from tqdm import tqdm

from configs import brisc2025 as train_config
from configs import retraining as retrainconfig
from models import (
    get_mslknet,
    get_mslknet_flatten,
    get_mslknet_gmp,
    get_mslknet_maxpooling,
)
from tools import retrain as retrain_utils
from tools import test as test_utils
from tools import train as train_utils
from tools.prune import SELECTIVE_PRUNING_EXCLUDED_PREFIXES
from utils.checkpointing import (
    atomic_json_dump,
    atomic_torch_save,
    load_pruning_masks,
    pruning_mask_path,
    portable_project_path,
    reapply_masks_,
    register_gradient_masks,
    resolve_project_path,
    require_new_outputs,
    save_pruning_masks,
    sha256_file,
    summarize_pruning_masks,
    validate_checkpoint_metadata,
)
from utils.runtime import require_validated_runtime, runtime_provenance, project_source_fingerprint
from utils.ablation_contract import (
    SUBSET_IDENTITY_KEYS,
    global_pruning_amount,
    normalize_ratio_plan,
    ratio_label,
    validate_subset_identity,
)
from utils.amp import (
    amp_is_enabled,
    amp_metadata,
    autocast_context,
    backward_and_step,
    make_grad_scaler,
    require_finite_model_state,
    require_finite_optimizer_state,
    require_finite_tensor,
)


ABLATION_ROOT = train_config.ablation_root
SUMMARY_ROOT = os.path.join(train_config.ablation_results_root, "summaries")
TEST_OUTPUT_ROOT = os.path.join(train_config.ablation_results_root, "test_outputs")
DATA_LIMITED_ROOT = os.path.join(ABLATION_ROOT, "data_limited")
DATA_LIMITED_RESULTS_ROOT = os.path.join(train_config.ablation_results_root, "data_limited")
DATA_LIMITED_SUMMARY_ROOT = os.path.join(DATA_LIMITED_RESULTS_ROOT, "summaries")
DATA_LIMITED_TEST_OUTPUT_ROOT = os.path.join(DATA_LIMITED_RESULTS_ROOT, "test_outputs")
DATA_LIMITED_MODELS = (
    "MSLKNet",
    "inception_resnet_v2",
    "xception",
    "resnet18",
    "densenet121",
)
DATA_LIMITED_FRACTIONS = (0.50, 0.25, 0.10, 0.05)
DATA_LIMITED_SUBSET_SEED = 42


@dataclass(frozen=True)
class AblationSpec:
    key: str
    name: str
    description: str
    kernels: tuple
    pruning_mode: str
    global_target_kernels: tuple = None
    excluded_pruning_prefixes: tuple = ()


ABLATION_SPECS = {
    "maxpooling": AblationSpec(
        key="maxpooling",
        name="MSLKNet_maxpooling",
        description="Replace stride-2 projection transitions with max pooling",
        kernels=(3, 9, 15),
        pruning_mode="selective",
        excluded_pruning_prefixes=("stem.",),
    ),
    "flatten": AblationSpec(
        key="flatten",
        name="MSLKNet_flatten",
        description=(
            "Replace GAP with direct spatial flattening while preserving "
            "the proposed stride-downsampling feature extractor"
        ),
        kernels=(3, 9, 15),
        pruning_mode="selective",
        excluded_pruning_prefixes=("stem.",),
    ),
    "gmp": AblationSpec(
        key="gmp",
        name="MSLKNet_GMP",
        description=(
            "Replace GAP with global max pooling while preserving "
            "the proposed stride-downsampling feature extractor"
        ),
        kernels=(3, 9, 15),
        pruning_mode="selective",
        excluded_pruning_prefixes=("stem.",),
    ),
    "no15": AblationSpec(
        key="no15",
        name="MSLKNet_no_15x15_branch",
        description=(
            "Preserve the proposed single 3x3 stem, but remove the "
            "15x15 branch from every MSLK stage; stage branches use 3x3 + 9x9"
        ),
        kernels=(3, 9),
        pruning_mode="kernel",
        excluded_pruning_prefixes=("stem.",),
    ),
    "no9": AblationSpec(
        key="no9",
        name="MSLKNet_no_9x9_branch",
        description=(
            "Preserve the proposed single 3x3 stem, but remove the "
            "9x9 branch from every MSLK stage; stage branches use 3x3 + 15x15"
        ),
        kernels=(3, 15),
        pruning_mode="kernel",
        excluded_pruning_prefixes=("stem.",),
    ),
    "no3": AblationSpec(
        key="no3",
        name="MSLKNet_no_3x3_branch",
        description=(
            "Preserve the proposed single 3x3 stem, but remove the "
            "3x3 branch from every MSLK stage; stage branches use 9x9 + 15x15"
        ),
        kernels=(9, 15),
        pruning_mode="kernel",
        excluded_pruning_prefixes=("stem.",),
    ),
    "with21": AblationSpec(
        key="with21",
        name="MSLKNet_with_21x21_branch",
        description=(
            "Preserve the proposed single 3x3 stem, but add a 21x21 "
            "branch to every MSLK stage; stage branches use 3/9/15/21"
        ),
        kernels=(3, 9, 15, 21),
        pruning_mode="kernel",
        excluded_pruning_prefixes=("stem.",),
    ),
    "global_conv_all": AblationSpec(
        key="global_conv_all",
        name="MSLKNet_global_pruning_all_convs",
        description=(
            "Use the proposed MSLKNet dense checkpoints and apply one global "
            "pruning threshold over all Conv2d weights"
        ),
        kernels=(3, 9, 15),
        pruning_mode="global",
    ),
    "global_spatial_3_9_15": AblationSpec(
        key="global_spatial_3_9_15",
        name="MSLKNet_global_pruning_spatial_3_9_15",
        description=(
            "Use the proposed MSLKNet dense checkpoints and apply one global "
            "threshold over every 3x3/9x9/15x15 convolution, including the "
            "input projection"
        ),
        kernels=(3, 9, 15),
        pruning_mode="global",
        global_target_kernels=(3, 9, 15),
    ),
}


# Historical stem-included keys remain explicit options with their original identity.
HISTORICAL_GLOBAL_RATIO_PLAN = {'global_conv_all': [{'ratios': {'global': 0.617199330517253}, 'global_scope': 'conv_all', 'global_prune_count': 6690816}], 'global_spatial_3_9_15': [{'ratios': {'global': 0.6284184046092672}, 'global_scope': 'spatial_3_9_15', 'global_prune_count': 6690816}]}
ABLATION_SPECS.update({
    "global_conv_all_no_stem": AblationSpec(
        key="global_conv_all_no_stem",
        name="MSLKNet_global_pruning_all_convs_no_stem",
        description="Global threshold over all non-stem Conv2d weights; the stem remains dense and trainable",
        kernels=(3, 9, 15), pruning_mode="global",
        excluded_pruning_prefixes=("stem.",),
    ),
    "global_spatial_3_9_15_no_stem": AblationSpec(
        key="global_spatial_3_9_15_no_stem",
        name="MSLKNet_global_pruning_spatial_3_9_15_no_stem",
        description="Global threshold over non-stem 3x3/9x9/15x15 convolutions; stem and 1x1 fusion stay dense",
        kernels=(3, 9, 15), pruning_mode="global",
        global_target_kernels=(3, 9, 15), excluded_pruning_prefixes=("stem.",),
    ),
})
with open(Path(__file__).resolve().parents[1] / "configs/paper_ablation_ratios.json", encoding="utf-8") as _ratio_stream:
    _current_ratio_plan = json.load(_ratio_stream)
    CURRENT_PAPER_ABLATION_KEYS = tuple(_current_ratio_plan)
    DEFAULT_RATIO_PLAN = normalize_ratio_plan(
        {**HISTORICAL_GLOBAL_RATIO_PLAN, **_current_ratio_plan}, ABLATION_SPECS, list(ABLATION_SPECS)
    )


ABLATION_ORDER = [
    "maxpooling",
    "flatten",
    "gmp",
    "no15",
    "no9",
    "no3",
    "with21",
    "global_conv_all_no_stem",
    "global_spatial_3_9_15_no_stem",
]

NON_STEM_ABLATION_ORDER = list(ABLATION_ORDER)


class AblationMSLKBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernels, proj_stride=1):
        super().__init__()
        if out_channels % len(kernels) != 0:
            raise ValueError(
                f"out_channels ({out_channels}) must be divisible by branch count ({len(kernels)})"
            )

        self.kernels = tuple(kernels)
        branch_channels = out_channels // len(kernels)
        self.branches = nn.ModuleDict()
        for kernel_size in self.kernels:
            if kernel_size % 2 == 0:
                raise ValueError(f"Only odd kernel sizes are supported, got {kernel_size}")
            self.branches[str(kernel_size)] = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    branch_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    bias=False,
                ),
                nn.BatchNorm2d(branch_channels),
                nn.GELU(),
            )

        self.proj = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=proj_stride, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.final_act = nn.GELU()

    def forward(self, x):
        x_concat = torch.cat([self.branches[str(k)](x) for k in self.kernels], dim=1)
        return self.final_act(self.proj(x_concat))


class AblationMSLKNet(nn.Module):
    def __init__(self, num_classes=4, kernels=(3, 9, 15), layers=None, model_name="MSLKNet_ablation"):
        super().__init__()
        if layers is None:
            layers = [1, 1, 1]

        self.kernels = tuple(kernels)
        self.model_name = model_name
        kernel_label = "_".join(str(kernel) for kernel in self.kernels)
        self.architecture_variant = (
            f"fixed_single_3x3_input_stage_branches_{kernel_label}_v1"
        )
        full_dims = [96, 192, 384, 768]
        self.dims = full_dims[:len(layers)]

        # Kernel-branch ablations must differ from the proposed model only in
        # the Stage 1-3 branch set. Keep the proposed input projection fixed.
        self.stem = nn.Sequential(
            nn.Conv2d(3, self.dims[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.dims[0]),
            nn.GELU(),
        )

        self.stages = nn.ModuleList()
        in_ch = self.dims[0]
        for stage_idx, out_ch in enumerate(self.dims):
            stage_blocks = []
            for block_idx in range(layers[stage_idx]):
                proj_stride = 2 if stage_idx > 0 and block_idx == 0 else 1
                stage_blocks.append(AblationMSLKBlock(in_ch, out_ch, self.kernels, proj_stride=proj_stride))
                in_ch = out_ch
            self.stages.append(nn.Sequential(*stage_blocks))

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.dims[-1], num_classes)
        print(f"Build {self.model_name}: stride ablation, kernels={self.kernels}, layers={layers}, dims={self.dims}")

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def build_ablation_model(spec, num_classes=None):
    if num_classes is None:
        num_classes = train_config.num_classes
    if spec.pruning_mode == "global":
        return get_mslknet(num_classes=num_classes, layers=[1, 1, 1])
    if spec.key == "flatten":
        return get_mslknet_flatten(
            num_classes=num_classes,
            layers=[1, 1, 1],
            input_size=train_config.image_size,
        )
    if spec.key == "gmp":
        return get_mslknet_gmp(
            num_classes=num_classes,
            layers=[1, 1, 1],
        )
    if spec.key == "maxpooling":
        return get_mslknet_maxpooling(num_classes=num_classes, layers=[1, 1, 1])
    return AblationMSLKNet(
        num_classes=num_classes,
        kernels=spec.kernels,
        layers=[1, 1, 1],
        model_name=spec.name,
    )


def ensure_output_dirs():
    for path in [
        ABLATION_ROOT,
        SUMMARY_ROOT,
        TEST_OUTPUT_ROOT,
        DATA_LIMITED_ROOT,
        DATA_LIMITED_SUMMARY_ROOT,
        DATA_LIMITED_TEST_OUTPUT_ROOT,
    ]:
        os.makedirs(path, exist_ok=True)


def sync_retrain_dataset_paths():
    missing = [
        path
        for path in (retrainconfig.train_dir, retrainconfig.test_dir)
        if not os.path.exists(path)
    ]
    if not missing:
        return

    if not os.path.exists(train_config.train_dir):
        raise FileNotFoundError(
            "Retraining train_dir does not exist and config.train_dir fallback also does not exist:\n"
            f"  retrainconfig.train_dir={retrainconfig.train_dir}\n"
            f"  config.train_dir={train_config.train_dir}"
        )
    if not os.path.exists(train_config.test_dir):
        raise FileNotFoundError(
            "Retraining test_dir does not exist and config.test_dir fallback also does not exist:\n"
            f"  retrainconfig.test_dir={retrainconfig.test_dir}\n"
            f"  config.test_dir={train_config.test_dir}"
        )

    print("\n[Data] retrainconfig dataset path not found; using current config.py BRISC paths.")
    print(f"  train_dir: {train_config.train_dir}")
    print(f"  test_dir : {train_config.test_dir}")
    retrainconfig.train_dir = train_config.train_dir
    retrainconfig.test_dir = train_config.test_dir
    retrain_utils.config.train_dir = train_config.train_dir
    retrain_utils.config.test_dir = train_config.test_dir


def sanitize_label(value):
    text = str(value)
    text = re.sub(r'[<>:"/\\|?*]+', "_", text)
    text = re.sub(r"\s+", "_", text).strip("._")
    return text or "unknown"


def ratio_to_label(ratios, mode, global_scope=None, global_prune_count=None):
    return ratio_label(ratios, mode, global_scope, global_prune_count)


def parse_seed_input(seed_input):
    text = (seed_input or "").strip()
    if not text or text.lower() == "all":
        return [1, 10, 11, 100, 110]

    seeds = []
    invalid = []
    for part in (value for value in re.split(r"[,\s]+", text) if value):
        if "-" in part:
            try:
                start, end = map(int, part.split("-", 1))
                if start > end:
                    raise ValueError
                seeds.extend(range(start, end + 1))
            except ValueError:
                invalid.append(part)
        elif part.isdigit():
            seeds.append(int(part))
        else:
            invalid.append(part)
    if invalid:
        raise ValueError("Invalid seed selection: " + ", ".join(invalid))
    if not seeds:
        raise ValueError("No seeds were selected.")
    return sorted(set(seeds))


def parse_percent(value):
    text = str(value).strip().replace("%", "")
    if not text:
        raise ValueError("Empty pruning ratio")
    ratio = float(text)
    if ratio > 1.0:
        ratio /= 100.0
    if not (0.0 <= ratio < 1.0):
        raise ValueError(f"Pruning ratio must satisfy 0 <= ratio < 1, got {value}")
    return ratio


def parse_single_ratio_list(text):
    ratios = []
    for part in (text or "").replace(",", " ").split():
        ratios.append(parse_percent(part))
    return ratios


def parse_pair_ratio_list(text, first_kernel, second_kernel):
    combos = []
    for raw_part in (text or "").split():
        part = raw_part.strip()
        if not part:
            continue
        if "," in part or "/" in part or ":" in part:
            pieces = re.split(r"[,/:]+", part)
        elif len(part) == 4 and part.isdigit():
            pieces = [part[:2], part[2:]]
        else:
            raise ValueError(
                f"Invalid pruning pair '{part}'. Use formats like 7080 or 70,80."
            )
        if len(pieces) != 2:
            raise ValueError(f"Invalid pruning pair '{part}'. Expected 2 pruning ratios.")
        combos.append({
            first_kernel: parse_percent(pieces[0]),
            second_kernel: parse_percent(pieces[1]),
        })
    return combos


def parse_triplet_ratio_list(text):
    combos = []
    for raw_part in (text or "").split():
        part = raw_part.strip()
        if not part:
            continue
        if "," in part or "/" in part or ":" in part:
            pieces = re.split(r"[,/:]+", part)
        elif len(part) == 6 and part.isdigit():
            pieces = [part[:2], part[2:4], part[4:]]
        else:
            raise ValueError(
                f"Invalid 21x21 triplet '{part}'. Use formats like 608090 or 60,80,90."
            )
        if len(pieces) != 3:
            raise ValueError(f"Invalid 21x21 triplet '{part}'. Expected 3 pruning ratios.")
        combos.append({9: parse_percent(pieces[0]), 15: parse_percent(pieces[1]), 21: parse_percent(pieces[2])})
    return combos


def parse_ablation_selection(selection_input):
    selection_input = (selection_input or "").strip().lower()
    ordered = list(ABLATION_ORDER)
    number_map = {
        str(index): key
        for index, key in enumerate(ABLATION_ORDER, start=1)
    }
    alias_map = {
        "maxpooling": "maxpooling",
        "maxpool": "maxpooling",
        "flatten": "flatten",
        "mslknet_flatten": "flatten",
        "mslknet-flatten": "flatten",
        "gmp": "gmp",
        "globalmax": "gmp",
        "global_max": "gmp",
        "mslknet_gmp": "gmp",
        "mslknet-gmp": "gmp",
        "single_scale_input": "single_scale_input",
        "single-scale-input": "single_scale_input",
        "singlescale_input": "single_scale_input",
        "mslknet_single_scale_input": "single_scale_input",
        "remove15": "no15",
        "remove_15": "no15",
        "no15": "no15",
        "no_15": "no15",
        "remove9": "no9",
        "remove_9": "no9",
        "no9": "no9",
        "no_9": "no9",
        "remove3": "no3",
        "remove_3": "no3",
        "no3": "no3",
        "no_3": "no3",
        "21": "with21",
        "with21": "with21",
        "add21": "with21",
        "four": "with21",
        "global": "global_conv_all_no_stem",
        "allconv": "global_conv_all_no_stem",
        "all_conv": "global_conv_all_no_stem",
        "conv_all": "global_conv_all_no_stem",
        "globalallconv": "global_conv_all_no_stem",
        "global_allconv": "global_conv_all_no_stem",
        "global-allconv": "global_conv_all_no_stem",
        "global_conv_all": "global_conv_all",
        "global-conv-all": "global_conv_all",
        "spatial": "global_spatial_3_9_15_no_stem",
        "branch": "global_spatial_3_9_15_no_stem",
        "spatialbranch": "global_spatial_3_9_15_no_stem",
        "spatial_branch": "global_spatial_3_9_15_no_stem",
        "globalspatial": "global_spatial_3_9_15_no_stem",
        "global_spatial": "global_spatial_3_9_15_no_stem",
        "global-spatial": "global_spatial_3_9_15_no_stem",
        "global_spatial_3_9_15": "global_spatial_3_9_15",
        "global-spatial-3-9-15": "global_spatial_3_9_15",
        "global_conv_all_no_stem": "global_conv_all_no_stem",
        "global_spatial_3_9_15_no_stem": "global_spatial_3_9_15_no_stem",
    }
    if selection_input in ("", "all"):
        return ordered
    if selection_input in ("non_stem", "non-stem", "other", "others"):
        return list(NON_STEM_ABLATION_ORDER)

    selected = []
    invalid = []
    for part in re.split(r"[,\s]+", selection_input):
        if not part:
            continue
        key = number_map.get(part) or alias_map.get(part)
        if key in ABLATION_SPECS and key not in selected:
            selected.append(key)
        elif key not in ABLATION_SPECS:
            invalid.append(part)
    if invalid:
        raise ValueError("Unknown ablation selection: " + ", ".join(invalid))
    return selected


def copy_ratio_specs(ratio_specs):
    copied = []
    for ratio_spec in ratio_specs:
        item = {"ratios": dict(ratio_spec["ratios"])}
        if "global_scope" in ratio_spec:
            item["global_scope"] = ratio_spec["global_scope"]
        if "global_prune_count" in ratio_spec:
            item["global_prune_count"] = ratio_spec["global_prune_count"]
        copied.append(item)
    return copied


def default_ratio_labels(key):
    spec = ABLATION_SPECS[key]
    if not DEFAULT_RATIO_PLAN.get(key):
        return ["custom required"]
    return [
        ratio_to_label(r["ratios"], spec.pruning_mode, global_scope=r.get("global_scope"), global_prune_count=r.get("global_prune_count"))
        for r in DEFAULT_RATIO_PLAN[key]
    ]


@contextmanager
def _record_run_status(metadata_path, identity):
    """Keep partial/failed runs distinguishable even when a best checkpoint exists."""
    started = datetime.now(timezone.utc).isoformat()
    state = {**identity, "run_status": "running", "started_at_utc": started}
    atomic_json_dump(state, metadata_path)
    try:
        yield
        with open(metadata_path, encoding="utf-8") as handle:
            completed = json.load(handle)
        if completed.get("successful_optimizer_steps", 0) <= 0 or completed.get("best_epoch", 0) <= 0:
            raise RuntimeError("No valid optimizer updates / selected checkpoint to complete")
        completed.update({"run_status": "completed", "started_at_utc": started,
                          "finished_at_utc": datetime.now(timezone.utc).isoformat()})
        atomic_json_dump(completed, metadata_path)
    except BaseException as exc:
        if os.path.isfile(metadata_path):
            with open(metadata_path, encoding="utf-8") as handle:
                state = json.load(handle)
        state.update({"run_status": "failed", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                      "failure": {"type": type(exc).__name__, "message": str(exc)}})
        atomic_json_dump(state, metadata_path)
        raise


def _validate_requested_pruning_metadata(metadata, ratio_spec, spec=None):
    _require_current_source_fingerprint(metadata, "pruning")
    source_checkpoint = resolve_project_path(metadata["source_checkpoint"])
    source_metadata_path = source_checkpoint.parent / "training_metadata.json"
    if metadata.get("source_metadata_sha256") != sha256_file(source_metadata_path):
        raise ValueError("Dense predecessor metadata bytes changed after pruning")
    expected = {str(k): v for k, v in ratio_spec["ratios"].items()}
    if metadata.get("ratios") != expected:
        raise ValueError("Pruned predecessor did not record the requested exact ratios")
    if "global_prune_count" in ratio_spec:
        if type(metadata.get("global_prune_count")) is not int or metadata["global_prune_count"] != ratio_spec["global_prune_count"]:
            raise ValueError("Pruned predecessor has a different exact global removal count")
        if metadata.get("global_scope") != ratio_spec.get("global_scope"):
            raise ValueError("Pruned predecessor has a different global scope")
        global_pruning_amount(ratio_spec, metadata.get("global_target_weights"))
    for status_key in ("run_status", "training_status"):
        if status_key in metadata and metadata[status_key] != "completed":
            raise ValueError("Predecessor is incomplete or failed")


def _require_completed_status(metadata):
    for key in ("training_status", "run_status", "status"):
        if key in metadata and metadata[key] != "completed":
            raise ValueError(f"Cannot evaluate an incomplete/failed run: {key}={metadata[key]}")


def _require_current_source_fingerprint(metadata, context):
    if metadata.get("source_fingerprint") != project_source_fingerprint():
        raise ValueError(f"{context}: recorded source fingerprint differs from the current frozen pipeline; historical provenance cannot be relabelled")


def _validate_masks_against_plan(model, masks, ratio_spec, spec=None):
    global_mode = spec is not None and spec.pruning_mode == "global"
    kernels = spec.global_target_kernels if global_mode else tuple(ratio_spec["ratios"])
    excluded = spec.excluded_pruning_prefixes if spec else SELECTIVE_PRUNING_EXCLUDED_PREFIXES
    targets = collect_named_target_conv_modules(model, target_kernels=kernels, excluded_prefixes=excluded)
    expected_names = {f"{name}.weight" for name, _ in targets}
    if set(masks) != expected_names:
        raise ValueError("Pruning mask tensor set does not match the requested scope")
    removed, total = 0, 0
    for name, module in targets:
        mask = masks[f"{name}.weight"]
        if not bool(((mask == 0) | (mask == 1)).all().item()):
            raise ValueError(f"Pruning mask is not binary: {name}")
        count = int((mask == 0).sum().item())
        if not global_mode and count != round(ratio_spec["ratios"][module.kernel_size[0]] * mask.numel()):
            raise ValueError(f"Per-tensor pruning count does not match the requested ratio: {name}")
        removed += count
        total += mask.numel()
    if global_mode:
        amount = global_pruning_amount(ratio_spec, total)
        expected_count = amount if type(amount) is int else round(amount * total)
        if removed != expected_count:
            raise ValueError("Global masks do not contain the requested exact removal count")


def _validate_global_dense_source(checkpoint_path, source_metadata, seed):
    """Validate canonical imported evidence without rewriting its historical identity."""
    from pathlib import Path
    from utils import submission_contract as contract
    expected_path = Path(PROJECT_ROOT) / "outputs/brisc2025/checkpoints/proposed_model/MSLKNet/trained" / f"seed_{seed}" / "best_model_MSLKNet.pt"
    if Path(checkpoint_path).resolve() != expected_path.resolve():
        raise ValueError("Global ablations reuse only the canonical validated dense checkpoint for that seed")
    with open(os.path.join(PROJECT_ROOT, "configs/submission_protocol.json"), encoding="utf-8") as handle:
        protocol = json.load(handle)
    with open(os.path.join(PROJECT_ROOT, contract.SPLIT_AUDIT), encoding="utf-8") as handle:
        audit = json.load(handle)
    train_loader, val_loader, loader = train_utils.get_loaders(loader_seed=seed, return_metadata=True)
    current = audit["fingerprint_candidates"]["relative"]
    legacy = audit["fingerprint_candidates"]["relative_no_bytes"]
    contract.validate_loader_values(loader, protocol, current)
    contract._verify_split_membership(train_loader, val_loader, audit)
    contract.validate_record_values(source_metadata, protocol, loader, {current, legacy}, seed=seed, stage="trained")
    with torch.serialization.safe_globals([
        np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType,
        np.dtypes.Float32DType, np.dtypes.Int64DType,
    ]):
        history = torch.load(expected_path.parent / "train_val_metrics.pt", map_location="cpu", weights_only=True)
    contract.validate_history_values(history, source_metadata)
    return {**{key: loader[key] for key in SUBSET_IDENTITY_KEYS},
            "source_split_migration_evidence": contract.SPLIT_AUDIT,
            "source_split_membership_evidence": contract.SPLIT_MEMBERSHIP,
            "source_historical_code_identity": "recorded only; absent historical source fields are not reconstructed"}


def run_ablation_training(spec, seed, overwrite=False):
    if spec.pruning_mode == "global":
        print(
            f"\nSKIP training for {spec.name} seed={seed}: "
            "global pruning ablation uses existing MSLKNet trained checkpoints."
        )
        return None

    print(f"\n{'='*70}")
    print(f"   Ablation Training: {spec.name:<30} Seed: {seed}")
    print(f"{'='*70}")
    train_utils.set_seed(seed)

    save_sub = os.path.join(ABLATION_ROOT, spec.name, "trained", f"seed_{seed}")
    best_checkpoint = os.path.join(save_sub, f"best_model_{spec.name}.pt")
    metrics_path = os.path.join(save_sub, "train_val_metrics.pt")
    metadata_path = os.path.join(save_sub, "training_metadata.json")
    require_new_outputs(
        (best_checkpoint, metrics_path, metadata_path),
        overwrite=overwrite,
        operation=f"ablation training ({spec.name}, seed={seed})",
    )
    os.makedirs(save_sub, exist_ok=True)
    with _record_run_status(metadata_path, {"model_name": spec.name, "seed": int(seed)}):

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
        amp_requested = bool(getattr(train_config, "use_amp", True))
        amp_init_scale = float(getattr(train_config, "amp_init_scale", 128.0))
        scaler = make_grad_scaler(device, amp_requested, amp_init_scale)
        amp_enabled = amp_is_enabled(device, amp_requested)
        print(
            "Training precision: "
            + (
                f"CUDA AMP FP16 (FP32 master weights, initial scale={amp_init_scale:g})"
                if amp_enabled
                else "FP32"
            )
        )

        train_dl, val_dl, loader_metadata = train_utils.get_loaders(
            loader_seed=seed,
            return_metadata=True,
        )
        model = build_ablation_model(spec, train_config.num_classes).to(device)
        optimizer = optim.AdamW(
            model.parameters(),
            lr=train_config.learning_rate,
            weight_decay=train_config.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        best_loss = float("inf")
        best_epoch = 0
        best_val_accuracy = 0.0
        patience = 10
        window = 5
        patience_counter = 0
        val_losses = []
        best_moving_avg = float("inf")
        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        successful_optimizer_steps = 0
        overflow_skipped_steps = 0

        print(f"\n{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Status':<10}")
        print(f"{'-'*70}")

        require_finite_model_state(model, "initial training state")
        for ep in range(train_config.epochs):
            steps_before_epoch = successful_optimizer_steps
            model.train()
            run_loss = 0.0
            correct = 0
            total = 0
            pbar = tqdm(train_dl, desc="Batch Progress", leave=False, ncols=80)
            for x, y in pbar:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                with autocast_context(device, amp_enabled):
                    out = model(x)
                    loss = criterion(out, y)
                require_finite_tensor(out, "training logits")
                require_finite_tensor(loss, "training loss")
                step_result = backward_and_step(loss, optimizer, scaler)
                if step_result.succeeded:
                    successful_optimizer_steps += 1
                else:
                    overflow_skipped_steps += 1
                run_loss += loss.item() * y.size(0)
                correct += (out.argmax(1) == y).sum().item()
                total += y.size(0)

            if total == 0 or successful_optimizer_steps == steps_before_epoch:
                raise FloatingPointError("Epoch completed with no successful optimizer steps")
            require_finite_optimizer_state(optimizer)
            require_finite_model_state(model, "post-training state")
            train_loss = run_loss / total
            train_acc = correct / total
            val_loss, val_acc = train_utils.compute_metrics(model, val_dl, device)
            require_finite_model_state(model, "post-validation state")
            if not all(math.isfinite(v) for v in (train_loss, train_acc, val_loss, val_acc)):
                raise FloatingPointError("Non-finite epoch metrics")

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            atomic_torch_save(history, metrics_path)
            val_losses.append(val_loss)

            status = "Best" if val_loss < best_loss else ""
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = ep + 1
                best_val_accuracy = val_acc
                atomic_torch_save(model.state_dict(), best_checkpoint)

            print(f"{ep+1:<8} {train_loss:<12.4f} {train_acc:<12.4f} {val_loss:<12.4f} {val_acc:<12.4f} {status:<10}")

            if len(val_losses) >= window:
                moving_avg = pd.Series(val_losses).rolling(window=window).mean().iloc[-1]
                if moving_avg < best_moving_avg:
                    best_moving_avg = moving_avg
                    patience_counter = 0
                else:
                    patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {ep + 1}")
                    break

        print(f"{'-'*70}")
        print(f"Best Val Loss: {best_loss:.4f} at Epoch {best_epoch}")
        print(f"Saved under: {save_sub}")
        atomic_json_dump(
            {
                **loader_metadata,
                **train_utils.initialization_metadata(),
                **amp_metadata(device, amp_requested, scaler, amp_init_scale),
                "successful_optimizer_steps": int(successful_optimizer_steps),
                "amp_overflow_skipped_steps": int(overflow_skipped_steps),
                "model_name": spec.name,
                "model_type": spec.name,
                "architecture_variant": getattr(
                    model, "architecture_variant", spec.name
                ),
                "pipeline_role": "ablation",
                "ablation_key": spec.key,
                "seed": int(seed),
                "epochs": int(train_config.epochs),
                "batch_size": int(train_config.batch_size),
                "learning_rate": float(train_config.learning_rate),
                "weight_decay": float(train_config.weight_decay),
                "best_epoch": int(best_epoch),
                "epochs_completed": int(len(history["train_loss"])),
                "best_validation_loss": float(best_loss),
                "best_validation_accuracy": float(best_val_accuracy),
                "output_checkpoint": portable_project_path(best_checkpoint),
                "output_checkpoint_sha256": sha256_file(best_checkpoint),
            },
            metadata_path,
        )
        return save_sub


def get_trained_checkpoint_path(spec, seed):
    if spec.pruning_mode == "global":
        return os.path.join(
            train_config.trained_model_dir("MSLKNet"),
            f"seed_{seed}",
            "best_model_MSLKNet.pt",
        )
    return os.path.join(ABLATION_ROOT, spec.name, "trained", f"seed_{seed}", f"best_model_{spec.name}.pt")


def is_excluded_pruning_module(module_name, excluded_prefixes=()):
    return any(module_name.startswith(prefix) for prefix in excluded_prefixes)


def collect_target_conv_modules(
    model,
    target_kernels=None,
    excluded_prefixes=(),
):
    return [
        module
        for _, module in collect_named_target_conv_modules(
            model,
            target_kernels=target_kernels,
            excluded_prefixes=excluded_prefixes,
        )
    ]


def collect_named_target_conv_modules(
    model,
    target_kernels=None,
    excluded_prefixes=(),
):
    modules = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and not is_excluded_pruning_module(
            name, excluded_prefixes
        ):
            is_target_square_kernel = any(
                module.kernel_size == (kernel, kernel)
                for kernel in (target_kernels or ())
            )
            if target_kernels is None or is_target_square_kernel:
                modules.append((name, module))
    return modules


def verify_pruned_parameters(
    model,
    target_kernels=None,
    excluded_prefixes=(),
):
    target_total = 0
    target_nonzero = 0
    for module in collect_target_conv_modules(
        model,
        target_kernels=target_kernels,
        excluded_prefixes=excluded_prefixes,
    ):
        weight = module.weight.data
        target_total += weight.numel()
        target_nonzero += (weight != 0).sum().item()

    if target_total > 0:
        target_zero = target_total - target_nonzero
        sparsity = 100.0 * target_zero / target_total
        label = "all Conv2d" if target_kernels is None else ", ".join(f"{k}x{k}" for k in target_kernels)
        print(f" -> Target weights ({label}): {target_total:,}")
        print(f" -> Non-zero parameters: {target_nonzero:,}")
        print(f" -> Zero parameters: {target_zero:,}")
        print(f" -> Realized target sparsity: {sparsity:.2f}%")

    full_total = sum(p.numel() for p in model.parameters())
    full_nonzero = sum((p != 0).sum().item() for p in model.parameters())
    print(f" [Whole model] Total parameters: {full_total:,} | Non-zero: {full_nonzero:,}")


def run_ablation_pruning(spec, seed, ratio_spec, overwrite=False, source_checkpoint=None):
    ratio_label = ratio_to_label(
        ratio_spec["ratios"],
        spec.pruning_mode,
        global_scope=ratio_spec.get("global_scope"),
        global_prune_count=ratio_spec.get("global_prune_count"),
    )
    print(f"\n{'='*70}")
    print(f"   Ablation Pruning: {spec.name:<30} Seed: {seed}")
    print(f"   Ratio: {ratio_label}")
    print(f"{'='*70}")

    if source_checkpoint is not None and spec.pruning_mode != "global":
        raise ValueError("Explicit source checkpoints are restricted to global ablations")
    checkpoint_path = source_checkpoint or get_trained_checkpoint_path(spec, seed)
    checkpoint_path = os.path.abspath(checkpoint_path)
    if os.path.commonpath((PROJECT_ROOT, checkpoint_path)) != PROJECT_ROOT:
        raise ValueError("Ablation source checkpoints must be copied inside MSLKFINAL")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Trained checkpoint not found: {checkpoint_path}")
    source_model_name = "MSLKNet" if spec.pruning_mode == "global" else spec.name
    model = build_ablation_model(spec, train_config.num_classes)
    architecture_variant = getattr(
        model, "architecture_variant", spec.name
    )
    source_metadata = validate_checkpoint_metadata(
        checkpoint_path,
        os.path.join(os.path.dirname(checkpoint_path), "training_metadata.json"),
        expected_model_name=source_model_name,
        expected_seed=seed,
        expected_dataset_name=getattr(train_config, "dataset_name", "unknown"),
        expected_dataset_fingerprint=getattr(
            train_config, "dataset_fingerprint", None
        ),
        expected_architecture_variant=architecture_variant,
    )
    for status_key in ("training_status", "run_status"):
        if status_key in source_metadata and source_metadata[status_key] != "completed":
            raise ValueError("Cannot prune an incomplete/failed dense run")
    if source_metadata.get("pretrained_weights") is not False or source_metadata.get("initialization_policy") != "architecture_native_from_scratch":
        raise ValueError("Dense predecessor must record the from-scratch initialization policy")
    source_details = {}
    if spec.pruning_mode == "global":
        source_details = _validate_global_dense_source(checkpoint_path, source_metadata, seed)
    else:
        _require_current_source_fingerprint(source_metadata, "ablation dense training")
        _, _, dense_loader_metadata = train_utils.get_loaders(loader_seed=seed, return_metadata=True)
        source_details = validate_subset_identity(source_metadata, dense_loader_metadata)

    save_dir = os.path.join(
        ABLATION_ROOT, spec.name, "pruned", sanitize_label(ratio_label)
    )
    save_path = os.path.join(save_dir, f"pruned_model_seed{seed}.pt")
    metadata_path = f"{save_path}.metadata.json"
    require_new_outputs(
        (save_path, pruning_mask_path(save_path), metadata_path),
        overwrite=overwrite,
        operation=f"ablation pruning ({spec.name}, seed={seed}, ratio={ratio_label})",
    )

    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    require_finite_model_state(model, "dense pruning input")
    pruning_masks = {}
    global_details = {}

    if spec.pruning_mode == "global":
        target_kernels = spec.global_target_kernels
        target_modules = collect_named_target_conv_modules(
            model, target_kernels=target_kernels,
            excluded_prefixes=spec.excluded_pruning_prefixes,
        )
        parameters_to_prune = [(module, "weight") for _, module in target_modules]
        target_total = sum(module.weight.numel() for _, module in target_modules)
        amount = global_pruning_amount(ratio_spec, target_total)
        expected_removed = amount if type(amount) is int else round(amount * target_total)
        if parameters_to_prune:
            prune.global_unstructured(
                parameters_to_prune,
                pruning_method=prune.L1Unstructured,
                amount=amount,
            )
            for module_name, module in target_modules:
                pruning_masks[f"{module_name}.weight"] = (
                    module.weight_mask.detach().to(
                        device="cpu", dtype=torch.bool
                    )
                )
                prune.remove(module, "weight")
        actual_removed = sum(int((~mask).sum().item()) for mask in pruning_masks.values())
        if actual_removed != expected_removed:
            raise ValueError(f"Global mask count mismatch: expected {expected_removed}, got {actual_removed}")
        global_details = {
            "global_scope": ratio_spec["global_scope"],
            "global_prune_count": actual_removed,
            "global_target_weights": target_total,
            "global_requested_ratio": ratio_spec["ratios"]["global"],
            "global_realized_ratio": actual_removed / target_total,
            "global_amount_type": "exact_count" if type(amount) is int else "fraction",
            "global_target_tensors": [f"{name}.weight" for name, _ in target_modules],
        }
        verify_pruned_parameters(
            model, target_kernels=target_kernels,
            excluded_prefixes=spec.excluded_pruning_prefixes,
        )
    else:
        pruned_layers = 0
        total_convs = 0
        ratios = ratio_spec["ratios"]
        for module_name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                total_convs += 1
                if is_excluded_pruning_module(
                    module_name, spec.excluded_pruning_prefixes
                ):
                    continue
                kernel_size = (
                    module.kernel_size[0]
                    if module.kernel_size[0] == module.kernel_size[1]
                    else None
                )
                amount = ratios.get(kernel_size, 0.0)
                if amount > 0:
                    prune.l1_unstructured(module, name="weight", amount=amount)
                    pruning_masks[f"{module_name}.weight"] = (
                        module.weight_mask.detach().to(
                            device="cpu", dtype=torch.bool
                        )
                    )
                    prune.remove(module, "weight")
                    pruned_layers += 1
        print(f"Done. Pruned {pruned_layers}/{total_convs} Conv layers.")
        verify_pruned_parameters(
            model,
            target_kernels=tuple(sorted(ratios)),
            excluded_prefixes=spec.excluded_pruning_prefixes,
        )

    os.makedirs(save_dir, exist_ok=True)
    atomic_torch_save(model.state_dict(), save_path)
    mask_path = save_pruning_masks(
        save_path,
        pruning_masks,
        model_name=spec.name,
        seed=seed,
        dataset_name=getattr(train_config, "dataset_name", "unknown"),
        dataset_fingerprint=getattr(train_config, "dataset_fingerprint", None),
        ratio_label=ratio_label,
        architecture_variant=architecture_variant,
    )
    mask_summary = summarize_pruning_masks(pruning_masks)
    atomic_json_dump(
        {
            **runtime_provenance(),
            "model_name": spec.name,
            "model_type": spec.name,
            "architecture_variant": architecture_variant,
            "pipeline_role": "ablation",
            "ablation_key": spec.key,
            "seed": int(seed),
            "ratio_label": ratio_label,
            "dataset_name": getattr(train_config, "dataset_name", "unknown"),
            "dataset_fingerprint": getattr(
                train_config, "dataset_fingerprint", None
            ),
            "source_checkpoint": portable_project_path(checkpoint_path),
            "source_checkpoint_sha256": sha256_file(checkpoint_path),
            "source_metadata_sha256": sha256_file(os.path.join(os.path.dirname(checkpoint_path), "training_metadata.json")),
            "source_training_fingerprint": source_metadata.get("source_fingerprint"),
            **source_details,
            "ratios": {str(k): v for k, v in ratio_spec["ratios"].items()},
            **global_details,
            "output_checkpoint": portable_project_path(save_path),
            "output_checkpoint_sha256": sha256_file(save_path),
            "pruning_mask": os.path.abspath(mask_path),
            "pruning_mask_sha256": sha256_file(mask_path),
            "excluded_pruning_prefixes": list(
                spec.excluded_pruning_prefixes
            ),
            **mask_summary,
        },
        metadata_path,
    )
    print(f"Saved pruned model to: {save_path}")
    return save_path


def run_ablation_retraining(spec, seed, ratio_spec, overwrite=False):
    ratio_label = ratio_to_label(
        ratio_spec["ratios"],
        spec.pruning_mode,
        global_scope=ratio_spec.get("global_scope"),
        global_prune_count=ratio_spec.get("global_prune_count"),
    )
    print(f"\n{'='*70}")
    print(f"  Ablation Retraining: {spec.name:<30} Seed: {seed}")
    print(f"  Ratio: {ratio_label}")
    print(f"{'='*70}")
    retrain_utils.set_seed(seed)

    prune_path = os.path.join(ABLATION_ROOT, spec.name, "pruned", sanitize_label(ratio_label), f"pruned_model_seed{seed}.pt")
    save_sub = os.path.join(ABLATION_ROOT, spec.name, "retrained", sanitize_label(ratio_label), f"seed_{seed}")
    best_checkpoint = os.path.join(
        save_sub, f"best_model_{spec.name}_retrained.pt"
    )
    metrics_path = os.path.join(save_sub, "train_val_metrics.pt")
    metadata_path = os.path.join(save_sub, "retraining_metadata.json")
    require_new_outputs(
        (best_checkpoint, metrics_path, metadata_path),
        overwrite=overwrite,
        operation=f"ablation retraining ({spec.name}, seed={seed}, ratio={ratio_label})",
    )
    os.makedirs(save_sub, exist_ok=True)
    with _record_run_status(metadata_path, {"model_name": spec.name, "seed": int(seed)}):

        if not os.path.exists(prune_path):
            raise FileNotFoundError(f"Pruned checkpoint not found: {prune_path}")
        model = build_ablation_model(spec, train_config.num_classes)
        architecture_variant = getattr(
            model, "architecture_variant", spec.name
        )
        pruning_metadata = validate_checkpoint_metadata(
            prune_path,
            f"{prune_path}.metadata.json",
            expected_model_name=spec.name,
            expected_seed=seed,
            expected_dataset_name=getattr(train_config, "dataset_name", "unknown"),
            expected_dataset_fingerprint=getattr(
                train_config, "dataset_fingerprint", None
            ),
            expected_ratio_label=ratio_label,
            expected_architecture_variant=architecture_variant,
        )

        _validate_requested_pruning_metadata(pruning_metadata, ratio_spec)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
        amp_requested = bool(getattr(retrainconfig, "use_amp", True))
        amp_init_scale = float(getattr(retrainconfig, "amp_init_scale", 128.0))
        scaler = make_grad_scaler(device, amp_requested, amp_init_scale)
        amp_enabled = amp_is_enabled(device, amp_requested)
        print(
            "Retraining precision: "
            + (
                f"CUDA AMP FP16 (FP32 master weights, initial scale={amp_init_scale:g})"
                if amp_enabled
                else "FP32"
            )
        )

        model = model.to(device)
        state_dict = torch.load(prune_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        require_finite_model_state(model, "pruned retraining input")
        print(f"Loaded pruned weights from: {prune_path}")

        masks = load_pruning_masks(
            prune_path,
            model,
            expected_model_name=spec.name,
            expected_seed=seed,
            expected_dataset_name=getattr(train_config, "dataset_name", "unknown"),
            expected_dataset_fingerprint=getattr(
                train_config, "dataset_fingerprint", None
            ),
            expected_ratio_label=ratio_label,
            expected_architecture_variant=architecture_variant,
        )
        _validate_masks_against_plan(model, masks, ratio_spec, spec=spec)
        hooks = register_gradient_masks(model, masks)
        train_dl, val_dl, loader_metadata = retrain_utils.get_loaders(
            loader_seed=seed,
            return_metadata=True,
        )
        validate_subset_identity(pruning_metadata, loader_metadata)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(
            model.parameters(),
            lr=retrainconfig.learning_rate,
            weight_decay=retrainconfig.weight_decay,
        )

        best_loss = float("inf")
        best_epoch = 0
        best_val_accuracy = 0.0
        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        successful_optimizer_steps = 0
        overflow_skipped_steps = 0
        patience = 10
        window = 5
        patience_counter = 0
        val_losses = []
        best_moving_avg = float("inf")

        print(f"{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Status':<10}")
        print(f"{'-'*70}")

        require_finite_model_state(model, "initial training state")
        for ep in range(retrainconfig.epochs):
            steps_before_epoch = successful_optimizer_steps
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            pbar = tqdm(train_dl, desc=f"Epoch {ep+1}/{retrainconfig.epochs}", leave=False, ncols=100)
            for x, y in pbar:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                with autocast_context(device, amp_enabled):
                    out = model(x)
                    loss = criterion(out, y)
                require_finite_tensor(out, "training logits")
                require_finite_tensor(loss, "training loss")
                step_result = backward_and_step(loss, optimizer, scaler)
                if step_result.succeeded:
                    successful_optimizer_steps += 1
                    reapply_masks_(model, masks)
                else:
                    overflow_skipped_steps += 1
                running_loss += loss.item() * y.size(0)
                correct += (out.argmax(1) == y).sum().item()
                total += y.size(0)

            if total == 0 or successful_optimizer_steps == steps_before_epoch:
                raise FloatingPointError("Epoch completed with no successful optimizer steps")
            require_finite_optimizer_state(optimizer)
            require_finite_model_state(model, "post-training state")
            train_loss = running_loss / total
            train_acc = correct / total
            val_loss, val_acc = retrain_utils.compute_metrics(model, val_dl, device)
            require_finite_model_state(model, "post-validation state")
            if not all(math.isfinite(v) for v in (train_loss, train_acc, val_loss, val_acc)):
                raise FloatingPointError("Non-finite epoch metrics")

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            val_losses.append(val_loss)
            atomic_torch_save(history, metrics_path)

            status = "Best" if val_loss < best_loss else ""
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = ep + 1
                best_val_accuracy = val_acc
                atomic_torch_save(model.state_dict(), best_checkpoint)

            print(f"{ep+1:<8} {train_loss:<12.4f} {train_acc:<12.4f} {val_loss:<12.4f} {val_acc:<12.4f} {status:<10}")

            if len(val_losses) >= window:
                moving_avg = pd.Series(val_losses).rolling(window=window).mean().iloc[-1]
                if moving_avg < best_moving_avg:
                    best_moving_avg = moving_avg
                    patience_counter = 0
                else:
                    patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {ep + 1}")
                    break

        print(f"{'-'*70}")
        print(f"Best Val Loss: {best_loss:.4f} at Epoch {best_epoch}")
        print(f"Saved under: {save_sub}")
        print(f"{'='*70}\n")

        for hook in hooks:
            hook.remove()
        atomic_json_dump(
            {
                **loader_metadata,
                **amp_metadata(device, amp_requested, scaler, amp_init_scale),
                **runtime_provenance(),
                "successful_optimizer_steps": int(successful_optimizer_steps),
                "amp_overflow_skipped_steps": int(overflow_skipped_steps),
                "model_name": spec.name,
                "model_type": spec.name,
                "architecture_variant": getattr(
                    model, "architecture_variant", spec.name
                ),
                "pipeline_role": "ablation",
                "excluded_pruning_prefixes": list(
                    pruning_metadata.get("excluded_pruning_prefixes", ())
                ),
                "ablation_key": spec.key,
                "seed": int(seed),
                "ratio_label": ratio_label,
                "ratios": {str(k): v for k, v in ratio_spec["ratios"].items()},
                **{key: value for key, value in pruning_metadata.items() if key.startswith("global_")},
                "source_pruned_checkpoint": portable_project_path(prune_path),
                "source_pruned_checkpoint_sha256": sha256_file(prune_path),
                "source_pruning_metadata_sha256": sha256_file(f"{prune_path}.metadata.json"),
                "source_training_fingerprint": pruning_metadata.get("source_training_fingerprint"),
                "source_pruning_fingerprint": pruning_metadata.get("source_fingerprint"),
                "optimizer": "AdamW",
                "epochs": int(retrainconfig.epochs),
                "batch_size": int(retrainconfig.batch_size),
                "learning_rate": float(retrainconfig.learning_rate),
                "weight_decay": float(retrainconfig.weight_decay),
                "source_pruning_mask": portable_project_path(
                    pruning_mask_path(prune_path)
                ),
                "source_pruning_mask_sha256": sha256_file(
                    pruning_mask_path(prune_path)
                ),
                "best_epoch": int(best_epoch),
                "epochs_completed": int(len(history["train_loss"])),
                "best_validation_loss": float(best_loss),
                "best_validation_accuracy": float(best_val_accuracy),
                "output_checkpoint": portable_project_path(best_checkpoint),
                "output_checkpoint_sha256": sha256_file(best_checkpoint),
            },
            metadata_path,
        )
        return save_sub


def discover_ablation_test_jobs(
    selected_keys,
    seeds,
    checkpoint_types,
    ratio_plan=None,
):
    jobs = []
    selected_types = set(checkpoint_types)

    for key in selected_keys:
        spec = ABLATION_SPECS[key]
        allowed_ratio_labels = None
        if ratio_plan is not None:
            allowed_ratio_labels = {
                sanitize_label(
                    ratio_to_label(
                        ratio_spec["ratios"],
                        spec.pruning_mode,
                        global_scope=ratio_spec.get("global_scope"),
                        global_prune_count=ratio_spec.get("global_prune_count"),
                    )
                )
                for ratio_spec in ratio_plan.get(key, ())
            }

        if "trained" in selected_types and spec.pruning_mode != "global":
            for seed in seeds:
                path = get_trained_checkpoint_path(spec, seed)
                if os.path.isfile(path):
                    jobs.append({
                        "spec": spec,
                        "checkpoint_type": "trained",
                        "ratio_label": "unpruned",
                        "seed": seed,
                        "path": path,
                    })

        if "pruned" in selected_types:
            model_root = os.path.join(ABLATION_ROOT, spec.name, "pruned")
            if os.path.isdir(model_root):
                for ratio_name in sorted(os.listdir(model_root)):
                    if (
                        allowed_ratio_labels is not None
                        and ratio_name not in allowed_ratio_labels
                    ):
                        continue
                    ratio_dir = os.path.join(model_root, ratio_name)
                    if not os.path.isdir(ratio_dir):
                        continue
                    for seed in seeds:
                        path = os.path.join(ratio_dir, f"pruned_model_seed{seed}.pt")
                        if os.path.isfile(path):
                            jobs.append({
                                "spec": spec,
                                "checkpoint_type": "pruned",
                                "ratio_label": ratio_name,
                                "seed": seed,
                                "path": path,
                            })

        if "retrained" in selected_types:
            model_root = os.path.join(ABLATION_ROOT, spec.name, "retrained")
            if os.path.isdir(model_root):
                for ratio_name in sorted(os.listdir(model_root)):
                    if (
                        allowed_ratio_labels is not None
                        and ratio_name not in allowed_ratio_labels
                    ):
                        continue
                    ratio_dir = os.path.join(model_root, ratio_name)
                    if not os.path.isdir(ratio_dir):
                        continue
                    for seed in seeds:
                        seed_dir = os.path.join(ratio_dir, f"seed_{seed}")
                        if not os.path.isdir(seed_dir):
                            continue
                        expected_name = (
                            f"best_model_{spec.name}_retrained.pt"
                        )
                        expected_path = os.path.join(seed_dir, expected_name)
                        if os.path.isfile(expected_path):
                            jobs.append({
                                "spec": spec,
                                "checkpoint_type": "retrained",
                                "ratio_label": ratio_name,
                                "seed": seed,
                                "path": expected_path,
                            })

    type_order = {"trained": 0, "pruned": 1, "retrained": 2}
    return sorted(
        jobs,
        key=lambda job: (
            list(ABLATION_SPECS).index(job["spec"].key),
            type_order[job["checkpoint_type"]],
            job["ratio_label"],
            job["seed"],
        ),
    )


def load_ablation_checkpoint_for_test(
    spec, checkpoint_path, device, model=None
):
    loaded = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(loaded, dict):
        raise TypeError(
            f"Ablation checkpoint must contain a state_dict mapping, found "
            f"{type(loaded).__name__}: {checkpoint_path}"
        )
    if model is None:
        model = build_ablation_model(spec, train_config.num_classes)
    model = model.to(device)
    model.load_state_dict(loaded)
    return model


def ablation_test_type_label(spec, checkpoint_type):
    if checkpoint_type == "trained":
        return "trained"
    if spec.pruning_mode == "global":
        mode = "global"
    elif spec.pruning_mode == "selective":
        mode = "selective"
    else:
        mode = "kernel-size dependent"
    if checkpoint_type == "pruned":
        return f"pruned ({mode})"
    return f"retrained ({mode})"


def test_ablation_checkpoint(job, dataset_spec, device):
    spec = job["spec"]
    checkpoint_path = job["path"]
    checkpoint_type = job["checkpoint_type"]
    if checkpoint_type == "trained":
        metadata_path = os.path.join(
            os.path.dirname(checkpoint_path), "training_metadata.json"
        )
        expected_ratio_label = None
    elif checkpoint_type == "pruned":
        metadata_path = f"{checkpoint_path}.metadata.json"
        expected_ratio_label = job["ratio_label"]
    elif checkpoint_type == "retrained":
        metadata_path = os.path.join(
            os.path.dirname(checkpoint_path), "retraining_metadata.json"
        )
        expected_ratio_label = job["ratio_label"]
    else:
        raise ValueError(f"Unknown ablation checkpoint type: {checkpoint_type}")
    model = build_ablation_model(spec, train_config.num_classes)
    architecture_variant = getattr(
        model, "architecture_variant", spec.name
    )
    checkpoint_metadata = validate_checkpoint_metadata(
        checkpoint_path,
        metadata_path,
        expected_model_name=spec.name,
        expected_seed=job["seed"],
        expected_dataset_name=getattr(train_config, "dataset_name", "unknown"),
        expected_dataset_fingerprint=getattr(
            train_config, "dataset_fingerprint", None
        ),
        expected_ratio_label=expected_ratio_label,
        expected_architecture_variant=architecture_variant,
    )
    _require_completed_status(checkpoint_metadata)
    model = load_ablation_checkpoint_for_test(
        spec, checkpoint_path, device, model=model
    )

    input_size = (1, 3, train_config.image_size[0], train_config.image_size[1])
    model_metrics = test_utils.get_cached_model_metrics(
        model,
        checkpoint_path,
        input_size,
        device,
    )
    loss, acc, macro_f1, f1_per_class, labels, preds, inference_time = test_utils.evaluate_model(
        model,
        dataset_spec["loader_obj"],
        device,
        dataset_spec["class_names"],
    )

    total_params = model_metrics["total_params"]
    nonzero_params = model_metrics["nonzero_params"]
    dense_macs = model_metrics["dense_macs"]
    model_state_bytes = model_metrics["model_state_bytes"]
    latency = model_metrics["latency"]
    ratio_value = 0 if job["checkpoint_type"] == "trained" else job["ratio_label"]

    result = {
        "Model": spec.name,
        "ModelVariant": test_utils.model_variant_label(spec.name),
        "Type": ablation_test_type_label(spec, job["checkpoint_type"]),
        "PruneRatio(%)": ratio_value,
        "Seed": job["seed"],
        "Dataset": dataset_spec["name"],
        "DatasetFingerprint": dataset_spec.get("fingerprint"),
        "DatasetManifest": test_utils.portable_path(dataset_spec.get("manifest")),
        "NumImages": int(dataset_spec["num_images"]),
        "CheckpointPath": test_utils.portable_path(checkpoint_path),
        "CheckpointSHA256": test_utils.file_sha256(checkpoint_path),
        "Loss": loss,
        "Accuracy": acc,
        "MacroF1": macro_f1,
        "InferenceTime(ms)": inference_time,
        "Total_Parameters": total_params,
        "NonZero_Parameters": nonzero_params,
        "Effective_Parameters": nonzero_params,
        "Dense_MACs": dense_macs if dense_macs is not None else None,
        "Model_State_Memory (Bytes)": model_state_bytes if model_state_bytes is not None else None,
        "Latency (ms)": latency if latency is not None else None,
        "Total_Parameters (Formatted)": test_utils.format_number(total_params),
        "NonZero_Parameters (Formatted)": test_utils.format_number(nonzero_params),
        "Effective_Parameters (Formatted)": test_utils.format_number(nonzero_params),
        "Dense_MACs (Formatted)": (
            test_utils.format_number(dense_macs)
            if dense_macs is not None
            else "N/A"
        ),
        "Model_State_Memory (Formatted)": (
            test_utils.format_memory(model_state_bytes)
            if model_state_bytes is not None
            else "N/A"
        ),
        "Latency (Formatted)": f"{latency:.2f}ms" if latency is not None else "N/A",
        "DatasetPath": test_utils.portable_path(dataset_spec["path"]),
        "Classes": ", ".join(dataset_spec["class_names"]),
        "_Labels": labels,
        "_Preds": preds,
        "_ClassNames": list(dataset_spec["class_names"]),
    }
    result.update({
        f"F1_{class_name}": f1_per_class[index]
        for index, class_name in enumerate(dataset_spec["class_names"])
    })
    return result


def _canonical_ratio_key(value):
    if pd.isna(value):
        return "0"
    text = str(value).strip().replace('"', "").replace("'", "")
    if text.startswith(("(", "[")):
        match = re.fullmatch(
            r"[\(\[]\s*(\d+)\s*,\s*(\d+)\s*[\)\]]",
            text,
        )
        if match:
            return f"{int(match.group(1))}_{int(match.group(2))}"
    match = re.fullmatch(r"(\d+)\s*[_/:,-]\s*(\d+)\s*%?", text)
    if match:
        return f"{int(match.group(1))}_{int(match.group(2))}"
    try:
        numeric = float(text.replace("%", ""))
        return "0" if numeric == 0 else f"{numeric:g}"
    except ValueError:
        return re.sub(r"\s+", "", text).lower()


def merge_compatibility_results(existing_df, new_df):
    existing_df = test_utils.normalize_result_columns(existing_df.copy())
    new_df = test_utils.normalize_result_columns(new_df.copy())
    test_utils.validate_result_runtime(
        existing_df,
        label="Existing ablation canonical results",
    )
    test_utils.validate_result_runtime(
        new_df,
        label="New ablation evaluation results",
    )
    ordered_columns = list(existing_df.columns)
    ordered_columns.extend(
        column for column in new_df.columns
        if column not in ordered_columns
    )
    existing_df = existing_df.reindex(columns=ordered_columns)
    new_df = new_df.reindex(columns=ordered_columns)
    combined = pd.concat([existing_df, new_df], ignore_index=True)

    identity = pd.DataFrame(index=combined.index)
    for column in (
        "Dataset",
        "Model",
        "Type",
        "DatasetFingerprint",
        "NumImages",
        "RuntimeFingerprint",
    ):
        if column not in combined:
            combined[column] = ""
        identity[column] = combined[column].astype(str).str.strip()
    identity["Ratio"] = combined["PruneRatio(%)"].apply(_canonical_ratio_key)
    identity["Seed"] = pd.to_numeric(
        combined["Seed"],
        errors="coerce",
    ).astype("Int64").astype(str)
    duplicate_mask = identity.duplicated(
        subset=[
            "Dataset",
            "DatasetFingerprint",
            "NumImages",
            "RuntimeFingerprint",
            "Model",
            "Type",
            "Ratio",
            "Seed",
        ],
        keep="last",
    )
    combined = combined.loc[~duplicate_mask].copy()
    identity = identity.loc[~duplicate_mask].copy()
    combined = test_utils.mark_fixed_visualization_seed_rows(combined)
    return combined.sort_values(
        by=["Dataset", "Accuracy", "MacroF1"],
        ascending=[True, False, False],
        kind="mergesort",
    )


def _atomic_csv_write(df, path):
    temporary_path = f"{path}.tmp"
    df.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


def save_ablation_test_results(
    results,
    dataset_specs,
    output_root=TEST_OUTPUT_ROOT,
    compatibility_root=train_config.ablation_results_root,
    merge_compatibility=False,
    update_compatibility=True,
):
    for index, result in enumerate(results):
        result["_ResultIndex"] = index

    public_rows = [
        {key: value for key, value in result.items() if not key.startswith("_")}
        for result in results
    ]
    df = test_utils.attach_current_runtime_columns(
        test_utils.normalize_result_columns(pd.DataFrame(public_rows))
    )
    df["_ResultIndex"] = list(range(len(df)))
    df = test_utils.mark_fixed_visualization_seed_rows(df)
    df = df.sort_values(
        by=["Dataset", "Accuracy", "MacroF1"],
        ascending=[True, False, False],
        kind="mergesort",
    )

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = os.path.join(output_root, f"run_{run_stamp}")
    csv_dir = os.path.join(run_dir, "csv")
    summary_dir = os.path.join(run_dir, "summaries")
    confusion_dir = os.path.join(run_dir, "confusion_matrices")
    os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(summary_dir, exist_ok=True)
    os.makedirs(confusion_dir, exist_ok=True)
    atomic_json_dump(
        runtime_provenance(),
        os.path.join(run_dir, "runtime_metadata.json"),
    )

    manifest_rows = [
        {
            "Key": spec["key"],
            "Dataset": spec["name"],
            "DisplayName": spec["display"],
            "Path": test_utils.portable_path(spec["path"]),
            "Images": spec["num_images"],
            "Classes": ", ".join(spec["class_names"]),
            "Fingerprint": spec.get("fingerprint"),
            "Manifest": test_utils.portable_path(spec.get("manifest")),
        }
        for spec in dataset_specs
    ]
    manifest_path = os.path.join(run_dir, "dataset_manifest.csv")
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    confusion_paths = test_utils.save_fixed_seed_confusion_matrices(
        results,
        df,
        confusion_dir,
    )
    csv_df = df.drop(columns=["_ResultIndex"])
    all_results_path = os.path.join(csv_dir, "test_results_all_models.csv")
    summary_path = os.path.join(summary_dir, "test_results_summary_all_models.csv")
    csv_df.to_csv(all_results_path, index=False)
    summary_df = test_utils.build_results_summary(csv_df)
    summary_df.to_csv(summary_path, index=False)
    compatibility_results = None
    compatibility_summary = None
    if compatibility_root is not None and update_compatibility:
        os.makedirs(compatibility_root, exist_ok=True)
        compatibility_results = os.path.join(compatibility_root, "test_results_all_models.csv")
        compatibility_summary = os.path.join(compatibility_root, "test_results_summary_all_models.csv")
        compatibility_df = csv_df
        if merge_compatibility and os.path.isfile(compatibility_results):
            backup_dir = os.path.join(run_dir, "compatibility_before_merge")
            os.makedirs(backup_dir, exist_ok=True)
            shutil.copy2(
                compatibility_results,
                os.path.join(backup_dir, os.path.basename(compatibility_results)),
            )
            if os.path.isfile(compatibility_summary):
                shutil.copy2(
                    compatibility_summary,
                    os.path.join(backup_dir, os.path.basename(compatibility_summary)),
                )
            existing_df = pd.read_csv(compatibility_results)
            compatibility_df = merge_compatibility_results(existing_df, csv_df)
        compatibility_summary_df = test_utils.build_results_summary(compatibility_df)
        _atomic_csv_write(compatibility_df, compatibility_results)
        _atomic_csv_write(compatibility_summary_df, compatibility_summary)

    test_utils.print_results_summary(csv_df)
    print(f"\n{'='*80}")
    print(f"Run folder: {os.path.abspath(run_dir)}")
    print(f"All results CSV: {os.path.abspath(all_results_path)}")
    print(f"Summary CSV: {os.path.abspath(summary_path)}")
    print(f"Dataset manifest: {os.path.abspath(manifest_path)}")
    print(
        f"Fixed-seed confusion matrices: {len(confusion_paths)} "
        f"saved under {os.path.abspath(confusion_dir)}"
    )
    if compatibility_results and compatibility_summary:
        action = "merged" if merge_compatibility else "updated"
        print(
            f"Compatibility results {action}: "
            f"{compatibility_results}, {compatibility_summary}"
        )
    return run_dir


def run_ablation_test_phase(
    selected_keys,
    seeds,
    test_options,
    ratio_plan=None,
):
    ensure_output_dirs()
    test_loader, class_names = test_utils.get_original_test_loader()
    if test_loader is None:
        raise RuntimeError(f"BRISC2025 test dataset was not found: {train_config.test_dir}")
    provenance = test_utils.configured_dataset_provenance()
    dataset_name = getattr(train_config, "dataset_name", "brisc2025_test_dedup_v2") + "_test"
    dataset_specs = [{
        "key": "original",
        "name": dataset_name,
        "display": "BRISC2025 cleaned test",
        "path": train_config.test_dir,
        "loader_obj": test_loader,
        "class_names": list(class_names),
        "num_images": len(test_loader.dataset),
        **provenance,
    }]

    jobs = discover_ablation_test_jobs(
        selected_keys,
        seeds,
        test_options["checkpoint_types"],
        ratio_plan=ratio_plan,
    )
    if not jobs:
        raise RuntimeError("No matching ablation checkpoints were found for testing.")
    if ratio_plan is not None:
        expected = set()
        for key in selected_keys:
            spec = ABLATION_SPECS[key]
            for kind in test_options["checkpoint_types"]:
                labels = (["unpruned"] if kind == "trained" and spec.pruning_mode != "global" else
                          [] if kind == "trained" else [ratio_to_label(item["ratios"], spec.pruning_mode,
                              item.get("global_scope"), item.get("global_prune_count")) for item in ratio_plan[key]])
                expected.update((key, kind, seed, sanitize_label(label)) for label in labels for seed in seeds)
        actual = {(job["spec"].key, job["checkpoint_type"], job["seed"], job["ratio_label"]) for job in jobs}
        if actual != expected:
            raise RuntimeError(f"Requested ablation evaluation inputs are incomplete: missing={sorted(expected - actual)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_runs = len(jobs) * len(dataset_specs)
    print(f"Device: {device}")
    print(f"Ablation checkpoints: {len(jobs)} | Dataset: {dataset_name} | Runs: {total_runs}")

    results = []
    failures = []
    run_index = 0
    for dataset_spec in dataset_specs:
        test_utils.print_dataset_header(
            dataset_spec["name"],
            dataset_spec["path"],
            dataset_spec["num_images"],
            dataset_spec["class_names"],
        )
        for job in jobs:
            run_index += 1
            try:
                result = test_ablation_checkpoint(job, dataset_spec, device)
                results.append(result)
                test_utils.print_run_result(result, run_index, total_runs)
            except Exception as exc:
                failures.append(
                    {
                        "Dataset": dataset_spec["name"],
                        "Model": job["spec"].name,
                        "Type": job["checkpoint_type"],
                        "Seed": job["seed"],
                        "Ratio": job["ratio_label"],
                        "Checkpoint": job["path"],
                        "Error": str(exc),
                    }
                )
                test_utils.print_run_skip(
                    run_index,
                    total_runs,
                    dataset_spec["name"],
                    job["spec"].name,
                    job["checkpoint_type"],
                    job["seed"],
                    job["ratio_label"],
                    str(exc),
                )
                traceback.print_exc()

    if not results:
        raise RuntimeError("Every selected ablation test run failed.")
    run_dir = save_ablation_test_results(
        results,
        dataset_specs,
        merge_compatibility=not bool(test_options.get("overwrite_results")),
        update_compatibility=not failures,
    )
    if failures:
        failure_path = os.path.join(run_dir, "failed_runs.csv")
        pd.DataFrame(failures).to_csv(failure_path, index=False)
        raise RuntimeError(
            f"{len(failures)} ablation evaluation run(s) failed. "
            f"Partial results: {failure_path}"
        )
    return run_dir


def data_limited_fraction_label(fraction):
    percent = float(fraction) * 100
    if percent.is_integer():
        percent_label = str(int(percent))
    else:
        percent_label = f"{percent:g}".replace(".", "p")
    return f"train_{percent_label}pct"


def data_limited_fraction_display(fraction):
    percent = float(fraction) * 100
    if percent.is_integer():
        percent_label = str(int(percent))
    else:
        percent_label = f"{percent:g}"
    return f"{percent_label}%"


def normalize_data_limited_model(model_value):
    value = str(model_value or "").strip()
    aliases = {
        "1": "MSLKNet",
        "mslknet": "MSLKNet",
        "2": "inception_resnet_v2",
        "inception": "inception_resnet_v2",
        "inception-resnet-v2": "inception_resnet_v2",
        "inception_resnet_v2": "inception_resnet_v2",
        "3": "xception",
        "xception": "xception",
        "4": "resnet18",
        "resnet": "resnet18",
        "resnet18": "resnet18",
    }
    normalized = aliases.get(value.lower(), train_utils.normalize_model_type(value))
    model_name = train_utils.model_save_name(normalized)
    allowed_names = {train_utils.model_save_name(model) for model in DATA_LIMITED_MODELS}
    if model_name not in allowed_names:
        raise ValueError(
            f"Unsupported data-limited model '{model_value}'. "
            f"Allowed: {', '.join(DATA_LIMITED_MODELS)}"
        )
    return normalized


def parse_data_limited_models(model_input):
    text = (model_input or "").strip()
    if text.lower() in ("", "all"):
        return list(DATA_LIMITED_MODELS)
    selected = []
    for part in re.split(r"[,\s]+", text):
        if not part:
            continue
        model = normalize_data_limited_model(part)
        if train_utils.model_save_name(model) not in {
            train_utils.model_save_name(existing) for existing in selected
        }:
            selected.append(model)
    return selected


def parse_data_limited_fractions(fraction_input):
    text = (fraction_input or "").strip()
    if text.lower() in ("", "all"):
        return list(DATA_LIMITED_FRACTIONS)
    text = text.replace("\ud504\ub85c", "%")
    if re.fullmatch(r"0,\d+%?", text):
        text = text.replace(",", ".")
    fractions = []
    for part in re.split(r"[,\s]+", text):
        if not part:
            continue
        has_percent = "%" in part
        value = part.replace("%", "")
        fraction = float(value)
        if has_percent or fraction > 1.0:
            fraction /= 100.0
        if not (0.0 < fraction <= 1.0):
            raise ValueError(f"Train fraction must satisfy 0 < fraction <= 1, got {part}")
        if fraction not in fractions:
            fractions.append(fraction)
    return fractions


def normalize_data_limited_fraction(fraction):
    for allowed in DATA_LIMITED_FRACTIONS:
        if abs(float(fraction) - allowed) < 1e-12:
            return allowed
    allowed_text = ", ".join(data_limited_fraction_display(item) for item in DATA_LIMITED_FRACTIONS)
    raise ValueError(
        f"Unsupported data-limited fraction '{data_limited_fraction_display(fraction)}'. "
        f"Allowed fractions: {allowed_text}"
    )


def parse_data_limited_fraction_selection(selection_input):
    text = (selection_input or "").strip()
    if text.lower() in ("", "all"):
        return list(DATA_LIMITED_FRACTIONS)

    text = text.replace("\ud504\ub85c", "%")
    if re.fullmatch(r"0,\d+%?", text):
        return [
            normalize_data_limited_fraction(fraction)
            for fraction in parse_data_limited_fractions(text)
        ]

    numbered = {
        str(index): fraction
        for index, fraction in enumerate(DATA_LIMITED_FRACTIONS, 1)
    }
    selected = []
    for part in re.split(r"[,\s]+", text):
        if not part:
            continue
        if part in numbered:
            candidates = [numbered[part]]
        else:
            candidates = parse_data_limited_fractions(part)
        for fraction in candidates:
            fraction = normalize_data_limited_fraction(fraction)
            if fraction not in selected:
                selected.append(fraction)
    return selected


def data_limited_trained_dir(model_type, fraction):
    model_name = train_utils.model_save_name(model_type)
    return os.path.join(
        DATA_LIMITED_ROOT,
        data_limited_fraction_label(fraction),
        model_name,
        "trained",
    )


def data_limited_checkpoint_path(model_type, fraction, seed):
    model_name = train_utils.model_save_name(model_type)
    return os.path.join(
        data_limited_trained_dir(model_type, fraction),
        f"seed_{seed}",
        f"best_model_{model_name}.pt",
    )


def write_data_limited_run_plan(
    phase,
    models_to_run,
    fractions,
    seeds,
    subset_seed,
    ratio_specs=None,
    checkpoint_types=None,
):
    ratio_specs = ratio_specs or [None]
    checkpoint_types = checkpoint_types or []
    rows = []
    for fraction in fractions:
        for model_type in models_to_run:
            model_name = train_utils.model_save_name(model_type)
            for ratio_spec in ratio_specs:
                rows.append(
                    {
                        "phase": phase,
                        "ablation_key": "data_limited",
                        "model_name": model_name,
                        "description": "Train with a fixed fraction of the BRISC2025 train split",
                        "train_fraction": fraction,
                        "val_fraction": fraction,
                        "train_fraction_label": data_limited_fraction_label(fraction),
                        "val_fraction_label": data_limited_fraction_label(fraction),
                        "prune_ratio": (
                            ratio_to_label(ratio_spec["ratios"], "selective")
                            if ratio_spec is not None else "N/A"
                        ),
                        "checkpoint_types": ",".join(checkpoint_types),
                        "subset_seed": subset_seed,
                        "seeds": ",".join(str(seed) for seed in seeds),
                        "train_epochs": train_config.epochs,
                        "retrain_epochs": retrainconfig.epochs,
                        "train_lr": train_config.learning_rate,
                        "retrain_lr": retrainconfig.learning_rate,
                        "batch_size": train_config.batch_size,
                        "output_dir": data_limited_trained_dir(model_type, fraction),
                    }
                )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = os.path.join(
        DATA_LIMITED_SUMMARY_ROOT,
        f"data_limited_{phase}_run_plan_{timestamp}.csv",
    )
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Run plan saved to: {path}")


def print_data_limited_summary(
    phase,
    models_to_run,
    fractions,
    seeds,
    subset_seed,
    ratio_specs=None,
    checkpoint_types=None,
):
    ratio_specs = ratio_specs or []
    checkpoint_types = checkpoint_types or []
    print("\n" + "=" * 70)
    print("Data-Limited Ablation Run Summary")
    print("=" * 70)
    print(f"Phase: {phase}")
    print(f"Output root: {DATA_LIMITED_ROOT}")
    print(f"Results root: {DATA_LIMITED_RESULTS_ROOT}")
    print(f"Models: {', '.join(train_utils.model_save_name(model) for model in models_to_run)}")
    print(f"Train/validation fractions: {', '.join(data_limited_fraction_label(fraction) for fraction in fractions)}")
    if ratio_specs:
        labels = [ratio_to_label(ratio_spec["ratios"], "selective") for ratio_spec in ratio_specs]
        print(f"MSLKNet pruning ratios: {', '.join(labels)}")
    if checkpoint_types:
        print(f"Test checkpoint types: {', '.join(checkpoint_types)}")
    print(f"Subset seed: {subset_seed}")
    print(f"Training seeds: {seeds}")
    print(
        "Training hyperparameters: "
        f"epochs={train_config.epochs}, "
        f"lr={train_config.learning_rate}, "
        f"batch={train_config.batch_size}"
    )
    print("Validation: same fraction sampled from the fixed 20% validation split")
    print(f"Test dataset: BRISC2025 cleaned test ({train_config.test_dir})")
    print("=" * 70)


def run_data_limited_training_phase(
    models_to_run,
    fractions,
    seeds,
    subset_seed=DATA_LIMITED_SUBSET_SEED,
    overwrite=False,
):
    ensure_output_dirs()
    write_data_limited_run_plan("train", models_to_run, fractions, seeds, subset_seed)
    for fraction in fractions:
        label = data_limited_fraction_label(fraction)
        for model_type in models_to_run:
            model_name = train_utils.model_save_name(model_type)
            print(f"\n{'#'*70}")
            print(f"# Data-Limited Training: {model_name} | {label}")
            print(f"{'#'*70}")
            save_dir = data_limited_trained_dir(model_type, fraction)
            for seed in seeds:
                train_utils.run_training(
                    model_type,
                    seed,
                    save_dir=save_dir,
                    train_fraction=fraction,
                    val_fraction=fraction,
                    subset_seed=subset_seed,
                    run_label=f"Data-Limited Ablation ({label})",
                    overwrite=overwrite,
                )


def data_limited_pruned_dir(fraction, ratio_label):
    return os.path.join(
        DATA_LIMITED_ROOT,
        data_limited_fraction_label(fraction),
        "MSLKNet",
        "pruned",
        sanitize_label(ratio_label),
    )


def data_limited_retrained_dir(fraction, ratio_label, seed):
    return os.path.join(
        DATA_LIMITED_ROOT,
        data_limited_fraction_label(fraction),
        "MSLKNet",
        "retrained",
        sanitize_label(ratio_label),
        f"seed_{seed}",
    )


def data_limited_pruned_checkpoint_path(fraction, ratio_label, seed):
    return os.path.join(
        data_limited_pruned_dir(fraction, ratio_label),
        f"pruned_model_seed{seed}.pt",
    )


def parse_data_limited_ratio_specs(ratio_input):
    combos = parse_pair_ratio_list(ratio_input, 9, 15)
    if not combos:
        raise ValueError(
            "MSLKNet data-limited pruning/retraining requires explicit 9x9/15x15 ratios, "
            "for example: 6080 7090"
        )
    return [{"ratios": combo} for combo in combos]


def run_data_limited_pruning(
    fraction, seed, ratio_spec, overwrite=False, subset_seed=DATA_LIMITED_SUBSET_SEED
):
    ratio_label = ratio_to_label(ratio_spec["ratios"], "selective")
    fraction_label = data_limited_fraction_label(fraction)
    print(f"\n{'='*70}")
    print(f"   Data-Limited Pruning: MSLKNet | {fraction_label} | Seed: {seed}")
    print(f"   Ratio: {ratio_label}")
    print(f"{'='*70}")

    checkpoint_path = data_limited_checkpoint_path("MSLKNet", fraction, seed)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Data-limited trained checkpoint not found: {checkpoint_path}")
    model = get_mslknet(
        num_classes=train_config.num_classes, layers=[1, 1, 1]
    )
    architecture_variant = model.architecture_variant
    source_metadata = validate_checkpoint_metadata(
        checkpoint_path,
        os.path.join(os.path.dirname(checkpoint_path), "training_metadata.json"),
        expected_model_name="MSLKNet",
        expected_seed=seed,
        expected_dataset_name=getattr(train_config, "dataset_name", "unknown"),
        expected_dataset_fingerprint=getattr(
            train_config, "dataset_fingerprint", None
        ),
        expected_architecture_variant=architecture_variant,
    )
    _, _, loader_metadata = train_utils.get_loaders(
        train_fraction=fraction, val_fraction=fraction, subset_seed=subset_seed,
        loader_seed=seed, return_metadata=True,
    )
    subset_identity = validate_subset_identity(source_metadata, loader_metadata)
    _require_current_source_fingerprint(source_metadata, "reduced-data dense training")
    if source_metadata.get("initialization_policy") != "architecture_native_from_scratch" or source_metadata.get("pretrained_weights") is not False:
        raise ValueError("Reduced-data dense predecessor must record from-scratch initialization")

    save_dir = data_limited_pruned_dir(fraction, ratio_label)
    save_path = os.path.join(save_dir, f"pruned_model_seed{seed}.pt")
    metadata_path = f"{save_path}.metadata.json"
    require_new_outputs(
        (save_path, pruning_mask_path(save_path), metadata_path),
        overwrite=overwrite,
        operation=(
            f"data-limited pruning ({fraction_label}, seed={seed}, "
            f"ratio={ratio_label})"
        ),
    )

    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    require_finite_model_state(model, "reduced-data dense pruning input")

    pruned_layers = 0
    total_convs = 0
    pruning_masks = {}
    ratios = ratio_spec["ratios"]
    for module_name, module in model.named_modules():
        if not isinstance(module, nn.Conv2d):
            continue
        total_convs += 1
        if is_excluded_pruning_module(
            module_name, SELECTIVE_PRUNING_EXCLUDED_PREFIXES
        ):
            continue
        kernel_size = (
            module.kernel_size[0]
            if module.kernel_size[0] == module.kernel_size[1]
            else None
        )
        amount = ratios.get(kernel_size, 0.0)
        if amount > 0:
            prune.l1_unstructured(module, name="weight", amount=amount)
            pruning_masks[f"{module_name}.weight"] = (
                module.weight_mask.detach().to(
                    device="cpu", dtype=torch.bool
                )
            )
            prune.remove(module, "weight")
            pruned_layers += 1

    print(f"Done. Pruned {pruned_layers}/{total_convs} Conv layers.")
    verify_pruned_parameters(
        model,
        target_kernels=tuple(sorted(ratios)),
        excluded_prefixes=SELECTIVE_PRUNING_EXCLUDED_PREFIXES,
    )

    os.makedirs(save_dir, exist_ok=True)
    atomic_torch_save(model.state_dict(), save_path)
    mask_path = save_pruning_masks(
        save_path,
        pruning_masks,
        model_name="MSLKNet",
        seed=seed,
        dataset_name=getattr(train_config, "dataset_name", "unknown"),
        dataset_fingerprint=getattr(train_config, "dataset_fingerprint", None),
        ratio_label=ratio_label,
        architecture_variant=architecture_variant,
    )
    mask_summary = summarize_pruning_masks(pruning_masks)
    atomic_json_dump(
        {
            **subset_identity,
            **runtime_provenance(),
            "model_name": "MSLKNet",
            "model_type": "MSLKNet",
            "architecture_variant": architecture_variant,
            "pipeline_role": "data_limited_ablation",
            "seed": int(seed),
            "train_fraction": float(fraction),
            "ratio_label": ratio_label,
            "dataset_name": getattr(train_config, "dataset_name", "unknown"),
            "dataset_fingerprint": getattr(
                train_config, "dataset_fingerprint", None
            ),
            "source_checkpoint": portable_project_path(checkpoint_path),
            "source_checkpoint_sha256": sha256_file(checkpoint_path),
            "source_metadata_sha256": sha256_file(os.path.join(os.path.dirname(checkpoint_path), "training_metadata.json")),
            "source_training_fingerprint": source_metadata.get("source_fingerprint"),
            "ratios": {str(k): v for k, v in ratio_spec["ratios"].items()},
            "output_checkpoint": portable_project_path(save_path),
            "output_checkpoint_sha256": sha256_file(save_path),
            "pruning_mask": os.path.abspath(mask_path),
            "pruning_mask_sha256": sha256_file(mask_path),
            "excluded_pruning_prefixes": list(
                SELECTIVE_PRUNING_EXCLUDED_PREFIXES
            ),
            **mask_summary,
        },
        metadata_path,
    )
    print(f"Saved pruned model to: {save_path}")
    return save_path


def run_data_limited_retraining(
    fraction,
    seed,
    ratio_spec,
    subset_seed=DATA_LIMITED_SUBSET_SEED,
    overwrite=False,
):
    ratio_label = ratio_to_label(ratio_spec["ratios"], "selective")
    fraction_label = data_limited_fraction_label(fraction)
    print(f"\n{'='*70}")
    print(f"  Data-Limited Retraining: MSLKNet | {fraction_label} | Seed: {seed}")
    print(f"  Ratio: {ratio_label}")
    print(f"{'='*70}")
    retrain_utils.set_seed(seed)

    prune_path = data_limited_pruned_checkpoint_path(fraction, ratio_label, seed)
    save_sub = data_limited_retrained_dir(fraction, ratio_label, seed)
    best_checkpoint = os.path.join(
        save_sub, "best_model_MSLKNet_retrained.pt"
    )
    metrics_path = os.path.join(save_sub, "train_val_metrics.pt")
    metadata_path = os.path.join(save_sub, "retraining_metadata.json")
    require_new_outputs(
        (best_checkpoint, metrics_path, metadata_path),
        overwrite=overwrite,
        operation=(
            f"data-limited retraining ({fraction_label}, seed={seed}, "
            f"ratio={ratio_label})"
        ),
    )
    os.makedirs(save_sub, exist_ok=True)
    with _record_run_status(metadata_path, {"model_name": "MSLKNet", "seed": int(seed), "train_fraction": float(fraction)}):

        if not os.path.exists(prune_path):
            raise FileNotFoundError(f"Data-limited pruned checkpoint not found: {prune_path}")
        model = get_mslknet(
            num_classes=train_config.num_classes, layers=[1, 1, 1]
        )
        architecture_variant = model.architecture_variant
        pruning_metadata = validate_checkpoint_metadata(
            prune_path,
            f"{prune_path}.metadata.json",
            expected_model_name="MSLKNet",
            expected_seed=seed,
            expected_dataset_name=getattr(train_config, "dataset_name", "unknown"),
            expected_dataset_fingerprint=getattr(
                train_config, "dataset_fingerprint", None
            ),
            expected_ratio_label=ratio_label,
            expected_architecture_variant=architecture_variant,
        )

        _validate_requested_pruning_metadata(pruning_metadata, ratio_spec)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
        amp_requested = bool(getattr(retrainconfig, "use_amp", True))
        amp_init_scale = float(getattr(retrainconfig, "amp_init_scale", 128.0))
        scaler = make_grad_scaler(device, amp_requested, amp_init_scale)
        amp_enabled = amp_is_enabled(device, amp_requested)
        print(
            "Retraining precision: "
            + (
                f"CUDA AMP FP16 (FP32 master weights, initial scale={amp_init_scale:g})"
                if amp_enabled
                else "FP32"
            )
        )

        model = model.to(device)
        state_dict = torch.load(prune_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        require_finite_model_state(model, "pruned retraining input")
        print(f"Loaded pruned weights from: {prune_path}")

        masks = load_pruning_masks(
            prune_path,
            model,
            expected_model_name="MSLKNet",
            expected_seed=seed,
            expected_dataset_name=getattr(train_config, "dataset_name", "unknown"),
            expected_dataset_fingerprint=getattr(
                train_config, "dataset_fingerprint", None
            ),
            expected_ratio_label=ratio_label,
            expected_architecture_variant=architecture_variant,
        )
        _validate_masks_against_plan(model, masks, ratio_spec)
        hooks = register_gradient_masks(model, masks)
        train_dl, val_dl, loader_metadata = train_utils.get_loaders(
            train_fraction=fraction,
            val_fraction=fraction,
            subset_seed=subset_seed,
            loader_seed=seed,
            return_metadata=True,
        )
        validate_subset_identity(pruning_metadata, loader_metadata)
        print(
            "Retrain data split: "
            f"train={loader_metadata['selected_train_samples']:,}/"
            f"{loader_metadata['full_train_samples']:,} "
            f"({loader_metadata['train_fraction'] * 100:.0f}%), "
            f"val={loader_metadata['selected_validation_samples']:,}/"
            f"{loader_metadata['full_validation_samples']:,} "
            f"({loader_metadata['val_fraction'] * 100:.0f}%), "
            f"subset_seed={loader_metadata['subset_seed']}"
        )
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(
            model.parameters(),
            lr=retrainconfig.learning_rate,
            weight_decay=retrainconfig.weight_decay,
        )

        best_loss = float("inf")
        best_epoch = 0
        best_val_accuracy = 0.0
        history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        successful_optimizer_steps = 0
        overflow_skipped_steps = 0
        patience = 10
        window = 5
        patience_counter = 0
        val_losses = []
        best_moving_avg = float("inf")

        print(f"{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Status':<10}")
        print(f"{'-'*70}")

        require_finite_model_state(model, "initial training state")
        for ep in range(retrainconfig.epochs):
            steps_before_epoch = successful_optimizer_steps
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            pbar = tqdm(train_dl, desc=f"Epoch {ep+1}/{retrainconfig.epochs}", leave=False, ncols=100)
            for x, y in pbar:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                with autocast_context(device, amp_enabled):
                    out = model(x)
                    loss = criterion(out, y)
                require_finite_tensor(out, "training logits")
                require_finite_tensor(loss, "training loss")
                step_result = backward_and_step(loss, optimizer, scaler)
                if step_result.succeeded:
                    successful_optimizer_steps += 1
                    reapply_masks_(model, masks)
                else:
                    overflow_skipped_steps += 1
                running_loss += loss.item() * y.size(0)
                correct += (out.argmax(1) == y).sum().item()
                total += y.size(0)

            if total == 0 or successful_optimizer_steps == steps_before_epoch:
                raise FloatingPointError("Epoch completed with no successful optimizer steps")
            require_finite_optimizer_state(optimizer)
            require_finite_model_state(model, "post-training state")
            train_loss = running_loss / total
            train_acc = correct / total
            val_loss, val_acc = train_utils.compute_metrics(model, val_dl, device)
            require_finite_model_state(model, "post-validation state")
            if not all(math.isfinite(v) for v in (train_loss, train_acc, val_loss, val_acc)):
                raise FloatingPointError("Non-finite epoch metrics")

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)
            val_losses.append(val_loss)
            atomic_torch_save(history, metrics_path)

            status = "Best" if val_loss < best_loss else ""
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = ep + 1
                best_val_accuracy = val_acc
                atomic_torch_save(model.state_dict(), best_checkpoint)

            print(f"{ep+1:<8} {train_loss:<12.4f} {train_acc:<12.4f} {val_loss:<12.4f} {val_acc:<12.4f} {status:<10}")

            if len(val_losses) >= window:
                moving_avg = pd.Series(val_losses).rolling(window=window).mean().iloc[-1]
                if moving_avg < best_moving_avg:
                    best_moving_avg = moving_avg
                    patience_counter = 0
                else:
                    patience_counter += 1
                if patience_counter >= patience:
                    print(f"\nEarly stopping at epoch {ep + 1}")
                    break

        print(f"{'-'*70}")
        print(f"Best Val Loss: {best_loss:.4f} at Epoch {best_epoch}")
        print(f"Saved under: {save_sub}")
        print(f"{'='*70}\n")

        for hook in hooks:
            hook.remove()
        atomic_json_dump(
            {
                **loader_metadata,
                **amp_metadata(device, amp_requested, scaler, amp_init_scale),
                **runtime_provenance(),
                "successful_optimizer_steps": int(successful_optimizer_steps),
                "amp_overflow_skipped_steps": int(overflow_skipped_steps),
                "model_name": "MSLKNet",
                "model_type": "MSLKNet",
                "architecture_variant": architecture_variant,
                "pipeline_role": "data_limited_ablation",
                "excluded_pruning_prefixes": list(
                    pruning_metadata.get("excluded_pruning_prefixes", ())
                ),
                "seed": int(seed),
                "train_fraction": float(fraction),
                "ratio_label": ratio_label,
                "ratios": {str(k): v for k, v in ratio_spec["ratios"].items()},
                **{key: value for key, value in pruning_metadata.items() if key.startswith("global_")},
                "source_pruned_checkpoint": portable_project_path(prune_path),
                "source_pruned_checkpoint_sha256": sha256_file(prune_path),
                "source_pruning_metadata_sha256": sha256_file(f"{prune_path}.metadata.json"),
                "source_training_fingerprint": pruning_metadata.get("source_training_fingerprint"),
                "source_pruning_fingerprint": pruning_metadata.get("source_fingerprint"),
                "optimizer": "AdamW",
                "epochs": int(retrainconfig.epochs),
                "batch_size": int(retrainconfig.batch_size),
                "learning_rate": float(retrainconfig.learning_rate),
                "weight_decay": float(retrainconfig.weight_decay),
                "source_pruning_mask": portable_project_path(
                    pruning_mask_path(prune_path)
                ),
                "source_pruning_mask_sha256": sha256_file(
                    pruning_mask_path(prune_path)
                ),
                "best_epoch": int(best_epoch),
                "epochs_completed": int(len(history["train_loss"])),
                "best_validation_loss": float(best_loss),
                "best_validation_accuracy": float(best_val_accuracy),
                "output_checkpoint": portable_project_path(best_checkpoint),
                "output_checkpoint_sha256": sha256_file(best_checkpoint),
            },
            metadata_path,
        )
        return save_sub


def run_data_limited_pruning_phase(
    fractions, seeds, ratio_specs, overwrite=False, subset_seed=DATA_LIMITED_SUBSET_SEED
):
    ensure_output_dirs()
    write_data_limited_run_plan(
        "pruning",
        ["MSLKNet"],
        fractions,
        seeds,
        subset_seed,
        ratio_specs=ratio_specs,
    )
    for fraction in fractions:
        for ratio_spec in ratio_specs:
            for seed in seeds:
                run_data_limited_pruning(
                    fraction, seed, ratio_spec, overwrite=overwrite, subset_seed=subset_seed
                )


def run_data_limited_retrain_phase(
    fractions,
    seeds,
    ratio_specs,
    subset_seed=DATA_LIMITED_SUBSET_SEED,
    overwrite=False,
):
    ensure_output_dirs()
    write_data_limited_run_plan(
        "retrain",
        ["MSLKNet"],
        fractions,
        seeds,
        subset_seed,
        ratio_specs=ratio_specs,
    )
    for fraction in fractions:
        for ratio_spec in ratio_specs:
            for seed in seeds:
                run_data_limited_retraining(
                    fraction,
                    seed,
                    ratio_spec,
                    subset_seed=subset_seed,
                    overwrite=overwrite,
                )


def discover_data_limited_test_jobs(
    models_to_run,
    fractions,
    seeds,
    subset_seed=DATA_LIMITED_SUBSET_SEED,
    checkpoint_types=None,
    ratio_specs=None,
):
    jobs = []
    selected_types = set(checkpoint_types or ["trained", "pruned", "retrained"])
    allowed_ratio_labels = None
    if ratio_specs is not None:
        allowed_ratio_labels = {
            sanitize_label(ratio_to_label(item["ratios"], "selective"))
            for item in ratio_specs
        }
    fraction_order = {float(fraction): index for index, fraction in enumerate(fractions)}
    model_order = {
        train_utils.model_save_name(model): index
        for index, model in enumerate(models_to_run)
    }
    for fraction in fractions:
        label = data_limited_fraction_label(fraction)
        for model_type in models_to_run:
            model_name = train_utils.model_save_name(model_type)
            if "trained" in selected_types:
                for seed in seeds:
                    path = data_limited_checkpoint_path(model_type, fraction, seed)
                    if os.path.isfile(path):
                        jobs.append(
                            {
                                "model_name": model_name,
                                "checkpoint_type": "trained",
                                "type_label": f"trained data-limited ({label})",
                                "ratio": 0,
                                "seed": seed,
                                "path": path,
                                "train_fraction": fraction,
                                "train_fraction_label": label,
                                "subset_seed": subset_seed,
                            }
                        )

            if model_name != "MSLKNet":
                continue

            if "pruned" in selected_types:
                pruned_root = os.path.join(DATA_LIMITED_ROOT, label, "MSLKNet", "pruned")
                if os.path.isdir(pruned_root):
                    for ratio_name in sorted(os.listdir(pruned_root)):
                        if (
                            allowed_ratio_labels is not None
                            and ratio_name not in allowed_ratio_labels
                        ):
                            continue
                        ratio_dir = os.path.join(pruned_root, ratio_name)
                        if not os.path.isdir(ratio_dir):
                            continue
                        ratio = test_utils.parse_ratio_folder(ratio_name)
                        for seed in seeds:
                            path = os.path.join(ratio_dir, f"pruned_model_seed{seed}.pt")
                            if os.path.isfile(path):
                                jobs.append(
                                    {
                                        "model_name": "MSLKNet",
                                        "checkpoint_type": "pruned",
                                        "type_label": f"pruned data-limited (selective, {label})",
                                        "ratio": ratio,
                                        "seed": seed,
                                        "path": path,
                                        "train_fraction": fraction,
                                        "train_fraction_label": label,
                                        "subset_seed": subset_seed,
                                    }
                                )

            if "retrained" in selected_types:
                retrained_root = os.path.join(DATA_LIMITED_ROOT, label, "MSLKNet", "retrained")
                if os.path.isdir(retrained_root):
                    for ratio_name in sorted(os.listdir(retrained_root)):
                        if (
                            allowed_ratio_labels is not None
                            and ratio_name not in allowed_ratio_labels
                        ):
                            continue
                        ratio_dir = os.path.join(retrained_root, ratio_name)
                        if not os.path.isdir(ratio_dir):
                            continue
                        ratio = test_utils.parse_ratio_folder(ratio_name)
                        for seed in seeds:
                            seed_dir = os.path.join(ratio_dir, f"seed_{seed}")
                            if not os.path.isdir(seed_dir):
                                continue
                            expected_path = os.path.join(
                                seed_dir,
                                "best_model_MSLKNet_retrained.pt",
                            )
                            if os.path.isfile(expected_path):
                                jobs.append(
                                    {
                                        "model_name": "MSLKNet",
                                        "checkpoint_type": "retrained",
                                        "type_label": f"retrained data-limited (selective, {label})",
                                        "ratio": ratio,
                                        "seed": seed,
                                        "path": expected_path,
                                        "train_fraction": fraction,
                                        "train_fraction_label": label,
                                        "subset_seed": subset_seed,
                                    }
                                )
    type_order = {"trained": 0, "pruned": 1, "retrained": 2}
    return sorted(
        jobs,
        key=lambda job: (
            fraction_order[job["train_fraction"]],
            model_order[job["model_name"]],
            type_order[job["checkpoint_type"]],
            str(job["ratio"]),
            job["seed"],
        ),
    )


def run_data_limited_test_phase(
    models_to_run,
    fractions,
    seeds,
    subset_seed=DATA_LIMITED_SUBSET_SEED,
    checkpoint_types=None,
    overwrite_results=False,
    ratio_specs=None,
):
    ensure_output_dirs()
    checkpoint_types = checkpoint_types or ["trained", "pruned", "retrained"]
    write_data_limited_run_plan(
        "test",
        models_to_run,
        fractions,
        seeds,
        subset_seed,
        checkpoint_types=checkpoint_types,
    )
    test_loader, class_names = test_utils.get_original_test_loader()
    if test_loader is None:
        raise RuntimeError(f"BRISC2025 test dataset was not found: {train_config.test_dir}")
    provenance = test_utils.configured_dataset_provenance()
    dataset_name = getattr(train_config, "dataset_name", "brisc2025_test_dedup_v2") + "_test"
    dataset_specs = [{
        "key": "original",
        "name": dataset_name,
        "display": "BRISC2025 cleaned test",
        "path": train_config.test_dir,
        "loader_obj": test_loader,
        "class_names": list(class_names),
        "num_images": len(test_loader.dataset),
        **provenance,
    }]

    jobs = discover_data_limited_test_jobs(
        models_to_run,
        fractions,
        seeds,
        subset_seed=subset_seed,
        checkpoint_types=checkpoint_types,
        ratio_specs=ratio_specs,
    )
    if not jobs:
        raise RuntimeError("No matching data-limited checkpoints were found for testing.")
    if ratio_specs is not None:
        expected_count = len(fractions) * len(seeds) * sum(
            int("trained" in checkpoint_types) +
            (len(ratio_specs) * sum(kind in checkpoint_types for kind in ("pruned", "retrained")) if train_utils.model_save_name(model) == "MSLKNet" else 0)
            for model in models_to_run
        )
        if len(jobs) != expected_count:
            raise RuntimeError(f"Requested reduced-data evaluation inputs are incomplete: {len(jobs)}/{expected_count}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_runs = len(jobs) * len(dataset_specs)
    print(f"Device: {device}")
    print(f"Data-limited checkpoints: {len(jobs)} | Dataset: {dataset_name} | Runs: {total_runs}")

    results = []
    failures = []
    subset_metadata = {}
    run_index = 0
    for dataset_spec in dataset_specs:
        test_utils.print_dataset_header(
            dataset_spec["name"],
            dataset_spec["path"],
            dataset_spec["num_images"],
            dataset_spec["class_names"],
        )
        for job in jobs:
            run_index += 1
            try:
                if job["model_name"] == "MSLKNet":
                    fraction = job["train_fraction"]
                    if fraction not in subset_metadata:
                        _, _, subset_metadata[fraction] = train_utils.get_loaders(
                            train_fraction=fraction, val_fraction=fraction,
                            subset_seed=subset_seed, loader_seed=job["seed"],
                            return_metadata=True,
                        )
                    if job["checkpoint_type"] == "pruned":
                        metadata_path = f"{job['path']}.metadata.json"
                    else:
                        metadata_path = os.path.join(os.path.dirname(job["path"]),
                            "training_metadata.json" if job["checkpoint_type"] == "trained" else "retraining_metadata.json")
                    with open(metadata_path, encoding="utf-8") as handle:
                        recorded = json.load(handle)
                    _require_completed_status(recorded)
                    validate_subset_identity(recorded, subset_metadata[fraction])
                result = test_utils.test_checkpoint(job, dataset_spec, device)
                result["Ablation"] = "data_limited"
                result["TrainFraction"] = job["train_fraction"]
                result["TrainFraction(%)"] = int(round(job["train_fraction"] * 100))
                result["TrainSubsetSeed"] = subset_seed
                result["TrainSubset"] = job["train_fraction_label"]
                results.append(result)
                test_utils.print_run_result(result, run_index, total_runs)
            except Exception as exc:
                failures.append(
                    {
                        "Dataset": dataset_spec["name"],
                        "Model": job["model_name"],
                        "Type": job["type_label"],
                        "Seed": job["seed"],
                        "Ratio": job["train_fraction_label"],
                        "Checkpoint": job["path"],
                        "Error": str(exc),
                    }
                )
                test_utils.print_run_skip(
                    run_index,
                    total_runs,
                    dataset_spec["name"],
                    job["model_name"],
                    job["type_label"],
                    job["seed"],
                    job["train_fraction_label"],
                    str(exc),
                )
                traceback.print_exc()

    if not results:
        raise RuntimeError("Every selected data-limited test run failed.")
    run_dir = save_ablation_test_results(
        results,
        dataset_specs,
        output_root=DATA_LIMITED_TEST_OUTPUT_ROOT,
        compatibility_root=DATA_LIMITED_RESULTS_ROOT,
        merge_compatibility=not overwrite_results,
        update_compatibility=not failures,
    )
    if failures:
        failure_path = os.path.join(run_dir, "failed_runs.csv")
        pd.DataFrame(failures).to_csv(failure_path, index=False)
        raise RuntimeError(
            f"{len(failures)} data-limited evaluation run(s) failed. "
            f"Partial results: {failure_path}"
        )
    return run_dir


def run_data_limited_full_phase(
    models_to_run,
    fractions,
    seeds,
    ratio_specs=None,
    subset_seed=DATA_LIMITED_SUBSET_SEED,
    overwrite=False,
    overwrite_results=False,
):
    run_data_limited_training_phase(
        models_to_run,
        fractions,
        seeds,
        subset_seed=subset_seed,
        overwrite=overwrite,
    )
    if "MSLKNet" in [train_utils.model_save_name(model) for model in models_to_run]:
        run_data_limited_pruning_phase(
            fractions, seeds, ratio_specs or [], overwrite=overwrite, subset_seed=subset_seed
        )
        run_data_limited_retrain_phase(
            fractions,
            seeds,
            ratio_specs or [],
            subset_seed=subset_seed,
            overwrite=overwrite,
        )
    return run_data_limited_test_phase(
        models_to_run,
        fractions,
        seeds,
        subset_seed=subset_seed,
        checkpoint_types=["trained", "pruned", "retrained"],
        overwrite_results=overwrite_results,
        ratio_specs=ratio_specs,
    )


PHASES = {
    "1": ("train", "Train ablation models only"),
    "2": ("pruning", "Prune trained ablation checkpoints only"),
    "3": ("retrain", "Retrain pruned ablation checkpoints only"),
    "4": ("full", "Run train -> pruning -> retrain"),
    "5": ("test", "Test available ablation checkpoints"),
    "6": ("data_limited_train", "Train data-limited ablation checkpoints"),
    "7": ("data_limited_pruning", "Prune data-limited MSLKNet checkpoints"),
    "8": ("data_limited_retrain", "Retrain data-limited pruned MSLKNet checkpoints"),
    "9": ("data_limited_full", "Run data-limited train -> MSLKNet prune -> MSLKNet retrain -> test"),
    "10": ("data_limited_test", "Test data-limited checkpoints"),
}


def phase_needs_ratios(phase):
    return phase in ("pruning", "retrain", "full")


def write_run_plan(phase, selected_keys, ratio_plan, seeds):
    rows = []
    for key in selected_keys:
        spec = ABLATION_SPECS[key]
        if ratio_plan and key in ratio_plan:
            ratio_specs = ratio_plan[key] or [None]
        else:
            ratio_specs = [None]
        for ratio_spec in ratio_specs:
            ratio_label = "N/A"
            if ratio_spec is not None:
                ratio_label = ratio_to_label(
                    ratio_spec["ratios"],
                    spec.pruning_mode,
                    global_scope=ratio_spec.get("global_scope"),
                    global_prune_count=ratio_spec.get("global_prune_count"),
                )
            rows.append(
                {
                    "phase": phase,
                    "ablation_key": key,
                    "model_name": spec.name,
                    "description": spec.description,
                    "kernels": ",".join(str(k) for k in spec.kernels),
                    "pruning_mode": spec.pruning_mode,
                    "ratio_label": ratio_label,
                    "seeds": ",".join(str(seed) for seed in seeds),
                    "train_epochs": train_config.epochs,
                    "retrain_epochs": retrainconfig.epochs,
                    "train_lr": train_config.learning_rate,
                    "retrain_lr": retrainconfig.learning_rate,
                    "batch_size": train_config.batch_size,
                }
            )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = os.path.join(
        SUMMARY_ROOT,
        f"ablation_{phase}_run_plan_{timestamp}.csv",
    )
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Run plan saved to: {path}")


def prompt_ratio_plan(selected_keys):
    ratio_plan = {}
    for key in selected_keys:
        spec = ABLATION_SPECS[key]
        defaults = ", ".join(default_ratio_labels(key))
        print(f"\n[{spec.name}]")
        print(f"  {spec.description}")
        print(f"  Approved default ratio(s): {defaults}")

        if key == "gmp":
            text = input(
                "  9x9/15x15 pruning pairs (Enter for approved 6080): "
            ).strip()
            if not text:
                ratio_plan[key] = copy_ratio_specs(DEFAULT_RATIO_PLAN[key])
                continue
            combos = parse_pair_ratio_list(text, 9, 15)
            if not combos:
                raise ValueError(
                    "No 9x9/15x15 pruning pair was provided for "
                    f"{spec.name}."
                )
            ratio_plan[key] = [{"ratios": combo} for combo in combos]

        elif key in (
                                                ):
            text = input(
                "  9x9/15x15 pruning pairs "
                "(Enter for primary 6080 control): "
            ).strip()
            if not text:
                ratio_plan[key] = copy_ratio_specs(DEFAULT_RATIO_PLAN[key])
                continue
            combos = parse_pair_ratio_list(text, 9, 15)
            if not combos:
                raise ValueError(
                    "No 9x9/15x15 pruning pair was provided for "
                    f"{spec.name}."
                )
            ratio_plan[key] = [{"ratios": combo} for combo in combos]

        elif key in ("maxpooling", "flatten"):
            ablation_label = (
                "max-pooling" if key == "maxpooling" else "GAP-to-Flatten"
            )
            text = input(
                "  9x9/15x15 pruning pairs "
                f"(Enter for approved {ablation_label} 6080): "
            ).strip()
            if not text:
                ratio_plan[key] = copy_ratio_specs(DEFAULT_RATIO_PLAN[key])
                continue
            combos = parse_pair_ratio_list(text, 9, 15)
            if not combos:
                raise ValueError(
                    "No 9x9/15x15 pruning pair was provided for "
                    f"{spec.name}."
                )
            ratio_plan[key] = [{"ratios": combo} for combo in combos]

        elif key == "no15":
            text = input("  9x9 pruning ratio(s) for remaining large filter (Enter for approved defaults): ").strip()
            if not text:
                ratio_plan[key] = copy_ratio_specs(DEFAULT_RATIO_PLAN[key])
                continue
            ratios = parse_single_ratio_list(text)
            if not ratios:
                raise ValueError("No 9x9 pruning ratio was provided for no15 ablation.")
            ratio_plan[key] = [{"ratios": {9: ratio}} for ratio in ratios]

        elif key == "no9":
            text = input("  15x15 pruning ratio(s) for remaining large filter (Enter for approved defaults): ").strip()
            if not text:
                ratio_plan[key] = copy_ratio_specs(DEFAULT_RATIO_PLAN[key])
                continue
            ratios = parse_single_ratio_list(text)
            if not ratios:
                raise ValueError("No 15x15 pruning ratio was provided for no9 ablation.")
            ratio_plan[key] = [{"ratios": {15: ratio}} for ratio in ratios]

        elif key == "no3":
            text = input(
                "  9x9/15x15 pruning pairs "
                "(Enter for approved 6080 and 7090 controls): "
            ).strip()
            if not text:
                ratio_plan[key] = copy_ratio_specs(DEFAULT_RATIO_PLAN[key])
                continue
            combos = parse_pair_ratio_list(text, 9, 15)
            if not combos:
                raise ValueError("No 9x9/15x15 pruning pair was provided for no3 ablation.")
            ratio_plan[key] = [{"ratios": combo} for combo in combos]

        elif key == "with21":
            print("  Enter 9x9/15x15/21x21 pruning triplets.")
            text = input("  Format examples: 608090 or 60,80,90; Enter for approved defaults: ").strip()
            if not text:
                ratio_plan[key] = copy_ratio_specs(DEFAULT_RATIO_PLAN[key])
                continue
            combos = parse_triplet_ratio_list(text)
            if not combos:
                raise ValueError("No 9x9/15x15/21x21 pruning triplet was provided for with21 ablation.")
            ratio_plan[key] = [{"ratios": combo} for combo in combos]

        elif spec.pruning_mode == "global":
            use_default = input("  Use approved global defaults above? (Enter=yes, custom=no): ").strip().lower()
            if use_default in ("", "y", "yes"):
                ratio_plan[key] = copy_ratio_specs(DEFAULT_RATIO_PLAN[key])
                continue
            if use_default not in ("n", "no", "custom"):
                raise ValueError("For global pruning, press Enter for approved defaults or enter custom.")
            global_scope = DEFAULT_RATIO_PLAN[key][0]["global_scope"]
            if spec.global_target_kernels is None:
                print("  Global pruning target: all Conv2d weights in the model")
            else:
                kernels = ", ".join(f"{k}x{k}" for k in spec.global_target_kernels)
                print(f"  Global pruning target: spatial Conv2d weights ({kernels})")
            if spec.excluded_pruning_prefixes:
                print("  Excluded module prefixes: " + ", ".join(spec.excluded_pruning_prefixes))
            text = input("  Global pruning ratio(s), e.g. 60 70 80: ").strip()
            ratios = parse_single_ratio_list(text)
            if not ratios:
                raise ValueError("No global pruning ratio was provided for global ablation.")
            ratio_plan[key] = [{"ratios": {"global": ratio}, "global_scope": global_scope} for ratio in ratios]

    return ratio_plan


def print_summary(phase, selected_keys, ratio_plan, seeds):
    print("\n" + "=" * 70)
    print("Ablation Run Summary")
    print("=" * 70)
    print(f"Phase: {phase}")
    print(f"Output root: {ABLATION_ROOT}")
    print(f"Seeds: {seeds}")
    print(f"Training hyperparameters: epochs={train_config.epochs}, lr={train_config.learning_rate}, batch={train_config.batch_size}")
    print(f"Retraining hyperparameters: epochs={retrainconfig.epochs}, lr={retrainconfig.learning_rate}, batch={retrainconfig.batch_size}")
    print("\nSelected ablations:")
    for key in selected_keys:
        spec = ABLATION_SPECS[key]
        labels = ["N/A"]
        if ratio_plan and key in ratio_plan:
            labels = [
                ratio_to_label(r["ratios"], spec.pruning_mode, global_scope=r.get("global_scope"), global_prune_count=r.get("global_prune_count"))
                for r in ratio_plan[key]
            ] or ["N/A (head-only; pruning not applicable)"]
        print(f"  - {spec.name}: {spec.description}")
        print(f"    kernels={spec.kernels}; ratios={labels}")
    print("=" * 70)


def run_training_phase(selected_keys, seeds, overwrite=False):
    ensure_output_dirs()
    write_run_plan("train", selected_keys, {}, seeds)

    for key in selected_keys:
        spec = ABLATION_SPECS[key]
        print(f"\n{'#'*70}")
        print(f"# Ablation Training: {spec.name}")
        print(f"# {spec.description}")
        print(f"{'#'*70}")
        if spec.pruning_mode == "global":
            print("Global pruning ablation has no separate training step.")
            print("It will use checkpoints/proposed_model/MSLKNet/trained seed checkpoints during pruning.")
            continue
        for seed in seeds:
            run_ablation_training(spec, seed, overwrite=overwrite)


def run_pruning_phase(selected_keys, ratio_plan, seeds, overwrite=False, source_checkpoint=None):
    ensure_output_dirs()
    write_run_plan("pruning", selected_keys, ratio_plan, seeds)

    for key in selected_keys:
        spec = ABLATION_SPECS[key]
        print(f"\n{'#'*70}")
        print(f"# Ablation Pruning: {spec.name}")
        print(f"# {spec.description}")
        print(f"{'#'*70}")

        for ratio_spec in ratio_plan[key]:
            for seed in seeds:
                run_ablation_pruning(
                    spec, seed, ratio_spec, overwrite=overwrite, source_checkpoint=source_checkpoint
                )


def run_retrain_phase(selected_keys, ratio_plan, seeds, overwrite=False):
    ensure_output_dirs()
    sync_retrain_dataset_paths()
    write_run_plan("retrain", selected_keys, ratio_plan, seeds)

    for key in selected_keys:
        spec = ABLATION_SPECS[key]
        print(f"\n{'#'*70}")
        print(f"# Ablation Retraining: {spec.name}")
        print(f"# {spec.description}")
        print(f"{'#'*70}")
        for ratio_spec in ratio_plan[key]:
            for seed in seeds:
                run_ablation_retraining(
                    spec, seed, ratio_spec, overwrite=overwrite
                )


def run_full_pipeline(selected_keys, ratio_plan, seeds, overwrite=False):
    ensure_output_dirs()
    sync_retrain_dataset_paths()
    write_run_plan("full", selected_keys, ratio_plan, seeds)

    for key in selected_keys:
        spec = ABLATION_SPECS[key]
        print(f"\n{'#'*70}")
        print(f"# Ablation Full Pipeline: {spec.name}")
        print(f"# {spec.description}")
        print(f"{'#'*70}")

        if spec.pruning_mode == "global":
            print("Skipping training step for global pruning ablation.")
            print("Using existing MSLKNet trained checkpoints as pruning inputs.")
        else:
            for seed in seeds:
                run_ablation_training(spec, seed, overwrite=overwrite)
        for ratio_spec in ratio_plan[key]:
            for seed in seeds:
                run_ablation_pruning(
                    spec, seed, ratio_spec, overwrite=overwrite
                )
            for seed in seeds:
                run_ablation_retraining(
                    spec, seed, ratio_spec, overwrite=overwrite
                )


def print_phase_menu():
    print("=" * 70)
    print("       MSLKNet Ablation Experiment")
    print("=" * 70)
    print("\nExecution Phase:")
    print("  1. Train ablation models")
    print("  2. Prune trained ablation models")
    print("  3. Retrain pruned ablation models")
    print("  4. Full pipeline (train -> pruning -> retrain)")
    print("  5. Test available ablation checkpoints")
    print("  6. Train data-limited models")
    print("  7. Prune data-limited MSLKNet checkpoints")
    print("  8. Retrain data-limited pruned MSLKNet checkpoints")
    print("  9. Data-limited full pipeline (train -> MSLKNet prune -> MSLKNet retrain -> test)")
    print(" 10. Test data-limited checkpoints")


def prompt_phase():
    print_phase_menu()
    phase_input = input("\nSelect phase (must enter 1-10): ").strip()
    if phase_input not in PHASES:
        raise ValueError("Phase selection requires explicit approval: enter one of 1-10.")
    return PHASES[phase_input][0]


def prompt_ablation_selection():
    print("\nAblation models:")
    for idx, key in enumerate(ABLATION_ORDER, 1):
        spec = ABLATION_SPECS[key]
        print(f"  {idx}. {spec.name:<28} {spec.description}")

    print("  non_stem: select every ablation above except the five stem/input variants")

    selection_input = input("\nSelect ablation(s) (comma-separated, Enter for all): ").strip()
    selected_keys = parse_ablation_selection(selection_input)
    if not selected_keys:
        raise ValueError("No valid ablation models selected.")
    return selected_keys


def prompt_seeds():
    seed_input = input("Seeds to run (Enter for 1,10,11,100,110): ").strip()
    return parse_seed_input(seed_input)


def prompt_test_options():
    print("\nTest checkpoint types:")
    print("  1. Trained (unpruned) ablation checkpoints")
    print("  2. Pruned-only ablation checkpoints")
    print("  3. Pruned + retrained ablation checkpoints")
    type_input = input("Select type(s) (comma-separated, Enter for all): ").strip().lower()
    type_map = {"1": "trained", "2": "pruned", "3": "retrained"}
    if type_input in ("", "all"):
        checkpoint_types = ["trained", "pruned", "retrained"]
    else:
        checkpoint_types = []
        for item in re.split(r"[,\s]+", type_input):
            value = type_map.get(item, item)
            if value in ("trained", "pruned", "retrained") and value not in checkpoint_types:
                checkpoint_types.append(value)
    if not checkpoint_types:
        raise ValueError("No valid test checkpoint type was selected.")
    print("\nTest dataset: BRISC2025 cleaned test (fixed)")
    print(f"  path={train_config.test_dir}")
    return {"checkpoint_types": checkpoint_types}


def prompt_data_limited_models():
    print("\nData-limited models:")
    for index, model_type in enumerate(DATA_LIMITED_MODELS, 1):
        print(f"  {index}. {train_utils.model_save_name(model_type)}")
    model_input = input("Select model(s) (comma-separated, Enter for all): ").strip()
    models_to_run = parse_data_limited_models(model_input)
    if not models_to_run:
        raise ValueError("No valid data-limited model was selected.")
    return models_to_run


def prompt_data_limited_fractions():
    print("\nTrain/validation fractions:")
    for index, fraction in enumerate(DATA_LIMITED_FRACTIONS, 1):
        print(
            f"  {index}. {data_limited_fraction_display(fraction):<5} "
            f"({data_limited_fraction_label(fraction)})"
        )
    fraction_input = input("Select fraction(s) by number (comma-separated, Enter for all): ").strip()
    fractions = parse_data_limited_fraction_selection(fraction_input)
    if not fractions:
        raise ValueError("No valid train fraction was selected.")
    return fractions


def discover_existing_mslknet_ratio_labels():
    root = train_config.pruned_model_dir("MSLKNet")
    if not os.path.isdir(root):
        return []
    return sorted(name for name in os.listdir(root) if os.path.isdir(os.path.join(root, name)))


def prompt_data_limited_ratio_specs():
    existing = discover_existing_mslknet_ratio_labels()
    print("\nMSLKNet pruning ratios for data-limited prune/retrain:")
    if existing:
        print(f"  Existing main-experiment ratio folders: {', '.join(existing)}")
    print("  Enter explicit 9x9/15x15 pairs. Examples: 6080 7090 or 60,80 70,90")
    ratio_input = input("Ratios (required): ").strip()
    return parse_data_limited_ratio_specs(ratio_input)


def prompt_data_limited_test_options():
    print("\nData-limited checkpoint types:")
    print("  1. Trained checkpoints")
    print("  2. Pruned-only MSLKNet checkpoints")
    print("  3. Pruned + retrained MSLKNet checkpoints")
    type_input = input("Select type(s) (comma-separated, Enter for all): ").strip().lower()
    type_map = {"1": "trained", "2": "pruned", "3": "retrained"}
    if type_input in ("", "all"):
        checkpoint_types = ["trained", "pruned", "retrained"]
    else:
        checkpoint_types = []
        for item in re.split(r"[,\s]+", type_input):
            value = type_map.get(item, item)
            if value in ("trained", "pruned", "retrained") and value not in checkpoint_types:
                checkpoint_types.append(value)
    if not checkpoint_types:
        raise ValueError("No valid data-limited checkpoint type was selected.")
    return checkpoint_types


def dispatch_phase(
    phase,
    selected_keys,
    ratio_plan,
    seeds,
    test_options=None,
    overwrite=False,
    source_checkpoint=None,
):
    if phase == "train":
        run_training_phase(selected_keys, seeds, overwrite=overwrite)
    elif phase == "pruning":
        run_pruning_phase(
            selected_keys, ratio_plan, seeds, overwrite=overwrite, source_checkpoint=source_checkpoint
        )
    elif phase == "retrain":
        run_retrain_phase(
            selected_keys, ratio_plan, seeds, overwrite=overwrite
        )
    elif phase == "full":
        run_full_pipeline(
            selected_keys, ratio_plan, seeds, overwrite=overwrite
        )
    elif phase == "test":
        run_ablation_test_phase(selected_keys, seeds, test_options or {}, ratio_plan=ratio_plan)
    else:
        raise ValueError(f"Unsupported phase: {phase}")


def dispatch_data_limited_phase(
    phase,
    models_to_run,
    fractions,
    seeds,
    ratio_specs=None,
    checkpoint_types=None,
    overwrite=False,
    subset_seed=DATA_LIMITED_SUBSET_SEED,
):
    if phase == "data_limited_train":
        run_data_limited_training_phase(
            models_to_run, fractions, seeds, subset_seed=subset_seed, overwrite=overwrite
        )
    elif phase == "data_limited_pruning":
        run_data_limited_pruning_phase(
            fractions, seeds, ratio_specs or [], subset_seed=subset_seed, overwrite=overwrite
        )
    elif phase == "data_limited_retrain":
        run_data_limited_retrain_phase(
            fractions, seeds, ratio_specs or [], subset_seed=subset_seed, overwrite=overwrite
        )
    elif phase == "data_limited_test":
        run_data_limited_test_phase(
            models_to_run,
            fractions,
            seeds,
            checkpoint_types=checkpoint_types,
            overwrite_results=overwrite,
            subset_seed=subset_seed,
            ratio_specs=ratio_specs,
        )
    elif phase == "data_limited_full":
        run_data_limited_full_phase(
            models_to_run,
            fractions,
            seeds,
            ratio_specs=ratio_specs,
            subset_seed=subset_seed,
            overwrite=overwrite,
            overwrite_results=overwrite,
        )
    else:
        raise ValueError(f"Unsupported data-limited phase: {phase}")


def _json_object_without_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def build_cli_ratio_plan(selected_keys, ratio_text="", ratio_plan_path=None, ratio_map=None):
    """Resolve a non-interactive pruning plan without silent fallbacks."""
    if sum(bool(value) for value in (str(ratio_text).strip(), ratio_plan_path, ratio_map)) > 1:
        raise ValueError("Use exactly one of --ratios, --ratio-plan, or --ratio-map")
    if ratio_plan_path or ratio_map:
        if ratio_plan_path:
            with open(ratio_plan_path, encoding="utf-8-sig") as handle:
                text = handle.read()
        else:
            text = ratio_map
        payload = json.loads(text, object_pairs_hook=_json_object_without_duplicates)
        return normalize_ratio_plan(payload, ABLATION_SPECS, selected_keys)
    ratio_plan = {}
    explicit_pairs = (
        parse_pair_ratio_list(ratio_text, 9, 15)
        if str(ratio_text).strip()
        else []
    )
    for key in selected_keys:
        spec = ABLATION_SPECS[key]
        if explicit_pairs:
            if spec.pruning_mode != "selective":
                raise ValueError(
                    "--ratios currently accepts 9x9/15x15 pairs only for "
                    f"selective ablations; {key} uses {spec.pruning_mode}."
                )
            ratio_plan[key] = [
                {"ratios": dict(pair)} for pair in explicit_pairs
            ]
            continue
        defaults = DEFAULT_RATIO_PLAN.get(key) or []
        if not defaults:
            raise ValueError(
                f"No default pruning ratio is registered for {key}; pass "
                "--ratios for a selective 9x9/15x15 ablation or use the "
                "interactive menu for other pruning modes."
            )
        ratio_plan[key] = copy_ratio_specs(defaults)
    return normalize_ratio_plan(ratio_plan, ABLATION_SPECS, selected_keys)


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Run BRISC2025 ablations non-interactively."
    )
    parser.add_argument(
        "--phase",
        choices=["train", "pruning", "retrain", "full", "test"],
        required=True,
    )
    parser.add_argument(
        "--ablations",
        default="",
        help="Comma-separated ablation keys, names, or menu numbers.",
    )
    parser.add_argument("--seeds", default="1,10,11,100,110")
    parser.add_argument("--group", choices=["structural", "reduced-data"], default="structural")
    parser.add_argument("--models", default=",".join(DATA_LIMITED_MODELS), help="Models for the reduced-data group.")
    parser.add_argument("--fractions", default="5%,10%,25%,50%", help="Reduced train AND validation fractions: 5%, 10%, 25%, 50%")
    parser.add_argument("--subset-seed", type=int, default=DATA_LIMITED_SUBSET_SEED)
    parser.add_argument("--ratio-plan", default=None, help="JSON file mapping ablation keys to explicit ratio specs.")
    parser.add_argument("--ratio-map", default=None, help="Inline JSON mapping with the same schema as --ratio-plan.")
    parser.add_argument("--source-checkpoint", default=None, help="Read-only canonical Dense source for a single global-pruning key and seed.")
    parser.add_argument(
        "--ratios",
        default="",
        help=(
            "Optional 9x9/15x15 pruning pairs such as 6080 or "
            "'6080 7090'. Registered defaults are used when omitted."
        ),
    )
    parser.add_argument(
        "--test-types",
        default="trained,pruned,retrained",
        help="Comma-separated checkpoint types for --phase test.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--retrain-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="use_amp", action="store_true")
    amp_group.add_argument("--no-amp", dest="use_amp", action="store_false")
    parser.set_defaults(use_amp=None)
    parser.add_argument("--amp-init-scale", type=float, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace matching model/seed/ratio outputs.",
    )
    parser.add_argument(
        "--overwrite-results",
        action="store_true",
        help="Replace, rather than merge, the canonical ablation result table.",
    )
    return parser


def cli_main(args):
    if args.overwrite_results and args.phase != "test":
        raise ValueError("--overwrite-results is valid only for --phase test")
    seeds = parse_seed_input(args.seeds)
    if set(seeds) - {1, 10, 11, 100, 110}:
        raise ValueError("The paper pipeline retains the actual seeds 1,10,11,100,110")
    for key in ("epochs", "retrain_epochs", "batch_size"):
        value = getattr(args, key)
        if value is not None and value <= 0:
            raise ValueError(f"--{key.replace('_', '-')} must be positive")
    if args.epochs is not None:
        train_config.epochs = int(args.epochs)
    if args.retrain_epochs is not None:
        retrainconfig.epochs = int(args.retrain_epochs)
    if args.batch_size is not None:
        train_config.batch_size = int(args.batch_size)
        retrainconfig.batch_size = int(args.batch_size)
    if args.use_amp is not None:
        train_config.use_amp = bool(args.use_amp)
        retrainconfig.use_amp = bool(args.use_amp)
    if args.amp_init_scale is not None:
        if not math.isfinite(args.amp_init_scale) or args.amp_init_scale <= 0.0:
            raise ValueError("--amp-init-scale must be positive")
        train_config.amp_init_scale = float(args.amp_init_scale)
        retrainconfig.amp_init_scale = float(args.amp_init_scale)

    test_options = None
    if args.phase == "test":
        checkpoint_types = [
            item.strip().lower()
            for item in args.test_types.split(",")
            if item.strip()
        ]
        invalid = set(checkpoint_types) - {"trained", "pruned", "retrained"}
        if invalid or not checkpoint_types:
            raise ValueError(
                f"Invalid --test-types values: {sorted(invalid)}"
            )
        test_options = {
            "checkpoint_types": list(dict.fromkeys(checkpoint_types)),
            "overwrite_results": bool(args.overwrite_results),
        }

    if args.group == "reduced-data":
        if args.ablations or args.ratio_plan or args.ratio_map or args.source_checkpoint:
            raise ValueError("Reduced-data uses --models, --fractions and --ratios; structural/source options are invalid")
        if args.subset_seed != DATA_LIMITED_SUBSET_SEED:
            raise ValueError("The paper reduced-data subsets are fixed at --subset-seed 42")
        models_to_run = parse_data_limited_models(args.models)
        parts = [part for part in re.split(r"[,\s]+", args.fractions.strip()) if part]
        if any(float(part.rstrip("%")) > 1 for part in parts) or all(part.isdigit() for part in parts):
            fractions = [normalize_data_limited_fraction(float(part.rstrip("%")) / 100) for part in parts]
        else:
            fractions = [normalize_data_limited_fraction(value) for value in parse_data_limited_fractions(args.fractions)]
        fractions = list(dict.fromkeys(fractions))
        if not fractions:
            raise ValueError("At least one reduced-data fraction is required")
        if args.phase in ("pruning", "retrain") and models_to_run != ["MSLKNet"]:
            raise ValueError("Reduced-data pruning/retraining targets MSLKNet only")
        ratio_specs = parse_data_limited_ratio_specs(args.ratios) if args.ratios else None
        if args.phase in ("pruning", "retrain", "full") and "MSLKNet" in models_to_run and not ratio_specs:
            raise ValueError("Reduced-data MSLKNet requires explicit --ratios, e.g. 5070")
        if ratio_specs:
            normalize_ratio_plan({"gmp": ratio_specs}, ABLATION_SPECS, ["gmp"])
        dispatch_data_limited_phase(
            "data_limited_" + args.phase, models_to_run, fractions, seeds,
            ratio_specs=ratio_specs,
            checkpoint_types=test_options["checkpoint_types"] if test_options else None,
            overwrite=args.overwrite or args.overwrite_results,
            subset_seed=args.subset_seed,
        )
        return

    selected_keys = parse_ablation_selection(args.ablations) if args.ablations else []
    if not selected_keys:
        raise ValueError("Structural phases require explicit --ablations")
    if args.source_checkpoint and (
        args.phase != "pruning" or len(selected_keys) != 1 or len(seeds) != 1
        or ABLATION_SPECS[selected_keys[0]].pruning_mode != "global"
    ):
        raise ValueError("--source-checkpoint requires pruning, one global ablation, and one seed")
    explicit_ratios = bool(args.ratios or args.ratio_plan or args.ratio_map)
    ratio_plan = (
        build_cli_ratio_plan(selected_keys, args.ratios, args.ratio_plan, args.ratio_map)
        if phase_needs_ratios(args.phase) or explicit_ratios
        else None
    )

    print_summary(args.phase, selected_keys, ratio_plan, seeds)
    dispatch_phase(
        args.phase,
        selected_keys,
        ratio_plan,
        seeds,
        test_options=test_options,
        overwrite=args.overwrite,
        source_checkpoint=args.source_checkpoint,
    )


def interactive_main():
    ensure_output_dirs()
    phase = prompt_phase()
    if phase.startswith("data_limited"):
        if phase in ("data_limited_pruning", "data_limited_retrain"):
            models_to_run = ["MSLKNet"]
            print("\nData-limited pruning/retraining target: MSLKNet only")
        else:
            models_to_run = prompt_data_limited_models()
        fractions = prompt_data_limited_fractions()
        ratio_specs = []
        if phase in ("data_limited_pruning", "data_limited_retrain") or (
            phase == "data_limited_full"
            and "MSLKNet" in [train_utils.model_save_name(model) for model in models_to_run]
        ):
            ratio_specs = prompt_data_limited_ratio_specs()
        checkpoint_types = (
            prompt_data_limited_test_options()
            if phase == "data_limited_test"
            else ["trained", "pruned", "retrained"] if phase == "data_limited_full" else []
        )
        seeds = prompt_seeds()
        print_data_limited_summary(
            phase,
            models_to_run,
            fractions,
            seeds,
            DATA_LIMITED_SUBSET_SEED,
            ratio_specs=ratio_specs,
            checkpoint_types=checkpoint_types,
        )
        approval = input("Proceed with this data-limited ablation run? Type y to approve: ").strip().lower()
        if approval not in ("y", "yes"):
            print("Data-limited ablation run cancelled.")
            return
        overwrite = (
            input(
                "Existing matching outputs are protected. Type OVERWRITE to "
                "replace them, or press Enter for safe mode: "
            ).strip()
            == "OVERWRITE"
        )
        dispatch_data_limited_phase(
            phase,
            models_to_run,
            fractions,
            seeds,
            ratio_specs=ratio_specs,
            checkpoint_types=checkpoint_types,
            overwrite=overwrite,
        )
        print("\n" + "=" * 70)
        print("Ablation Task Completed.")
        print("=" * 70)
        return

    selected_keys = prompt_ablation_selection()
    seeds = prompt_seeds()

    ratio_plan = {}
    if phase_needs_ratios(phase):
        ratio_plan = prompt_ratio_plan(selected_keys)
    test_options = prompt_test_options() if phase == "test" else None

    print_summary(phase, selected_keys, ratio_plan, seeds)
    if test_options:
        print(f"Test checkpoint types: {test_options['checkpoint_types']}")
        print("Test dataset: BRISC2025 cleaned test")
    approval = input("Proceed with this ablation run? Type y to approve: ").strip().lower()
    if approval not in ("y", "yes"):
        print("Ablation run cancelled.")
        return

    overwrite = (
        input(
            "Existing matching outputs are protected. Type OVERWRITE to replace "
            "them, or press Enter for safe mode: "
        ).strip()
        == "OVERWRITE"
    )
    if phase == "test" and test_options is not None:
        test_options["overwrite_results"] = overwrite
    dispatch_phase(
        phase,
        selected_keys,
        ratio_plan,
        seeds,
        test_options=test_options,
        overwrite=overwrite,
    )
    print("\n" + "=" * 70)
    print("Ablation Task Completed.")
    print("=" * 70)


if __name__ == "__main__":
    require_validated_runtime()
    try:
        if len(sys.argv) > 1:
            cli_main(build_arg_parser().parse_args())
        else:
            interactive_main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(130)
    except Exception as exc:
        print(f"\nERROR: {exc}")
        traceback.print_exc()
        sys.exit(1)

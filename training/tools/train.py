import argparse
import hashlib
import json
import os
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import brisc2025 as config
from models import (
    MSLKNET_PROPOSED_ARCHITECTURE,
    advance_slak_mask_after_optimizer_step,
    create_slak_mask,
    get_mslknet,
    get_mslknet_maxpooling,
    get_slak_t,
    get_swin_tiny,
    get_unireplknet_p,
)
from utils.checkpointing import (
    atomic_json_dump,
    portable_project_path,
    atomic_torch_save,
    require_new_outputs,
    validate_checkpoint_metadata,
)
from utils.runtime import require_validated_runtime, runtime_provenance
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


PROPOSED_MODEL_TYPE = "MSLKNet"
MAXPOOL_MODEL_TYPE = "MSLKNet_maxpooling"
OFFICIAL_SLAK_MODEL_TYPE = "SLaK_T"


def normalize_model_type(model_type):
    mt = (model_type or "").lower()
    if mt == "mslknet":
        return PROPOSED_MODEL_TYPE
    if mt in ("mslknet_maxpooling", "mslknet-maxpooling", "mslknetmaxpooling"):
        return MAXPOOL_MODEL_TYPE
    if mt in ("slak", "slak_t", "slak-t", "slak_tiny", "slak-tiny"):
        return OFFICIAL_SLAK_MODEL_TYPE
    if mt in ("van", "van_b1", "van-b1"):
        return "van_b1"
    if mt in ("unireplknet", "unireplknet_p", "unireplknet-p"):
        return "unireplknet_p"
    return model_type


def model_save_name(model_type):
    normalized = normalize_model_type(model_type)
    if normalized in (PROPOSED_MODEL_TYPE, MAXPOOL_MODEL_TYPE):
        return normalized
    return normalized.lower()


def initialization_metadata():
    """Describe the shared scratch-training initialization policy."""
    return {
        "initialization_policy": "architecture_native_from_scratch",
        "pretrained_weights": False,
        **runtime_provenance(),
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _select_stratified_fraction(indices, targets, fraction, subset_seed):
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"train_fraction must satisfy 0 < fraction <= 1, got {fraction}")
    indices = np.asarray(indices)
    if fraction >= 1.0:
        return indices

    targets = np.asarray(targets)
    rng = np.random.default_rng(subset_seed)
    class_ids = sorted(np.unique(targets[indices]))
    class_indices_by_id = {}
    raw_counts = {}
    keep_counts = {}
    target_count = int(round(len(indices) * fraction))
    target_count = min(len(indices), max(len(class_ids), target_count))

    for class_id in class_ids:
        class_indices = indices[targets[indices] == class_id].copy()
        rng.shuffle(class_indices)
        class_indices_by_id[class_id] = class_indices
        raw_count = len(class_indices) * fraction
        raw_counts[class_id] = raw_count
        keep_counts[class_id] = int(np.floor(raw_count))
        if keep_counts[class_id] == 0 and len(class_indices) > 0:
            keep_counts[class_id] = 1

    difference = target_count - sum(keep_counts.values())
    if difference > 0:
        by_remainder = sorted(
            class_ids,
            key=lambda class_id: (
                raw_counts[class_id] - np.floor(raw_counts[class_id]),
                len(class_indices_by_id[class_id]),
            ),
            reverse=True,
        )
        while difference > 0:
            changed = False
            for class_id in by_remainder:
                if keep_counts[class_id] < len(class_indices_by_id[class_id]):
                    keep_counts[class_id] += 1
                    difference -= 1
                    changed = True
                    if difference == 0:
                        break
            if not changed:
                break
    elif difference < 0:
        by_remainder = sorted(
            class_ids,
            key=lambda class_id: (
                raw_counts[class_id] - np.floor(raw_counts[class_id]),
                len(class_indices_by_id[class_id]),
            ),
        )
        while difference < 0:
            changed = False
            for class_id in by_remainder:
                if keep_counts[class_id] > 1:
                    keep_counts[class_id] -= 1
                    difference += 1
                    changed = True
                    if difference == 0:
                        break
            if not changed:
                break

    selected = []
    for class_id in class_ids:
        selected.extend(class_indices_by_id[class_id][:keep_counts[class_id]].tolist())

    selected = np.asarray(selected, dtype=int)
    rng.shuffle(selected)
    return selected


def _class_counts(targets, indices):
    targets = np.asarray(targets)
    values, counts = np.unique(targets[np.asarray(indices)], return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts)}


def _selection_fingerprint(*selections):
    digest = hashlib.sha256()
    for role, dataset, indices in selections:
        root = Path(dataset.root).resolve()
        for index in sorted(int(value) for value in indices):
            path, target = dataset.samples[index]
            relative_path = Path(path).resolve().relative_to(root).as_posix()
            digest.update(f"{role}\0{relative_path}\0{int(target)}\0".encode("utf-8"))
            with open(path, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            digest.update(b"\n")
    return digest.hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_provenance(active_config):
    provenance = {
        "dataset_name": getattr(active_config, "dataset_name", "unknown"),
        "dataset_root": portable_project_path(active_config.train_dir),
    }
    manifest_path = getattr(active_config, "dataset_manifest", None)
    configured_fingerprint = getattr(active_config, "dataset_fingerprint", None)
    if configured_fingerprint:
        provenance["dataset_fingerprint"] = configured_fingerprint
    content_manifest = getattr(active_config, "dataset_content_manifest", None)
    if content_manifest:
        provenance["dataset_content_manifest"] = portable_project_path(content_manifest)
    if manifest_path:
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(
                f"Cleaned dataset manifest is required but missing: {manifest_path}. "
                "Run tools/prepare_brisc2025.py --apply first."
            )
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        fingerprint = manifest.get("cleaned", {}).get("fingerprint")
        expected = configured_fingerprint
        if expected and fingerprint != expected:
            raise ValueError(
                f"BRISC2025 fingerprint mismatch: expected {expected}, found {fingerprint}"
            )
        provenance.update(
            {
                "dataset_manifest": portable_project_path(manifest_path),
                "dataset_fingerprint": fingerprint,
                "dataset_train_images": manifest["cleaned"]["train_images"],
                "dataset_test_images": manifest["cleaned"]["test_images"],
                "dataset_train_class_counts": manifest["cleaned"]["train_class_counts"],
            }
        )
    return provenance


def _validate_class_order(dataset, active_config):
    expected = getattr(active_config, "class_names", None)
    if expected is not None and list(dataset.classes) != list(expected):
        raise ValueError(
            f"Class order mismatch: expected {list(expected)}, found {dataset.classes}"
        )


def _loader_metadata(
    train_idx,
    selected_train_idx,
    val_idx,
    selected_val_idx,
    targets,
    train_fraction,
    val_fraction,
    subset_seed,
):
    return {
        "train_fraction": float(train_fraction),
        "val_fraction": float(val_fraction),
        "subset_seed": int(subset_seed),
        "full_train_samples": int(len(train_idx)),
        "selected_train_samples": int(len(selected_train_idx)),
        "full_validation_samples": int(len(val_idx)),
        "selected_validation_samples": int(len(selected_val_idx)),
        "validation_samples": int(len(selected_val_idx)),
        "full_train_class_counts": _class_counts(targets, train_idx),
        "selected_train_class_counts": _class_counts(targets, selected_train_idx),
        "full_validation_class_counts": _class_counts(targets, val_idx),
        "selected_validation_class_counts": _class_counts(targets, selected_val_idx),
        "validation_class_counts": _class_counts(targets, selected_val_idx),
    }


def get_loaders(
    train_fraction=1.0,
    val_fraction=1.0,
    subset_seed=42,
    loader_seed=42,
    return_metadata=False,
    dataset_config=None,
):
    active_config = dataset_config or config
    size = active_config.image_size
    if isinstance(size, int):
        size = (size, size)
    transform = transforms.Compose(
        [transforms.Lambda(lambda image: image.convert("RGB")), transforms.Resize(size), transforms.ToTensor()]
    )
    train_ds = datasets.ImageFolder(root=active_config.train_dir, transform=transform)
    _validate_class_order(train_ds, active_config)
    provenance = _dataset_provenance(active_config)
    if "dataset_train_images" in provenance:
        if len(train_ds) != int(provenance["dataset_train_images"]):
            raise ValueError(
                f"Cleaned train count mismatch: manifest={provenance['dataset_train_images']}, "
                f"filesystem={len(train_ds)}"
            )
        actual_counts = {
            class_name: int(sum(target == index for target in train_ds.targets))
            for class_name, index in train_ds.class_to_idx.items()
        }
        expected_counts = {
            str(key): int(value)
            for key, value in provenance["dataset_train_class_counts"].items()
        }
        if actual_counts != expected_counts:
            raise ValueError(
                f"Cleaned train class counts mismatch: manifest={expected_counts}, "
                f"filesystem={actual_counts}"
            )
    val_dir = getattr(active_config, "val_dir", None)
    use_predefined_validation = bool(val_dir and os.path.isdir(val_dir))
    split_seed = int(getattr(active_config, "split_seed", 42))

    if use_predefined_validation:
        val_ds = datasets.ImageFolder(root=val_dir, transform=transform)
        if train_ds.class_to_idx != val_ds.class_to_idx:
            raise ValueError(
                f"Train/validation class mapping mismatch: {train_ds.class_to_idx} vs {val_ds.class_to_idx}"
            )
        train_idx = np.arange(len(train_ds.targets))
        val_idx = np.arange(len(val_ds.targets))
        selected_train_idx = _select_stratified_fraction(
            train_idx, train_ds.targets, train_fraction, subset_seed
        )
        selected_val_idx = _select_stratified_fraction(
            val_idx, val_ds.targets, val_fraction, int(subset_seed) + 1
        )
        metadata = {
            "train_fraction": float(train_fraction),
            "val_fraction": float(val_fraction),
            "subset_seed": int(subset_seed),
            "full_train_samples": int(len(train_idx)),
            "selected_train_samples": int(len(selected_train_idx)),
            "full_validation_samples": int(len(val_idx)),
            "selected_validation_samples": int(len(selected_val_idx)),
            "validation_samples": int(len(selected_val_idx)),
            "full_train_class_counts": _class_counts(train_ds.targets, train_idx),
            "selected_train_class_counts": _class_counts(train_ds.targets, selected_train_idx),
            "full_validation_class_counts": _class_counts(val_ds.targets, val_idx),
            "selected_validation_class_counts": _class_counts(val_ds.targets, selected_val_idx),
            "validation_class_counts": _class_counts(val_ds.targets, selected_val_idx),
        }
        split_fingerprint = _selection_fingerprint(
            ("train", train_ds, train_idx), ("validation", val_ds, val_idx)
        )
        selected_fingerprint = _selection_fingerprint(
            ("train", train_ds, selected_train_idx),
            ("validation", val_ds, selected_val_idx),
        )
    else:
        val_ds = train_ds
        train_idx, val_idx = train_test_split(
            np.arange(len(train_ds.targets)),
            test_size=0.2,
            shuffle=True,
            stratify=train_ds.targets,
            random_state=split_seed,
        )
        selected_train_idx = _select_stratified_fraction(
            train_idx, train_ds.targets, train_fraction, subset_seed
        )
        selected_val_idx = _select_stratified_fraction(
            val_idx, train_ds.targets, val_fraction, int(subset_seed) + 1
        )
        metadata = _loader_metadata(
            train_idx,
            selected_train_idx,
            val_idx,
            selected_val_idx,
            train_ds.targets,
            train_fraction,
            val_fraction,
            subset_seed,
        )
        split_fingerprint = _selection_fingerprint(
            ("train", train_ds, train_idx), ("validation", train_ds, val_idx)
        )
        selected_fingerprint = _selection_fingerprint(
            ("train", train_ds, selected_train_idx),
            ("validation", train_ds, selected_val_idx),
        )

    generator = torch.Generator()
    generator.manual_seed(int(loader_seed))
    loaders = (
        DataLoader(
            Subset(train_ds, selected_train_idx),
            batch_size=active_config.batch_size,
            shuffle=True,
            generator=generator,
        ),
        DataLoader(
            Subset(val_ds, selected_val_idx),
            batch_size=active_config.batch_size,
            shuffle=False,
        ),
    )
    metadata.update(provenance)
    metadata.update(
        {
            "split_source": "predefined_validation_directory"
            if use_predefined_validation
            else "stratified_train_split",
            "split_seed": split_seed,
            "loader_seed": int(loader_seed),
            "class_to_idx": dict(train_ds.class_to_idx),
            "split_fingerprint": split_fingerprint,
            "selected_split_fingerprint": selected_fingerprint,
        }
    )
    if return_metadata:
        return loaders + (metadata,)
    return loaders


def build_snip_loader(train_loader, loader_seed):
    """Build a private SNIP loader without advancing the training sampler RNG.

    The upstream SLaK SNIP initializer consumes one batch from the loader it is
    given.  Reusing the epoch-training loader would therefore advance only
    SLaK's shuffle generator and break the shared batch-order protocol.
    """
    generator = torch.Generator()
    generator.manual_seed(int(loader_seed))
    return DataLoader(
        train_loader.dataset,
        batch_size=train_loader.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=train_loader.num_workers,
        collate_fn=train_loader.collate_fn,
        pin_memory=train_loader.pin_memory,
        drop_last=train_loader.drop_last,
    )


def compute_metrics(model, loader, device):
    if len(loader.dataset) == 0:
        raise ValueError("Validation loader must not be empty")
    model.eval()
    criterion = nn.CrossEntropyLoss()
    running_loss, predictions, labels = 0.0, [], []
    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            if not isinstance(outputs, torch.Tensor):
                outputs = outputs.logits
            require_finite_tensor(outputs, "validation logits")
            loss = criterion(outputs, targets)
            require_finite_tensor(loss, "validation loss")
            running_loss += loss.item() * targets.size(0)
            predictions.extend(outputs.argmax(1).cpu().numpy())
            labels.extend(targets.cpu().numpy())
    accuracy = (np.asarray(predictions) == np.asarray(labels)).mean()
    return running_loss / len(loader.dataset), accuracy


def create_model(model_type, num_classes):
    model_type = normalize_model_type(model_type)
    name = model_type.lower()
    if model_type == PROPOSED_MODEL_TYPE:
        return get_mslknet(num_classes, [1, 1, 1])
    if model_type == MAXPOOL_MODEL_TYPE:
        return get_mslknet_maxpooling(num_classes, [1, 1, 1])
    if model_type == OFFICIAL_SLAK_MODEL_TYPE:
        return get_slak_t(num_classes)
    if name == "unireplknet_p":
        return get_unireplknet_p(num_classes)
    if name == "swin_tiny":
        return get_swin_tiny(num_classes=num_classes)
    torchvision_factories = {
        "resnet18": models.resnet18,
        "efficientnetb0": models.efficientnet_b0,
        "mobilenetv2": models.mobilenet_v2,
        "densenet121": models.densenet121,
    }
    if name in torchvision_factories:
        return torchvision_factories[name](weights=None, num_classes=num_classes)
    timm_names = {
        "inception_resnet_v2": "inception_resnet_v2",
        "inception_next_tiny": "inception_next_tiny",
        "xception": "legacy_xception",
        "convnext_pico": "convnext_pico",
        "mobilevitv2_100": "mobilevitv2_100",
        "tiny_vit_5m_224": "tiny_vit_5m_224",
        "deit_tiny_patch16_224": "deit_tiny_patch16_224",
    }
    if name not in timm_names:
        raise ValueError(f"Model is outside the manuscript scope: {model_type}")
    return timm.create_model(timm_names[name], pretrained=False, num_classes=num_classes)


def run_training(
    model_type,
    seed,
    save_dir=None,
    train_fraction=1.0,
    val_fraction=1.0,
    subset_seed=42,
    run_label=None,
    overwrite=False,
):
    model_type = normalize_model_type(model_type)
    model_name = model_save_name(model_type)
    title = run_label or "BRISC2025 Training"
    print(f"\n{'=' * 70}")
    print(f"  {title}: {model_name:<30} Seed: {seed}")
    print(f"{'=' * 70}")

    set_seed(seed)
    if save_dir is None:
        save_dir = config.trained_model_dir(model_name)
    save_subdir = os.path.join(save_dir, f"seed_{seed}")
    best_checkpoint = os.path.join(
        save_subdir, f"best_model_{model_name}.pt"
    )
    metrics_path = os.path.join(save_subdir, "train_val_metrics.pt")
    metadata_path = os.path.join(save_subdir, "training_metadata.json")
    require_new_outputs(
        (best_checkpoint, metrics_path, metadata_path),
        overwrite=overwrite,
        operation=f"training ({model_name}, seed={seed})",
    )
    os.makedirs(save_subdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    amp_requested = bool(getattr(config, "use_amp", True))
    amp_init_scale = float(getattr(config, "amp_init_scale", 128.0))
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

    train_loader, val_loader, loader_metadata = get_loaders(
        train_fraction=train_fraction,
        val_fraction=val_fraction,
        subset_seed=subset_seed,
        loader_seed=seed,
        return_metadata=True,
    )
    print(
        "Data split: "
        f"train={loader_metadata['selected_train_samples']:,}/"
        f"{loader_metadata['full_train_samples']:,} "
        f"({loader_metadata['train_fraction'] * 100:.0f}%), "
        f"val={loader_metadata['selected_validation_samples']:,}/"
        f"{loader_metadata['full_validation_samples']:,} "
        f"({loader_metadata['val_fraction'] * 100:.0f}%), "
        f"subset_seed={loader_metadata['subset_seed']}"
    )
    slak_recipe = None
    if model_type == OFFICIAL_SLAK_MODEL_TYPE:
        slak_update_frequency = int(
            getattr(config, "slak_update_frequency", 400)
        )
        slak_decay_epochs = int(getattr(config, "slak_decay_epochs", 100))
        slak_prune_rate = float(getattr(config, "slak_prune_rate", 0.5))
        slak_min_prune_rate = float(
            getattr(config, "slak_min_prune_rate", 0.005)
        )
        slak_sparsity = float(getattr(config, "slak_sparsity", 0.4))
        slak_recipe = {
            "source": "official SLaK-T architecture and dynamic-sparsity mechanism",
            "general_optimization": "shared BRISC2025 baseline protocol",
            "kernel_size": [51, 49, 47, 13, 5],
            "width_factor": 1.3,
            "decomposed_large_kernels": True,
            "drop_path_rate": 0.0,
            "sparse_init": "snip",
            "snip_batch_loader": (
                "private loader with the same seed; does not advance the "
                "epoch-training sampler"
            ),
            "sparsity": slak_sparsity,
            "prune_mode": "magnitude",
            "growth_mode": "random",
            "redistribution_mode": "none",
            "initial_prune_rate": slak_prune_rate,
            "minimum_prune_rate": slak_min_prune_rate,
            "topology_update_frequency_steps": slak_update_frequency,
            "steps_per_epoch": int(len(train_loader)),
            "topology_update_interval_epochs": float(
                slak_update_frequency / len(train_loader)
            ),
            "prune_rate_decay_epochs": slak_decay_epochs,
            "prune_rate_decay": "clamped cosine; no restart after horizon",
        }
        print(
            "SLaK sparse recipe: "
            f"update every {slak_update_frequency} steps "
            f"(~{slak_update_frequency / len(train_loader):.2f} epochs), "
            f"prune-rate decay={slak_decay_epochs} epochs "
            f"({slak_prune_rate:g}->{slak_min_prune_rate:g}, clamped)"
        )
    model = create_model(model_type, config.num_classes).to(device)
    if slak_recipe is not None:
        depthwise_backend = getattr(
            model, "slak_depthwise_backend", "cutlass_implicit_gemm"
        )
        slak_recipe.update(
            {
                "depthwise_backend": depthwise_backend,
                "mixed_precision_policy": (
                    "FP16 autocast with FP32 input stem and FP32 depthwise "
                    f"convolutions ({depthwise_backend})"
                    if amp_enabled
                    else f"FP32 ({depthwise_backend})"
                ),
                "amp_fp32_exceptions": (
                    ["input_stem_conv", "slak_depthwise_convs"]
                    if amp_enabled
                    else []
                ),
            }
        )
        print(f"SLaK depthwise backend: {depthwise_backend}")
    metadata_payload = {
        **loader_metadata,
        **initialization_metadata(),
        **amp_metadata(device, amp_requested, scaler, amp_init_scale),
        "model_type": model_type,
        "model_name": model_name,
        "architecture_variant": getattr(
            model, "architecture_variant", model_name
        ),
        "pipeline_role": (
            "proposed_model"
            if model_name == PROPOSED_MODEL_TYPE
            else (
                "ablation"
                if model_name.startswith("MSLKNet_")
                else "baseline"
            )
        ),
        "seed": int(seed),
        "epochs": int(config.epochs),
        "batch_size": int(config.batch_size),
        "learning_rate": float(config.learning_rate),
        "weight_decay": float(config.weight_decay),
        "training_status": "running",
        "stop_reason": None,
        "epochs_completed": 0,
        "best_epoch": 0,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "numerical_validation": "finite forward logits/loss and epoch model/optimizer state",
    }
    if slak_recipe is not None:
        metadata_payload["slak_recipe"] = slak_recipe
    atomic_json_dump(metadata_payload, metadata_path)
    best_loss = float("inf")
    best_epoch = 0
    best_val_accuracy = 0.0
    patience, window, patience_counter = 10, 5, 0
    val_losses, best_moving_avg = [], float("inf")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    successful_optimizer_steps = 0
    overflow_skipped_steps = 0
    best_checkpoint_sha256 = None

    def record_progress(training_status, stop_reason=None, error=None):
        metadata_payload.update(
            {
                **amp_metadata(device, amp_requested, scaler, amp_init_scale),
                "training_status": training_status,
                "stop_reason": stop_reason,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "successful_optimizer_steps": int(successful_optimizer_steps),
                "amp_overflow_skipped_steps": int(overflow_skipped_steps),
                "best_epoch": int(best_epoch),
                "epochs_completed": int(len(history["train_loss"])),
                "best_validation_loss": float(best_loss) if best_epoch else None,
                "best_validation_accuracy": float(best_val_accuracy) if best_epoch else None,
                "early_stopping_patience": patience,
                "early_stopping_window": window,
                "early_stopping_counter": int(patience_counter),
                "output_checkpoint": (
                    portable_project_path(best_checkpoint) if best_checkpoint_sha256 else None
                ),
                "output_checkpoint_sha256": best_checkpoint_sha256,
            }
        )
        if training_status in ("completed", "failed"):
            metadata_payload["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        if error is not None:
            metadata_payload["failure"] = {
                "type": type(error).__name__,
                "message": str(error),
            }
        atomic_json_dump(metadata_payload, metadata_path)

    try:
        optimizer = optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        slak_mask = None
        if model_type == OFFICIAL_SLAK_MODEL_TYPE:
            snip_loader = build_snip_loader(train_loader, seed)
            slak_mask = create_slak_mask(
                model=model,
                optimizer=optimizer,
                train_loader=snip_loader,
                device=device,
                epochs=config.epochs,
                update_frequency=slak_update_frequency,
                decay_epochs=slak_decay_epochs,
                prune_rate=slak_prune_rate,
                sparsity=slak_sparsity,
                min_prune_rate=slak_min_prune_rate,
            )
        criterion = nn.CrossEntropyLoss()
        if int(config.epochs) <= 0:
            raise ValueError("Training requires at least one epoch")
        if len(train_loader.dataset) == 0 or len(train_loader) == 0:
            raise ValueError("Training loader must not be empty")
        require_finite_model_state(model, "initial model state")

        print(f"\n{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Status':<10}")
        print("-" * 70)
        stop_reason = "max_epochs"
        for epoch in range(config.epochs):
            model.train()
            running_loss, correct, total = 0.0, 0, 0
            progress = tqdm(train_loader, desc="Batch Progress", leave=False, ncols=80)
            for images, targets in progress:
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                with autocast_context(device, amp_enabled):
                    outputs = model(images)
                    if hasattr(outputs, "logits"):
                        logits = outputs.logits
                        require_finite_tensor(logits, "training logits")
                        loss = criterion(logits, targets)
                        if hasattr(outputs, "aux_logits1") and outputs.aux_logits1 is not None:
                            require_finite_tensor(outputs.aux_logits1, "training auxiliary logits 1")
                            require_finite_tensor(outputs.aux_logits2, "training auxiliary logits 2")
                            loss += 0.3 * (
                                criterion(outputs.aux_logits1, targets)
                                + criterion(outputs.aux_logits2, targets)
                            )
                    else:
                        logits = outputs
                        require_finite_tensor(logits, "training logits")
                        loss = criterion(logits, targets)
                    require_finite_tensor(loss, "training loss")
                if slak_mask is not None and not amp_enabled:
                    loss.backward()
                    slak_mask.step()
                    successful_optimizer_steps += 1
                else:
                    step_result = backward_and_step(loss, optimizer, scaler)
                    if not step_result.succeeded:
                        overflow_skipped_steps += 1
                    else:
                        successful_optimizer_steps += 1
                        if slak_mask is not None:
                            advance_slak_mask_after_optimizer_step(slak_mask)
                running_loss += loss.item() * targets.size(0)
                correct += (logits.argmax(1) == targets).sum().item()
                total += targets.size(0)

            if total == 0:
                raise ValueError("Training epoch produced no samples")
            train_loss, train_accuracy = running_loss / total, correct / total
            require_finite_optimizer_state(optimizer)
            require_finite_model_state(model, "post-training model state")
            val_loss, val_accuracy = compute_metrics(model, val_loader, device)
            require_finite_model_state(model, "validated model state")
            if not np.isfinite([train_loss, train_accuracy, val_loss, val_accuracy]).all():
                raise FloatingPointError("Non-finite epoch metrics; this run must not be reused")
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_accuracy)
            history["val_acc"].append(val_accuracy)
            atomic_torch_save(history, metrics_path)

            val_losses.append(val_loss)
            status = "Best" if val_loss < best_loss else ""
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch + 1
                best_val_accuracy = val_accuracy
                atomic_torch_save(model.state_dict(), best_checkpoint)
                best_checkpoint_sha256 = _file_sha256(best_checkpoint)
            print(
                f"{epoch + 1:<8} {train_loss:<12.4f} {train_accuracy:<12.4f} "
                f"{val_loss:<12.4f} {val_accuracy:<12.4f} {status:<10}"
            )

            if len(val_losses) >= window:
                moving_avg = pd.Series(val_losses).rolling(window=window).mean().iloc[-1]
                if moving_avg < best_moving_avg:
                    best_moving_avg, patience_counter = moving_avg, 0
                else:
                    patience_counter += 1
            record_progress("running")
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                stop_reason = "early_stopping"
                break
        if successful_optimizer_steps == 0:
            raise FloatingPointError("No successful optimizer steps; this run must not be reused")
        record_progress("completed", stop_reason)
    except BaseException as error:
        failure_reason = (
            "non_finite" if isinstance(error, FloatingPointError)
            else "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit))
            else "exception"
        )
        record_progress("failed", failure_reason, error)
        raise
    return best_val_accuracy


AVAILABLE_MODELS = {'1': 'convnext_pico', '2': 'deit_tiny_patch16_224', '3': 'densenet121', '4': 'efficientnetb0', '5': 'inception_next_tiny', '6': 'inception_resnet_v2', '7': 'mobilenetv2', '8': 'mobilevitv2_100', '9': 'resnet18', '10': 'SLaK_T', '11': 'swin_tiny', '12': 'tiny_vit_5m_224', '13': 'unireplknet_p', '14': 'xception', '15': 'MSLKNet'}

PAPER_BASELINE_MODELS = ('convnext_pico', 'deit_tiny_patch16_224', 'densenet121', 'efficientnetb0', 'inception_next_tiny', 'inception_resnet_v2', 'mobilenetv2', 'mobilevitv2_100', 'resnet18', 'SLaK_T', 'swin_tiny', 'tiny_vit_5m_224', 'unireplknet_p', 'xception')


def main_model_names():
    return [AVAILABLE_MODELS[str(key)] for key in sorted(map(int, AVAILABLE_MODELS))]


def baseline_model_names():
    """Return the curated dense baselines, excluding the proposed model."""
    return [
        model_name
        for model_name in main_model_names()
        if model_name != PROPOSED_MODEL_TYPE
    ]


def supported_model_names():
    return [*main_model_names(), MAXPOOL_MODEL_TYPE]


def parse_model_input(model_input):
    text = (model_input or "").strip()
    selection = text.lower().replace("-", "_")
    if not text or selection == "all":
        return main_model_names()
    if selection in ("baseline", "baselines"):
        return baseline_model_names()
    if selection in ("paper", "paper_baseline", "paper_baselines"):
        return list(PAPER_BASELINE_MODELS)
    selected = []
    unknown = []
    for part in (value for value in re.split(r"[,\s]+", text) if value):
        if part in AVAILABLE_MODELS:
            selected.append(AVAILABLE_MODELS[part])
            continue
        normalized = normalize_model_type(part)
        for available in supported_model_names():
            if normalized.lower() == available.lower():
                selected.append(available)
                break
        else:
            unknown.append(part)
    if unknown:
        raise ValueError(
            "Unknown model selection: "
            + ", ".join(unknown)
            + ". Use a menu number, model name, 'baselines', 'paper', "
            "or 'all'."
        )
    if not selected:
        raise ValueError("No models were selected.")
    return list(dict.fromkeys(selected))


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


def training_output_paths(model_type, seed):
    model_name = model_save_name(model_type)
    save_dir = Path(config.trained_model_dir(model_name)) / f"seed_{int(seed)}"
    return {
        "model_name": model_name,
        "save_dir": save_dir,
        "checkpoint": save_dir / f"best_model_{model_name}.pt",
        "metrics": save_dir / "train_val_metrics.pt",
        "metadata": save_dir / "training_metadata.json",
    }


def completed_training_output(model_type, seed):
    """Validate a complete run before treating it as safe to skip."""
    paths = training_output_paths(model_type, seed)
    required = (paths["checkpoint"], paths["metrics"], paths["metadata"])
    existing = [path for path in required if path.is_file()]
    if not existing:
        return False
    if len(existing) != len(required):
        missing = [str(path) for path in required if not path.is_file()]
        raise RuntimeError(
            f"Incomplete training output for {paths['model_name']} seed={seed}. "
            f"Missing: {missing}. Verify the partial run, then rerun with "
            "OVERWRITE only if it should be replaced."
        )
    with open(paths["metadata"], encoding="utf-8") as handle:
        metadata = json.load(handle)
    status = metadata.get("training_status")
    if "training_status" in metadata and status != "completed":
        raise RuntimeError(
            f"Training output for {paths['model_name']} seed={seed} has "
            f"training_status={status!r}; it is not a completed reusable run."
        )
    validate_checkpoint_metadata(
        paths["checkpoint"],
        paths["metadata"],
        expected_model_name=paths["model_name"],
        expected_seed=int(seed),
        expected_dataset_name=config.dataset_name,
        expected_dataset_fingerprint=config.dataset_fingerprint,
        expected_architecture_variant=(
            MSLKNET_PROPOSED_ARCHITECTURE
            if paths["model_name"] == PROPOSED_MODEL_TYPE
            else None
        ),
    )
    return True


def plan_training_jobs(models_to_run, seeds, overwrite=False):
    """Preflight every job so a bad existing artifact fails before training."""
    pending = []
    completed = []
    for model_type in models_to_run:
        for seed in seeds:
            job = (model_type, int(seed))
            if not overwrite and completed_training_output(*job):
                completed.append(job)
            else:
                pending.append(job)
    return pending, completed


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Train BRISC2025 models from scratch.")
    parser.add_argument(
        "--models",
        default=PROPOSED_MODEL_TYPE,
        help=(
            "Comma-separated model names or menu numbers. Use 'baselines' for all "
            "manuscript baselines ('paper' is an alias), "
            "'all' for the fourteen manuscript baselines and MSLKNet."
        ),
    )
    parser.add_argument("--seeds", default="1,10,11,100,110")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="use_amp", action="store_true")
    amp_group.add_argument("--no-amp", dest="use_amp", action="store_false")
    parser.set_defaults(use_amp=None)
    parser.add_argument("--amp-init-scale", type=float, default=None)
    parser.add_argument("--slak-update-frequency", type=int, default=None)
    parser.add_argument("--slak-decay-epochs", type=int, default=None)
    parser.add_argument("--slak-prune-rate", type=float, default=None)
    parser.add_argument("--slak-min-prune-rate", type=float, default=None)
    parser.add_argument("--slak-sparsity", type=float, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace outputs for the same model and seed.",
    )
    return parser


def apply_cli_overrides(args):
    for argument, attribute in (
        (args.epochs, "epochs"),
        (args.batch_size, "batch_size"),
        (args.lr, "learning_rate"),
        (args.use_amp, "use_amp"),
        (args.amp_init_scale, "amp_init_scale"),
        (args.slak_update_frequency, "slak_update_frequency"),
        (args.slak_decay_epochs, "slak_decay_epochs"),
        (args.slak_prune_rate, "slak_prune_rate"),
        (args.slak_min_prune_rate, "slak_min_prune_rate"),
        (args.slak_sparsity, "slak_sparsity"),
    ):
        if argument is not None:
            setattr(config, attribute, argument)
    if float(getattr(config, "amp_init_scale", 0.0)) <= 0.0:
        raise ValueError("--amp-init-scale must be positive")


def run_selected(models_to_run, seeds, overwrite=False):
    models_to_run = list(dict.fromkeys(models_to_run))
    seeds = sorted(set(int(seed) for seed in seeds))
    if not models_to_run:
        raise ValueError("No models were selected.")
    if not seeds:
        raise ValueError("No seeds were selected.")

    pending, completed = plan_training_jobs(
        models_to_run, seeds, overwrite=overwrite
    )
    total = len(pending) + len(completed)
    print("\n" + "=" * 70)
    print("BRISC2025 dense-training plan")
    print("=" * 70)
    print(f"Models: {', '.join(models_to_run)}")
    print(f"Seeds: {seeds}")
    print(f"Jobs: {total} total / {len(completed)} completed / {len(pending)} pending")
    print(f"Mode: {'OVERWRITE' if overwrite else 'safe resume'}")
    print(f"Output: {config.checkpoint_root}")
    for model_type, seed in completed:
        print(
            "SKIP completed and validated: "
            f"{model_save_name(model_type)} seed={seed}"
        )
    if not pending:
        print("\nAll selected training jobs are already complete.")
        return

    failures = []
    for model_type, seed in pending:
        try:
            run_training(model_type, seed, overwrite=overwrite)
        except Exception as exc:
            print(f"\nERROR: training {model_type} seed {seed}: {exc}")
            import traceback

            traceback.print_exc()
            failures.append(f"{model_type}/seed_{seed}: {exc}")
    if failures:
        raise RuntimeError(
            f"{len(failures)} training run(s) failed:\n  - " + "\n  - ".join(failures)
        )


def _prompt_until_valid(prompt, parser, default_value=None):
    while True:
        raw_value = input(prompt).strip()
        if not raw_value and default_value is not None:
            raw_value = default_value
        try:
            return parser(raw_value)
        except ValueError as exc:
            print(f"Invalid selection: {exc}")


def interactive_main():
    print("=" * 70)
    print("BRISC2025 Dense Model Training")
    print("=" * 70)
    print("\nAvailable curated models:")
    for key in sorted(map(int, AVAILABLE_MODELS)):
        model_name = AVAILABLE_MODELS[str(key)]
        category = "proposed" if model_name == PROPOSED_MODEL_TYPE else "baseline"
        print(f"  {key:>2}. {model_name:<24} [{category}]")
    print("\nSelection shortcuts:")
    print("  Enter / baselines : all curated baselines (MSLKNet excluded)")
    print("  paper             : all fourteen manuscript baselines")
    print("  all               : curated baselines + MSLKNet")
    print("  Individual models : comma-separated numbers or names (for example 1,4,7)")

    selected_models = _prompt_until_valid(
        "\nSelect model(s) (Enter for all baselines): ",
        parse_model_input,
        default_value="baselines",
    )
    requested_seeds = _prompt_until_valid(
        "Seeds (Enter for 1,10,11,100,110): ",
        parse_seed_input,
        default_value="all",
    )
    print("\nSelected training plan:")
    print(f"  Models: {', '.join(selected_models)}")
    print(f"  Seeds: {requested_seeds}")
    print(f"  Precision: {'CUDA AMP FP16' if config.use_amp else 'FP32'}")
    print(f"  Output: {config.checkpoint_root}")
    print("  Existing complete runs: validate and skip")

    if input("\nProceed? Type y to start: ").strip().lower() not in {"y", "yes"}:
        print("Training cancelled.")
        return
    overwrite = (
        input(
            "Press Enter for safe resume, or type OVERWRITE to replace "
            "the selected existing runs: "
        ).strip()
        == "OVERWRITE"
    )
    run_selected(selected_models, requested_seeds, overwrite=overwrite)


if __name__ == "__main__":
    require_validated_runtime()
    if len(sys.argv) > 1:
        cli_args = build_arg_parser().parse_args()
        apply_cli_overrides(cli_args)
        run_selected(
            parse_model_input(cli_args.models),
            parse_seed_input(cli_args.seeds),
            overwrite=cli_args.overwrite,
        )
    else:
        interactive_main()

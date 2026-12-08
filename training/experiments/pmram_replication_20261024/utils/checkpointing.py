"""Fail-closed checkpoint, metadata, and pruning-mask helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable, Mapping, Optional

import torch

from utils.runtime import runtime_fingerprint, runtime_provenance


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def portable_project_path(path) -> str:
    """Return a repository-relative path and reject external artifact paths."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError as exc:
        raise ValueError(f"Artifact path is outside the project: {resolved}") from exc


def resolve_project_path(path) -> Path:
    """Resolve a stored relative path without allowing project escape."""
    candidate = Path(path)
    resolved = candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError(f"Stored artifact path is outside the project: {resolved}") from exc
    return resolved


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_path(path) -> tuple[Path, Path]:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    os.close(descriptor)
    return destination, Path(temporary_name)


def atomic_torch_save(value, path) -> None:
    destination, temporary = _atomic_path(path)
    try:
        torch.save(value, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json_dump(value, path) -> None:
    from utils.process_supervision import atomic_json_dump as write_atomic_json
    write_atomic_json(value, path)


def require_new_outputs(paths: Iterable, *, overwrite: bool, operation: str) -> None:
    existing_paths = [Path(path) for path in paths if Path(path).exists()]
    existing = [str(path) for path in existing_paths]
    if existing and not overwrite:
        listing = "\n  - ".join(existing)
        raise FileExistsError(
            f"Refusing to overwrite existing {operation} output(s):\n"
            f"  - {listing}\n"
            "Pass --overwrite only after verifying the model, seed, dataset, "
            "and pruning ratio."
        )
    if overwrite:
        for path in existing_paths:
            if not path.is_file():
                raise IsADirectoryError(
                    f"Refusing to overwrite non-file output path: {path}"
                )
            path.unlink()


def pruning_mask_path(checkpoint_path) -> str:
    return f"{checkpoint_path}.masks.pt"


def summarize_pruning_masks(masks: Mapping[str, torch.Tensor]) -> dict[str, object]:
    """Report structural sparsity from explicit masks, not incidental zeros."""
    if not masks:
        raise ValueError("Cannot summarize an empty pruning-mask collection.")
    total = sum(int(mask.numel()) for mask in masks.values())
    kept = sum(int(mask.to(dtype=torch.bool).sum().item()) for mask in masks.values())
    pruned = total - kept
    return {
        "mask_total": total,
        "mask_kept": kept,
        "mask_pruned": pruned,
        "mask_sparsity": float(pruned / total),
    }


def save_pruning_masks(
    checkpoint_path,
    masks: Mapping[str, torch.Tensor],
    *,
    model_name: str,
    seed: int,
    dataset_name: str,
    dataset_fingerprint,
    ratio_label: str,
    architecture_variant: Optional[str] = None,
) -> str:
    if not masks:
        raise ValueError("Cannot save an empty pruning-mask collection.")
    mask_summary = summarize_pruning_masks(masks)
    payload = {
        "format_version": 1,
        "model_name": str(model_name),
        "seed": int(seed),
        "dataset_name": str(dataset_name),
        "dataset_fingerprint": dataset_fingerprint,
        "ratio_label": str(ratio_label),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        **mask_summary,
        "masks": {
            str(name): mask.detach().to(device="cpu", dtype=torch.bool)
            for name, mask in masks.items()
        },
    }
    if architecture_variant is not None:
        payload["architecture_variant"] = str(architecture_variant)
    path = pruning_mask_path(checkpoint_path)
    atomic_torch_save(payload, path)
    return path


def load_pruning_masks(
    checkpoint_path,
    model,
    *,
    expected_model_name: str,
    expected_seed: int,
    expected_dataset_name: str,
    expected_dataset_fingerprint,
    expected_ratio_label: str,
    expected_architecture_variant: Optional[str] = None,
) -> dict[str, torch.Tensor]:
    path = pruning_mask_path(checkpoint_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Exact pruning mask not found: {path}. Re-run pruning with the "
            "current pipeline; zero-valued weights are not a reliable mask."
        )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError(f"Unsupported pruning-mask payload: {path}")

    expected = {
        "model_name": str(expected_model_name),
        "seed": int(expected_seed),
        "dataset_name": str(expected_dataset_name),
        "dataset_fingerprint": expected_dataset_fingerprint,
        "ratio_label": str(expected_ratio_label),
        "checkpoint_sha256": sha256_file(checkpoint_path),
    }
    if expected_architecture_variant is not None:
        expected["architecture_variant"] = str(
            expected_architecture_variant
        )
    mismatches = {
        key: {"expected": value, "actual": payload.get(key)}
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Pruning-mask provenance mismatch at {path}: {mismatches}")

    named_parameters = dict(model.named_parameters())
    masks = payload.get("masks")
    if not isinstance(masks, dict) or not masks:
        raise ValueError(f"No masks stored in pruning-mask payload: {path}")

    validated = {}
    for name, mask in masks.items():
        if name not in named_parameters:
            raise ValueError(f"Mask parameter is absent from model: {name}")
        if not isinstance(mask, torch.Tensor):
            raise TypeError(f"Mask is not a tensor: {name}")
        parameter = named_parameters[name]
        if tuple(mask.shape) != tuple(parameter.shape):
            raise ValueError(
                f"Mask shape mismatch for {name}: mask={tuple(mask.shape)}, "
                f"parameter={tuple(parameter.shape)}"
            )
        device_mask = mask.to(device=parameter.device, dtype=parameter.dtype)
        if bool((parameter.detach()[device_mask == 0] != 0).any()):
            raise ValueError(
                f"Checkpoint contains non-zero values at pruned positions: {name}"
            )
        validated[name] = device_mask
    return validated


def register_gradient_masks(model, masks: Mapping[str, torch.Tensor]):
    named_parameters = dict(model.named_parameters())
    return [
        named_parameters[name].register_hook(
            lambda gradient, keep_mask=mask: gradient * keep_mask
        )
        for name, mask in masks.items()
    ]


def reapply_masks_(model, masks: Mapping[str, torch.Tensor]) -> None:
    named_parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, mask in masks.items():
            named_parameters[name].mul_(mask)


def _metadata_path_for_checkpoint(checkpoint: Path) -> Path:
    if checkpoint.name.startswith("pruned_model_seed"):
        return Path(f"{checkpoint}.metadata.json")
    if checkpoint.name.endswith("_retrained.pt"):
        return checkpoint.parent / "retraining_metadata.json"
    return checkpoint.parent / "training_metadata.json"


def _inherited_runtime_metadata(metadata: dict, *, seen=None) -> dict | None:
    """Find runtime fields in a legacy artifact's source-checkpoint chain."""
    if metadata.get("runtime_fingerprint") is not None or isinstance(
        metadata.get("software_versions"), dict
    ):
        return metadata
    seen = set() if seen is None else seen
    for key in ("source_pruned_checkpoint", "source_checkpoint"):
        raw_path = metadata.get(key)
        if not raw_path:
            continue
        try:
            source = resolve_project_path(raw_path)
        except (OSError, ValueError):
            return None
        if source in seen:
            return None
        seen.add(source)
        source_metadata = _metadata_path_for_checkpoint(source)
        if not source_metadata.is_file():
            return None
        try:
            with source_metadata.open(encoding="utf-8-sig") as handle:
                payload = json.load(handle)
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        return _inherited_runtime_metadata(payload, seen=seen)
    return None


def validate_checkpoint_metadata(
    checkpoint_path,
    metadata_path,
    *,
    expected_model_name: str,
    expected_seed: int,
    expected_dataset_name: str,
    expected_dataset_fingerprint,
    expected_ratio_label: Optional[str] = None,
    expected_architecture_variant: Optional[str] = None,
) -> dict:
    checkpoint_path = os.path.abspath(checkpoint_path)
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not os.path.isfile(metadata_path):
        raise FileNotFoundError(f"Checkpoint metadata not found: {metadata_path}")
    with open(metadata_path, encoding="utf-8") as handle:
        metadata = json.load(handle)

    expected = {
        "model_name": str(expected_model_name),
        "seed": int(expected_seed),
        "dataset_name": str(expected_dataset_name),
        "dataset_fingerprint": expected_dataset_fingerprint,
        "output_checkpoint_sha256": sha256_file(checkpoint_path),
    }
    if expected_ratio_label is not None:
        expected["ratio_label"] = str(expected_ratio_label)
    if expected_architecture_variant is not None:
        expected["architecture_variant"] = str(
            expected_architecture_variant
        )
    mismatches = {
        key: {"expected": value, "actual": metadata.get(key)}
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    # Metadata written by the current pipeline carries a complete runtime
    # record.  Validate it as one indivisible provenance contract instead of
    # accepting a matching torch version while Python/CUDA/hardware differ.
    # Older artifacts remain readable, but are explicitly identified as
    # legacy below and continue to receive the package checks that follow.
    recorded_runtime_fingerprint = metadata.get("runtime_fingerprint")
    if recorded_runtime_fingerprint is not None:
        current_runtime = runtime_provenance()
        required_runtime_fields = (
            "runtime_provenance_version",
            "runtime_environment",
            "runtime_fingerprint",
            "python_version",
            "cuda_runtime",
            "cudnn_version",
            "cuda_available",
            "cuda_device",
            "cuda_compute_capability",
        )
        for key in required_runtime_fields:
            if key not in metadata:
                mismatches[key] = {
                    "expected": current_runtime.get(key),
                    "actual": "<missing>",
                }
            elif metadata.get(key) != current_runtime.get(key):
                mismatches[key] = {
                    "expected": current_runtime.get(key),
                    "actual": metadata.get(key),
                }
        if recorded_runtime_fingerprint != runtime_fingerprint():
            mismatches["runtime_fingerprint"] = {
                "expected": runtime_fingerprint(),
                "actual": recorded_runtime_fingerprint,
            }
    inherited_runtime = _inherited_runtime_metadata(metadata)
    recorded_software = (
        inherited_runtime.get("software_versions")
        if isinstance(inherited_runtime, dict)
        else None
    )
    if isinstance(recorded_software, dict):
        current_software = {
            "torch": torch.__version__,
            "torchvision": importlib.metadata.version("torchvision"),
            "timm": importlib.metadata.version("timm"),
        }
        for name, current_version in current_software.items():
            recorded_version = recorded_software.get(name)
            if recorded_version is not None and recorded_version != current_version:
                mismatches[f"software_versions.{name}"] = {
                    "expected": current_version,
                    "actual": recorded_version,
                }
    if mismatches:
        raise ValueError(
            f"Checkpoint metadata mismatch at {metadata_path}: {mismatches}"
        )
    metadata["_runtime_provenance_status"] = (
        "validated_current"
        if recorded_runtime_fingerprint is not None
        else "legacy_partial"
    )
    recorded_mask_hash = metadata.get("pruning_mask_sha256")
    if recorded_mask_hash is not None:
        mask_path = pruning_mask_path(checkpoint_path)
        if not os.path.isfile(mask_path):
            raise FileNotFoundError(f"Checkpoint pruning mask not found: {mask_path}")
        actual_mask_hash = sha256_file(mask_path)
        if actual_mask_hash != recorded_mask_hash:
            raise ValueError(
                f"Pruning-mask SHA-256 mismatch at {mask_path}: "
                f"expected {recorded_mask_hash}, found {actual_mask_hash}"
            )
    for source_key, hash_key in (
        ("source_checkpoint", "source_checkpoint_sha256"),
        ("source_pruned_checkpoint", "source_pruned_checkpoint_sha256"),
        ("source_pruning_mask", "source_pruning_mask_sha256"),
    ):
        raw_source = metadata.get(source_key)
        recorded_source_hash = metadata.get(hash_key)
        if raw_source is None and recorded_source_hash is None:
            continue
        if not raw_source or not recorded_source_hash:
            raise ValueError(
                f"Incomplete source provenance in {metadata_path}: "
                f"{source_key} and {hash_key} must be recorded together"
            )
        source_path = resolve_project_path(raw_source)
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Source artifact recorded by {metadata_path} was not found: "
                f"{source_path}"
            )
        actual_source_hash = sha256_file(source_path)
        if actual_source_hash != recorded_source_hash:
            raise ValueError(
                f"Source SHA-256 mismatch for {source_path}: expected "
                f"{recorded_source_hash}, found {actual_source_hash}"
            )
    return metadata

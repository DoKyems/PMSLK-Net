import argparse
import ast
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import brisc2025 as config
from tools.train import create_model, model_save_name, normalize_model_type, parse_seed_input
from utils.checkpointing import atomic_json_dump, validate_checkpoint_metadata
from utils.runtime import (
    require_validated_runtime,
    result_runtime_columns,
    runtime_provenance,
)


try:
    from thop import profile

    THOP_AVAILABLE = True
except ImportError:
    THOP_AVAILABLE = False



TEST_OUTPUT_ROOT = os.path.join(config.main_results_root, "test_outputs")
MODEL_METRICS_CACHE = {}
RUNTIME_RESULT_COLUMNS = (
    "RuntimeFingerprint",
    "SourceFingerprint",
    "RuntimeEnvironment",
    "PythonVersion",
    "TorchVersion",
    "TorchvisionVersion",
    "TimmVersion",
    "CUDARuntime",
    "CuDNNVersion",
    "CUDADevice",
    "CUDAComputeCapability",
)
FILE_SHA256_CACHE = {}
FIXED_VISUALIZATION_SEED = 1



def portable_path(path):
    """Use repository-relative paths for in-project publication artifacts."""
    if path in (None, ""):
        return ""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def count_parameters(model, count_nonzero_only=False):
    parameters = model.values() if isinstance(model, dict) else model.parameters()
    if count_nonzero_only:
        total = sum((parameter != 0).sum().item() for parameter in parameters)
        return int(total), int(total)
    total = sum(parameter.numel() for parameter in parameters)
    if isinstance(model, dict):
        return int(total), int(total)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return int(total), int(trainable)


def format_number(number):
    if number is None or (isinstance(number, float) and np.isnan(number)):
        return "N/A"
    if number >= 1e9:
        return f"{number / 1e9:.2f}G"
    if number >= 1e6:
        return f"{number / 1e6:.2f}M"
    if number >= 1e3:
        return f"{number / 1e3:.2f}K"
    return str(int(number))


def format_memory(memory_bytes):
    if memory_bytes is None:
        return "N/A"
    if memory_bytes >= 1e9:
        return f"{memory_bytes / 1e9:.2f}GB"
    if memory_bytes >= 1e6:
        return f"{memory_bytes / 1e6:.2f}MB"
    if memory_bytes >= 1e3:
        return f"{memory_bytes / 1e3:.2f}KB"
    return f"{memory_bytes:.0f}B"


def file_sha256(path):
    absolute = os.path.abspath(path)
    stat = os.stat(absolute)
    cache_key = (absolute, stat.st_size, stat.st_mtime_ns)
    if cache_key not in FILE_SHA256_CACHE:
        digest = hashlib.sha256()
        with open(absolute, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        FILE_SHA256_CACHE[cache_key] = digest.hexdigest()
    return FILE_SHA256_CACHE[cache_key]


def sanitize_filename(value):
    text = re.sub(r'[<>:"/\\|?*]+', "_", str(value))
    return re.sub(r"\s+", "_", text).strip("._") or "unknown"


def format_ratio_for_display(value):
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return f"9x9:{value[0]}% 15x15:{value[1]}%"
    text = str(value)
    if text.startswith(("(", "[")):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (tuple, list)) and len(parsed) == 2:
                return f"9x9:{parsed[0]}% 15x15:{parsed[1]}%"
        except (ValueError, SyntaxError):
            pass
    try:
        numeric = float(value)
        return "-" if numeric == 0 else f"{numeric:g}%"
    except (TypeError, ValueError):
        return text


def format_params_display_row(row):
    def get_value(key):
        try:
            value = row.get(key) if hasattr(row, "get") else row[key]
        except (KeyError, TypeError):
            return None
        return None if pd.isna(value) else value

    total = get_value("Total_Parameters (Formatted)")
    nonzero = get_value("NonZero_Parameters (Formatted)")
    if total is not None and nonzero is not None:
        return f"{total} / {nonzero}"
    return str(total or "N/A")


def model_variant_label(model_name):
    if model_name == "MSLKNet":
        return (
            "MSLKNet (single RGB 3x3 stride-2 stem, "
            "then Stage 1)"
        )
    if model_name == "MSLKNet_single_scale_input":
        return (
            "MSLKNet (historical single-scale input alias; same main architecture)"
        )
    if model_name == "MSLKNet_maxpooling":
        return "MSLKNet_maxpooling (max-pooling ablation)"
    if model_name == "MSLKNet_flatten":
        return "MSLKNet_flatten (GAP-to-Flatten ablation)"
    if model_name == "MSLKNet_GMP":
        return "MSLKNet_GMP (GAP-to-GMP ablation)"
    return str(model_name)


def print_dataset_header(dataset_name, test_dir, total_images, class_names):
    print("\n" + "=" * 88)
    print(f"Dataset: {dataset_name}")
    print(f"Path:    {test_dir}")
    print(f"Images:  {total_images:,}")
    print(f"Classes: {', '.join(class_names)}")
    print("=" * 88)


def print_run_start(run_index, total_runs, label):
    print(f"[{run_index:>4}/{total_runs:<4}] START {label}")


def print_run_result(result, run_index=None, total_runs=None, status="OK"):
    prefix = f"[{run_index:>4}/{total_runs:<4}]" if run_index and total_runs else "[run]"
    print(
        f"{prefix} {status} dataset={result['Dataset']} model={result['Model']} "
        f"type={result['Type']} seed={result['Seed']} "
        f"ratio={format_ratio_for_display(result.get('PruneRatio(%)', 0))} "
        f"acc={result['Accuracy'] * 100:6.2f}% macroF1={result['MacroF1'] * 100:6.2f}% "
        f"params={format_params_display_row(result)}"
    )


def print_run_skip(run_index, total_runs, dataset_name, model_name, model_type, seed, ratio, reason):
    prefix = f"[{run_index:>4}/{total_runs:<4}]" if total_runs else "[run]"
    print(
        f"{prefix} SKIP dataset={dataset_name} model={model_name} type={model_type} "
        f"seed={seed} ratio={format_ratio_for_display(ratio)} reason={reason}"
    )


def measure_model_state_bytes(model):
    """Return parameter-plus-buffer storage, not peak runtime memory."""
    parameter_memory = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_memory = sum(b.numel() * b.element_size() for b in model.buffers())
    return parameter_memory + buffer_memory


def measure_latency(model, input_size=(1, 3, 224, 224), device="cpu", num_runs=100, warmup=10):
    model.eval()
    dummy_input = torch.zeros(input_size, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(dummy_input)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    timings = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            model(dummy_input)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000)
    return float(np.mean(timings))


def measure_macs(model, input_size=(1, 3, 224, 224), device="cpu"):
    """Return dense multiply-accumulate counts reported by THOP."""
    if not THOP_AVAILABLE:
        raise RuntimeError(
            "THOP is required for publication evaluation but is not installed."
        )
    dummy_input = torch.zeros(input_size, device=device)
    macs, _ = profile(model, inputs=(dummy_input,), verbose=False)
    return int(macs)


def get_cached_model_metrics(model, checkpoint_path, input_size, device):
    checkpoint_stat = os.stat(checkpoint_path)
    cache_key = (
        os.path.abspath(checkpoint_path),
        checkpoint_stat.st_size,
        checkpoint_stat.st_mtime_ns,
        tuple(input_size),
        str(device),
    )
    if cache_key not in MODEL_METRICS_CACHE:
        total_params, _ = count_parameters(model)
        nonzero_params, _ = count_parameters(model, count_nonzero_only=True)
        MODEL_METRICS_CACHE[cache_key] = {
            "total_params": total_params,
            "nonzero_params": nonzero_params,
            "dense_macs": measure_macs(model, input_size, device),
            "model_state_bytes": measure_model_state_bytes(model),
            "latency": measure_latency(model, input_size, device),
        }
    return MODEL_METRICS_CACHE[cache_key]


def build_eval_transform():
    return transforms.Compose(
        [
            transforms.Lambda(lambda image: image.convert("RGB")),
            transforms.Resize(config.image_size),
            transforms.ToTensor(),
        ]
    )










def get_original_test_loader():
    if not os.path.isdir(config.test_dir):
        return None, None
    dataset = datasets.ImageFolder(config.test_dir, transform=build_eval_transform())
    expected_classes = getattr(config, "class_names", None)
    if expected_classes is not None and list(dataset.classes) != list(expected_classes):
        raise ValueError(
            f"Test class order mismatch: expected {list(expected_classes)}, found {dataset.classes}"
        )
    if getattr(config, "dataset_manifest", None):
        provenance = configured_dataset_provenance()
        if len(dataset) != provenance["test_images"]:
            raise ValueError(
                f"Cleaned test count mismatch: manifest={provenance['test_images']}, "
                f"filesystem={len(dataset)}"
            )
        actual_counts = {
            class_name: int(sum(target == index for target in dataset.targets))
            for class_name, index in dataset.class_to_idx.items()
        }
        if actual_counts != provenance["test_class_counts"]:
            raise ValueError(
                f"Cleaned test class counts mismatch: manifest={provenance['test_class_counts']}, "
                f"filesystem={actual_counts}"
            )
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=False), dataset.classes


def configured_dataset_provenance():
    manifest_path = getattr(config, "dataset_manifest", None)
    if not manifest_path:
        return {"fingerprint": None, "manifest": None}
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    fingerprint = manifest.get("cleaned", {}).get("fingerprint")
    expected = getattr(config, "dataset_fingerprint", None)
    if expected and fingerprint != expected:
        raise ValueError(
            f"Dataset fingerprint mismatch: expected {expected}, found {fingerprint}"
        )
    cleaned = manifest.get("cleaned", {})
    return {
        "fingerprint": fingerprint,
        "manifest": os.path.abspath(manifest_path),
        "train_images": int(cleaned["train_images"]),
        "test_images": int(cleaned["test_images"]),
        "test_class_counts": {
            str(key): int(value)
            for key, value in cleaned["test_class_counts"].items()
        },
    }


def build_test_dataset_specs():
    provenance = configured_dataset_provenance()
    return [
        {
            "key": "original",
            "name": getattr(config, "dataset_name", "brisc2025_test_dedup_v2") + "_test",
            "display": "BRISC2025 cleaned test",
            "path": config.test_dir,
            "loader": get_original_test_loader,
            **provenance,
        },
    ]


def get_available_test_datasets():
    available = []
    for spec in build_test_dataset_specs():
        loader, class_names = spec["loader"]()
        if loader is not None:
            available.append(
                {
                    **spec,
                    "loader_obj": loader,
                    "class_names": list(class_names),
                    "num_images": len(loader.dataset),
                }
            )
    return available


def get_external_loader_by_name(dataset_name):
    lookup = str(dataset_name).lower()
    for spec in build_test_dataset_specs():
        if lookup in (spec["key"].lower(), spec["name"].lower()):
            return spec["loader"]()
    return None, None


@torch.no_grad()
def evaluate_model(model, loader, device, class_names):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    labels, predictions = [], []
    total_loss, total_samples, total_inference_seconds = 0.0, 0, 0.0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = model(images)
        if hasattr(outputs, "logits"):
            outputs = outputs.logits
        if not torch.isfinite(outputs).all():
            raise FloatingPointError("Evaluation produced nonfinite logits")
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_inference_seconds += time.perf_counter() - start
        output_indices = getattr(loader.dataset, "model_output_indices", None)
        if output_indices is not None:
            outputs = outputs[:, output_indices]
        batch_loss = criterion(outputs, targets)
        if not torch.isfinite(batch_loss):
            raise FloatingPointError("Evaluation produced nonfinite loss")
        total_loss += batch_loss.item() * targets.size(0)
        total_samples += targets.size(0)
        labels.extend(targets.cpu().numpy())
        predictions.extend(outputs.argmax(1).cpu().numpy())
    if total_samples == 0:
        raise ValueError("Evaluation loader is empty")
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    accuracy = float((labels == predictions).mean())
    macro_f1 = f1_score(labels, predictions, average="macro", zero_division=0)
    class_f1 = f1_score(
        labels,
        predictions,
        average=None,
        labels=list(range(len(class_names))),
        zero_division=0,
    )
    return (
        total_loss / total_samples,
        accuracy,
        macro_f1,
        class_f1,
        labels,
        predictions,
        float(total_inference_seconds * 1000 / total_samples),
    )


def get_model_name(model_type):
    return model_save_name(normalize_model_type(model_type))


def parse_ratio_folder(folder_name):
    match = re.fullmatch(r"(\d+)_(\d+)%", folder_name)
    if match:
        return int(match.group(1)), int(match.group(2))
    return folder_name


def ratio_folder_name(prune_ratio):
    if isinstance(prune_ratio, str) and os.path.sep not in prune_ratio:
        if prune_ratio.endswith("%"):
            return prune_ratio
        try:
            prune_ratio = ast.literal_eval(prune_ratio)
        except (ValueError, SyntaxError):
            pass
    if isinstance(prune_ratio, (tuple, list)) and len(prune_ratio) == 2:
        return f"{int(prune_ratio[0])}_{int(prune_ratio[1])}%"
    raise ValueError(f"Expected a two-kernel pruning ratio, got {prune_ratio!r}")


def _first_checkpoint(directory, preferred_name=None):
    if preferred_name:
        preferred = os.path.join(directory, preferred_name)
        return preferred if os.path.isfile(preferred) else ""
    raise ValueError("preferred_name is required for fail-closed checkpoint discovery")


def validate_job_checkpoint(job, expected_architecture_variant=None):
    checkpoint_type = job["checkpoint_type"]
    if checkpoint_type == "trained":
        metadata_path = os.path.join(
            os.path.dirname(job["path"]), "training_metadata.json"
        )
        ratio_label = None
    elif checkpoint_type == "pruned":
        metadata_path = f"{job['path']}.metadata.json"
        ratio_label = ratio_folder_name(job["ratio"])
    elif checkpoint_type == "retrained":
        metadata_path = os.path.join(
            os.path.dirname(job["path"]), "retraining_metadata.json"
        )
        ratio_label = ratio_folder_name(job["ratio"])
    else:
        raise ValueError(f"Unknown checkpoint type: {checkpoint_type}")
    return validate_checkpoint_metadata(
        job["path"],
        metadata_path,
        expected_model_name=job["model_name"],
        expected_seed=job["seed"],
        expected_dataset_name=getattr(config, "dataset_name", "unknown"),
        expected_dataset_fingerprint=getattr(config, "dataset_fingerprint", None),
        expected_ratio_label=ratio_label,
        expected_architecture_variant=expected_architecture_variant,
    )


def get_model_path(
    model_type,
    seed,
    prune_ratio=None,
    is_retrained=False,
    is_pruned_only=False,
    mode="selective",
):
    model_name = get_model_name(model_type)
    if is_retrained:
        ratio_dir = ratio_folder_name(prune_ratio)
        directory = os.path.join(config.retrained_model_dir(model_name), ratio_dir, f"seed_{seed}")
        return _first_checkpoint(directory, f"best_model_{model_name}_retrained.pt")
    if is_pruned_only:
        ratio_dir = ratio_folder_name(prune_ratio)
        return os.path.join(config.pruned_model_dir(model_name), ratio_dir, f"pruned_model_seed{seed}.pt")
    directory = os.path.join(config.trained_model_dir(model_name), f"seed_{seed}")
    return _first_checkpoint(directory, f"best_model_{model_name}.pt")


def load_state_dict_for_eval(model, state_dict, model_type=None):
    if "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
        state_dict = state_dict["state_dict"]
    cleaned = {}
    for key, value in state_dict.items():
        for prefix in ("module.", "_orig_mod."):
            while key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value
    incompatible = model.load_state_dict(cleaned, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint mismatch for {model_type}: missing={incompatible.missing_keys[:8]}, "
            f"unexpected={incompatible.unexpected_keys[:8]}"
        )


def load_model_checkpoint(model_name, checkpoint_path, device):
    loaded = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(loaded, dict):
        raise TypeError(
            f"Checkpoint must contain a state_dict mapping, found {type(loaded).__name__}: "
            f"{checkpoint_path}"
        )
    try:
        model = create_model(model_name, config.num_classes).to(device)
    except Exception:
        from tools.ablation import ABLATION_SPECS, build_ablation_model

        matching_spec = next(
            (spec for spec in ABLATION_SPECS.values() if spec.name == model_name),
            None,
        )
        if matching_spec is None:
            raise
        model = build_ablation_model(matching_spec, config.num_classes).to(device)
    load_state_dict_for_eval(model, loaded, model_name)
    return model


def checkpoint_type_label(checkpoint_type, mode="selective"):
    if checkpoint_type == "trained":
        return "trained"
    if checkpoint_type == "pruned":
        return f"pruned ({mode})"
    return f"retrained ({mode})"


def discover_checkpoint_jobs():
    jobs = []
    scope = json.loads((PROJECT_ROOT / "configs/paper_scope.json").read_text(encoding="utf-8"))
    natural = getattr(config, "active_dataset", None) in scope["natural_image_tasks"]
    allowed_models = set(scope["full_data_baseline_models"])
    allowed_ratios = {tuple(pair) for pair in scope["reported_pruning_pairs_percent"]}
    if natural:
        allowed_models = {"inception_resnet_v2", "xception", "resnet18", "densenet121"}
        allowed_ratios = {(50, 70)}


    def add_trained(model_name, trained_root, category):
        if not os.path.isdir(trained_root):
            return
        for seed_dir in sorted(Path(trained_root).glob("seed_*")):
            match = re.fullmatch(r"seed_(\d+)", seed_dir.name)
            path = _first_checkpoint(str(seed_dir), f"best_model_{model_name}.pt")
            if match and path:
                jobs.append(
                    {
                        "category": category,
                        "model_name": model_name,
                        "checkpoint_type": "trained",
                        "type_label": "trained",
                        "ratio": 0,
                        "seed": int(match.group(1)),
                        "path": path,
                    }
                )

    add_trained("MSLKNet", config.trained_model_dir("MSLKNet"), "proposed_model")
    if os.path.isdir(config.baseline_root):
        for model_dir in sorted(Path(config.baseline_root).iterdir()):
            if model_dir.is_dir() and model_dir.name.lower() in allowed_models:
                add_trained(model_dir.name, str(model_dir / "trained"), "baseline")

    for checkpoint_type, root in (
        ("pruned", config.pruned_model_dir("MSLKNet")),
        ("retrained", config.retrained_model_dir("MSLKNet")),
    ):
        if not os.path.isdir(root):
            continue
        for ratio_dir in sorted(Path(root).iterdir()):
            if not ratio_dir.is_dir():
                continue
            ratio = parse_ratio_folder(ratio_dir.name)
            if ratio not in allowed_ratios:
                continue
            if checkpoint_type == "pruned":
                for path in sorted(ratio_dir.glob("pruned_model_seed*.pt")):
                    match = re.search(r"seed(\d+)$", path.stem)
                    if match:
                        jobs.append(
                            {
                                "category": "proposed_model",
                                "model_name": "MSLKNet",
                                "checkpoint_type": checkpoint_type,
                                "type_label": "pruned (selective)",
                                "ratio": ratio,
                                "seed": int(match.group(1)),
                                "path": str(path),
                            }
                        )
            else:
                for seed_dir in sorted(ratio_dir.glob("seed_*")):
                    match = re.fullmatch(r"seed_(\d+)", seed_dir.name)
                    path = _first_checkpoint(str(seed_dir), "best_model_MSLKNet_retrained.pt")
                    if match and path:
                        jobs.append(
                            {
                                "category": "proposed_model",
                                "model_name": "MSLKNet",
                                "checkpoint_type": checkpoint_type,
                                "type_label": "retrained (selective)",
                                "ratio": ratio,
                                "seed": int(match.group(1)),
                                "path": path,
                            }
                        )
    return sorted(
        jobs,
        key=lambda job: (
            0 if job["category"] == "proposed_model" else 1,
            job["model_name"],
            {"trained": 0, "pruned": 1, "retrained": 2}[job["checkpoint_type"]],
            str(job["ratio"]),
            job["seed"],
        ),
    )


def find_all_available_models():
    return discover_checkpoint_jobs()


def test_checkpoint(job, dataset_spec, device):
    model = load_model_checkpoint(job["model_name"], job["path"], device)
    validate_job_checkpoint(
        job,
        expected_architecture_variant=getattr(
            model, "architecture_variant", None
        ),
    )
    input_size = (1, 3, config.image_size[0], config.image_size[1])
    metrics = get_cached_model_metrics(model, job["path"], input_size, device)
    loss, accuracy, macro_f1, class_f1, labels, predictions, inference_time = evaluate_model(
        model, dataset_spec["loader_obj"], device, dataset_spec["class_names"]
    )
    result = {
        "Model": job["model_name"],
        "ModelVariant": model_variant_label(job["model_name"]),
        "Type": job["type_label"],
        "PruneRatio(%)": job["ratio"],
        "Seed": job["seed"],
        "Dataset": dataset_spec["name"],
        "DatasetPath": portable_path(dataset_spec["path"]),
        "DatasetFingerprint": dataset_spec.get("fingerprint"),
        "DatasetManifest": portable_path(dataset_spec.get("manifest")),
        "NumImages": int(dataset_spec["num_images"]),
        "CheckpointPath": portable_path(job["path"]),
        "CheckpointSHA256": file_sha256(job["path"]),
        "Classes": ", ".join(dataset_spec["class_names"]),
        "Loss": loss,
        "Accuracy": accuracy,
        "MacroF1": macro_f1,
        "InferenceTime(ms)": inference_time,
        "Total_Parameters": metrics["total_params"],
        "NonZero_Parameters": metrics["nonzero_params"],
        "Effective_Parameters": metrics["nonzero_params"],
        "Dense_MACs": metrics["dense_macs"],
        "Model_State_Memory (Bytes)": metrics["model_state_bytes"],
        "Latency (ms)": metrics["latency"],
        "Total_Parameters (Formatted)": format_number(metrics["total_params"]),
        "NonZero_Parameters (Formatted)": format_number(metrics["nonzero_params"]),
        "Effective_Parameters (Formatted)": format_number(metrics["nonzero_params"]),
        "Dense_MACs (Formatted)": format_number(metrics["dense_macs"]),
        "Model_State_Memory (Formatted)": format_memory(metrics["model_state_bytes"]),
        "Latency (Formatted)": f"{metrics['latency']:.2f}ms" if metrics["latency"] is not None else "N/A",
        "_Labels": labels,
        "_Preds": predictions,
        "_ClassNames": list(dataset_spec["class_names"]),
    }
    result.update(
        {f"F1_{class_name}": class_f1[index] for index, class_name in enumerate(dataset_spec["class_names"])}
    )
    return result


def normalize_result_columns(df):
    df = df.copy()
    if "Parameters" in df.columns and "Total_Parameters" not in df.columns:
        df["Total_Parameters"] = df["Parameters"]
    if "NonZero_Parameters" not in df.columns and "Total_Parameters" in df.columns:
        df["NonZero_Parameters"] = df["Total_Parameters"]
    if "Effective_Parameters" not in df.columns and "NonZero_Parameters" in df.columns:
        df["Effective_Parameters"] = df["NonZero_Parameters"]
    for raw, formatted in (
        ("Total_Parameters", "Total_Parameters (Formatted)"),
        ("NonZero_Parameters", "NonZero_Parameters (Formatted)"),
        ("Effective_Parameters", "Effective_Parameters (Formatted)"),
        ("Dense_MACs", "Dense_MACs (Formatted)"),
    ):
        if raw in df.columns and formatted not in df.columns:
            df[formatted] = df[raw].apply(format_number)
    return df


def attach_current_runtime_columns(dataframe):
    """Attach one validated runtime identity to every row in an evaluation."""
    dataframe = dataframe.copy()
    runtime = result_runtime_columns()
    for column in RUNTIME_RESULT_COLUMNS:
        value = runtime[column]
        if column in dataframe:
            recorded = dataframe[column].dropna().astype(str).str.strip()
            conflicting = recorded[(recorded != "") & (recorded != str(value))]
            if not conflicting.empty:
                raise ValueError(
                    f"Evaluation rows already contain conflicting {column}: "
                    f"{sorted(conflicting.unique())}"
                )
        dataframe[column] = value
    return dataframe


def validate_result_runtime(dataframe, *, label):
    """Fail closed when a canonical result set has missing/mixed provenance."""
    current_runtime = result_runtime_columns()
    for column in RUNTIME_RESULT_COLUMNS:
        if column not in dataframe:
            raise ValueError(
                f"{label} has no {column} column. It is a legacy result set "
                "and cannot be merged with a current run. Re-evaluate with "
                "result overwrite enabled to create a clean canonical table."
            )
        values = dataframe[column].fillna("").astype(str).str.strip()
        expected_value = current_runtime[column]
        expected = "" if expected_value is None else str(expected_value)
        unique = sorted(values.unique())
        if unique != [expected]:
            raise ValueError(
                f"{label} runtime mismatch for {column}: found {unique}, "
                f"current={expected!r}. Canonical result tables may contain "
                "only one validated software and hardware runtime."
            )
    return str(current_runtime["RuntimeFingerprint"])


def get_class_f1_columns(df):
    return sorted(column for column in df.columns if column.startswith("F1_"))


def mark_fixed_visualization_seed_rows(df):
    df = df.copy()
    numeric_seed = pd.to_numeric(df["Seed"], errors="coerce")
    df["IsFixedVisualizationSeed"] = numeric_seed.eq(FIXED_VISUALIZATION_SEED)
    return df


def save_confusion_matrix_artifacts(result, output_dir):
    labels = result.get("_Labels")
    predictions = result.get("_Preds")
    class_names = result.get("_ClassNames")
    if labels is None or predictions is None or class_names is None:
        return None
    os.makedirs(output_dir, exist_ok=True)
    class_ids = list(range(len(class_names)))
    matrix = confusion_matrix(labels, predictions, labels=class_ids)
    row_sums = matrix.sum(axis=1, keepdims=True)
    percentages = np.divide(matrix, row_sums, out=np.zeros_like(matrix, dtype=float), where=row_sums != 0) * 100
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
        os.path.join(output_dir, "confusion_matrix_counts.csv")
    )
    pd.DataFrame(percentages, index=class_names, columns=class_names).to_csv(
        os.path.join(output_dir, "confusion_matrix_percent.csv")
    )
    report = classification_report(
        labels, predictions, labels=class_ids, target_names=class_names, zero_division=0, output_dict=True
    )
    pd.DataFrame(report).transpose().to_csv(os.path.join(output_dir, "classification_report.csv"))

    # Long, explicit model/type labels are part of the audit trail.  A wider
    # canvas prevents those titles from being clipped in saved artifacts.
    figure, axis = plt.subplots(figsize=(9, 6), dpi=160)
    image = axis.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
    figure.colorbar(image, ax=axis, label="Row %")
    axis.set_xticks(class_ids, labels=class_names, rotation=35, ha="right")
    axis.set_yticks(class_ids, labels=class_names)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title(
        f"{result['Dataset']} | {result['Model']} | {result['Type']} | seed {result['Seed']}"
    )
    for row in class_ids:
        for column in class_ids:
            color = "white" if percentages[row, column] >= 50 else "black"
            axis.text(
                column,
                row,
                f"{matrix[row, column]}\n{percentages[row, column]:.1f}%",
                ha="center",
                va="center",
                color=color,
            )
    figure.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def save_fixed_seed_confusion_matrices(results, df_with_index, output_root):
    paths = []
    fixed_rows = df_with_index["IsFixedVisualizationSeed"] == True
    for _, row in df_with_index[fixed_rows].iterrows():
        result = results[int(row["_ResultIndex"])]
        output_dir = os.path.join(
            output_root,
            sanitize_filename(result["Dataset"]),
            sanitize_filename(result["Model"]),
            sanitize_filename(result["Type"]),
            f"ratio_{sanitize_filename(format_ratio_for_display(result['PruneRatio(%)']))}",
            f"seed_{result['Seed']}",
        )
        path = save_confusion_matrix_artifacts(result, output_dir)
        if path:
            paths.append(path)
    return paths


def build_results_summary(df):
    df = normalize_result_columns(df)
    if df.empty:
        return pd.DataFrame()
    metric_columns = [column for column in ["Accuracy", "MacroF1", *get_class_f1_columns(df)] if column in df]
    ratio_group_column = "_PruneRatioGroup"
    df[ratio_group_column] = df["PruneRatio(%)"].apply(format_ratio_for_display)
    identifier_columns = ["Dataset", "Model", "Type", ratio_group_column]
    for column in (
        "DatasetFingerprint",
        "NumImages",
        "RuntimeFingerprint",
        "SourceFingerprint",
    ):
        if column in df:
            identifier_columns.append(column)
    aggregations = {}
    aggregations["PruneRatio(%)"] = ("PruneRatio(%)", "first")
    for column in metric_columns:
        aggregations[f"{column}_mean"] = (column, "mean")
        aggregations[f"{column}_std"] = (column, "std")
    for column in (
        "RuntimeEnvironment",
        "PythonVersion",
        "TorchVersion",
        "TorchvisionVersion",
        "TimmVersion",
        "CUDARuntime",
        "CuDNNVersion",
        "CUDADevice",
        "CUDAComputeCapability",
        "ModelVariant",
        "Total_Parameters",
        "NonZero_Parameters",
        "Effective_Parameters",
        "Dense_MACs",
        "Model_State_Memory (Bytes)",
        "Latency (ms)",
        "Total_Parameters (Formatted)",
        "NonZero_Parameters (Formatted)",
        "Dense_MACs (Formatted)",
        "Model_State_Memory (Formatted)",
        "Latency (Formatted)",
    ):
        if column in df:
            aggregations[column] = (column, "first")
    summary = (
        df.groupby(identifier_columns, dropna=False)
        .agg(**aggregations)
        .reset_index()
        .sort_values(["Dataset", "Accuracy_mean"], ascending=[True, False], kind="mergesort")
    )
    if "Latency (ms)" in df:
        latency_means = df.groupby(identifier_columns, dropna=False)["Latency (ms)"].mean().reset_index()
        summary = summary.drop(columns=["Latency (ms)"], errors="ignore").merge(latency_means, on=identifier_columns, how="left")
        summary["Latency (Formatted)"] = summary["Latency (ms)"].map(lambda value: f"{value:.2f}ms")
    return summary.drop(columns=[ratio_group_column])


def print_results_summary(df):
    summary = build_results_summary(df)
    if summary.empty:
        print("No results.")
        return
    for dataset_name, dataset_rows in summary.groupby("Dataset"):
        print("\n" + "=" * 100)
        print(f"{dataset_name} results")
        print("=" * 100)
        print(f"{'Model/Variant':<46} {'Type':<28} {'Ratio':<22} {'Accuracy':<18} {'MacroF1':<18}")
        for _, row in dataset_rows.iterrows():
            accuracy_std = 0 if pd.isna(row["Accuracy_std"]) else row["Accuracy_std"]
            f1_std = 0 if pd.isna(row["MacroF1_std"]) else row["MacroF1_std"]
            model_label = row.get("ModelVariant", row["Model"])
            if model_label is None or pd.isna(model_label):
                model_label = row["Model"]
            model_label = str(model_label)
            print(
                f"{model_label:<46} {row['Type']:<28} "
                f"{format_ratio_for_display(row['PruneRatio(%)']):<22} "
                f"{row['Accuracy_mean'] * 100:6.2f}+/-{accuracy_std * 100:5.2f}%   "
                f"{row['MacroF1_mean'] * 100:6.2f}+/-{f1_std * 100:5.2f}%"
            )


def merge_result_rows(existing_dataframe, new_dataframe):
    """Merge result rows by experiment identity, preferring the new run."""
    existing = normalize_result_columns(existing_dataframe)
    new = normalize_result_columns(new_dataframe)
    validate_result_runtime(existing, label="Existing canonical results")
    validate_result_runtime(new, label="New evaluation results")
    combined = pd.concat([existing, new], ignore_index=True, sort=False)
    combined["_MergeRatio"] = combined["PruneRatio(%)"].apply(
        format_ratio_for_display
    )
    identity_columns = [
        "Dataset",
        "Model",
        "Type",
        "_MergeRatio",
        "Seed",
    ]
    for column in (
        "DatasetFingerprint",
        "NumImages",
        "RuntimeFingerprint",
        "SourceFingerprint",
    ):
        if column in combined.columns:
            identity_columns.append(column)
    combined = combined.drop_duplicates(
        subset=identity_columns,
        keep="last",
    ).drop(columns=["_MergeRatio"])
    combined = mark_fixed_visualization_seed_rows(combined)
    return combined.sort_values(
        ["Dataset", "Accuracy", "MacroF1"],
        ascending=[True, False, False],
        kind="mergesort",
    )


def apply_dataset_provenance(dataframe, dataset_specs):
    """Fill missing provenance without rewriting provenance of historical rows."""
    dataframe = dataframe.copy()
    defaults = {
        "DatasetPath": "",
        "Classes": "",
        "DatasetFingerprint": "",
        "DatasetManifest": "",
        "NumImages": np.nan,
    }
    for column, default in defaults.items():
        if column not in dataframe.columns:
            dataframe[column] = default
    for spec in dataset_specs:
        mask = dataframe["Dataset"] == spec["name"]
        values = {
            "DatasetPath": portable_path(spec["path"]),
            "Classes": ", ".join(spec["class_names"]),
            "DatasetFingerprint": spec.get("fingerprint") or "",
            "DatasetManifest": portable_path(spec.get("manifest")),
            "NumImages": spec["num_images"],
        }
        for column, value in values.items():
            missing = dataframe[column].isna() | (dataframe[column].astype(str).str.strip() == "")
            dataframe.loc[mask & missing, column] = value
    return dataframe


def atomic_csv_write(dataframe, path):
    temporary_path = f"{path}.tmp"
    dataframe.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


def save_test_results(
    results,
    dataset_specs,
    merge_existing=True,
    update_canonical=True,
    results_root=None,
):
    target_results_root = os.path.abspath(
        results_root if results_root is not None else config.main_results_root
    )
    test_output_root = os.path.join(target_results_root, "test_outputs")
    for index, result in enumerate(results):
        result["_ResultIndex"] = index
    public_rows = [{key: value for key, value in result.items() if not key.startswith("_")} for result in results]
    dataframe = attach_current_runtime_columns(
        normalize_result_columns(pd.DataFrame(public_rows))
    )
    dataframe["_ResultIndex"] = range(len(dataframe))
    dataframe = mark_fixed_visualization_seed_rows(dataframe)
    dataframe = dataframe.sort_values(["Dataset", "Accuracy", "MacroF1"], ascending=[True, False, False])

    run_dir = os.path.join(
        test_output_root,
        f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
    )
    csv_dir = os.path.join(run_dir, "csv")
    summary_dir = os.path.join(run_dir, "summaries")
    confusion_dir = os.path.join(run_dir, "confusion_matrices")
    for directory in (csv_dir, summary_dir, confusion_dir):
        os.makedirs(directory, exist_ok=True)
    atomic_json_dump(
        runtime_provenance(),
        os.path.join(run_dir, "runtime_metadata.json"),
    )
    pd.DataFrame(
        [
            {
                "Key": spec["key"],
                "Dataset": spec["name"],
                "DisplayName": spec["display"],
                "Path": portable_path(spec["path"]),
                "Images": spec["num_images"],
                "Classes": ", ".join(spec["class_names"]),
                "Fingerprint": spec.get("fingerprint"),
                "Manifest": portable_path(spec.get("manifest")),
            }
            for spec in dataset_specs
        ]
    ).to_csv(os.path.join(run_dir, "dataset_manifest.csv"), index=False)

    save_fixed_seed_confusion_matrices(results, dataframe, confusion_dir)
    public_dataframe = apply_dataset_provenance(
        dataframe.drop(columns=["_ResultIndex"]),
        dataset_specs,
    )
    all_results_path = os.path.join(csv_dir, "test_results_all_models.csv")
    summary_path = os.path.join(summary_dir, "test_results_summary_all_models.csv")
    public_dataframe.to_csv(all_results_path, index=False)
    build_results_summary(public_dataframe).to_csv(summary_path, index=False)
    canonical_dataframe = public_dataframe
    canonical_results = os.path.join(target_results_root, "test_results_all_models.csv")
    canonical_summary = os.path.join(
        target_results_root, "test_results_summary_all_models.csv"
    )
    if update_canonical:
        if merge_existing and os.path.isfile(canonical_results):
            canonical_dataframe = merge_result_rows(
                pd.read_csv(canonical_results),
                public_dataframe,
            )
        canonical_dataframe = apply_dataset_provenance(
            canonical_dataframe,
            dataset_specs,
        )
        atomic_csv_write(canonical_dataframe, canonical_results)
        atomic_csv_write(
            build_results_summary(canonical_dataframe),
            canonical_summary,
        )
        print_results_summary(canonical_dataframe)
    else:
        print_results_summary(public_dataframe)
        print(
            "Canonical results were not updated because at least one selected "
            "evaluation failed."
        )
    print(f"\nResults: {all_results_path}")
    print(f"Summary: {summary_path}")
    if update_canonical and merge_existing:
        print(
            "Merged canonical results: "
            f"{canonical_results} ({len(canonical_dataframe)} rows)"
        )
    return run_dir


def run_tests(jobs, dataset_specs, merge_existing=True, results_root=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    results = []
    failures = []
    total_runs = len(jobs) * len(dataset_specs)
    run_index = 0
    for dataset_spec in dataset_specs:
        print_dataset_header(
            dataset_spec["name"],
            dataset_spec["path"],
            dataset_spec["num_images"],
            dataset_spec["class_names"],
        )
        for job in jobs:
            run_index += 1
            try:
                print_run_start(
                    run_index,
                    total_runs,
                    f"{job['model_name']} | {job['type_label']} | seed {job['seed']}",
                )
                result = test_checkpoint(job, dataset_spec, device)
                results.append(result)
                print_run_result(result, run_index, total_runs)
            except Exception as error:
                failures.append(
                    {
                        "Dataset": dataset_spec["name"],
                        "Model": job["model_name"],
                        "Type": job["type_label"],
                        "Seed": job["seed"],
                        "Ratio": job["ratio"],
                        "Checkpoint": job["path"],
                        "Error": str(error),
                    }
                )
                print_run_skip(
                    run_index,
                    total_runs,
                    dataset_spec["name"],
                    job["model_name"],
                    job["type_label"],
                    job["seed"],
                    job["ratio"],
                    str(error),
                )
    if not results:
        raise RuntimeError("Every selected test run failed.")
    run_dir = save_test_results(
        results,
        dataset_specs,
        merge_existing=merge_existing,
        update_canonical=not failures,
        results_root=results_root,
    )
    if failures:
        failure_path = os.path.join(run_dir, "failed_runs.csv")
        pd.DataFrame(failures).to_csv(failure_path, index=False)
        raise RuntimeError(
            f"{len(failures)} evaluation run(s) failed. Partial results were saved; "
            f"see {failure_path}"
        )
    return run_dir


def select_items(prompt, available, default_all=True):
    text = input(prompt).strip().lower()
    if not text or text == "all":
        return list(available) if default_all else []
    selected = []
    for part in re.split(r"[,\s]+", text):
        if part.isdigit() and 1 <= int(part) <= len(available):
            selected.append(available[int(part) - 1])
        else:
            selected.extend(item for item in available if str(item).lower() == part)
    return list(dict.fromkeys(selected))


def interactive_main():
    print("=" * 70)
    print("BRISC2025 Model Testing")
    print("=" * 70)
    all_jobs = discover_checkpoint_jobs()
    if not all_jobs:
        print("ERROR: No checkpoints found.")
        return

    model_names = sorted({job["model_name"] for job in all_jobs})
    print("\nModels:")
    for index, model_name in enumerate(model_names, 1):
        category = "proposed" if model_name == "MSLKNet" else "baseline"
        print(f"  {index}. {model_name} ({category})")
    selected_models = select_items("Select models (Enter for all): ", model_names)

    checkpoint_types = ["trained", "pruned", "retrained"]
    print("\nCheckpoint types: 1=trained, 2=pruned, 3=retrained")
    selected_types = select_items("Select types (Enter for all): ", checkpoint_types)
    seeds = parse_seed_input(input("Seeds (Enter for 1,10,11,100,110): ").strip())

    available_datasets = get_available_test_datasets()
    print("\nDatasets:")
    for index, dataset_spec in enumerate(available_datasets, 1):
        print(f"  {index}. {dataset_spec['display']}")
    selected_dataset_names = select_items(
        "Select datasets (Enter for all available): ",
        [dataset["key"] for dataset in available_datasets],
    )
    selected_datasets = [
        dataset for dataset in available_datasets if dataset["key"] in selected_dataset_names
    ]
    selected_jobs = [
        job
        for job in all_jobs
        if job["model_name"] in selected_models
        and job["checkpoint_type"] in selected_types
        and job["seed"] in seeds
    ]
    print(f"\nCheckpoints: {len(selected_jobs)} | Datasets: {len(selected_datasets)}")
    if input("Proceed? Type y to approve: ").strip().lower() not in ("y", "yes"):
        print("Test cancelled.")
        return
    overwrite_results = (
        input(
            "Type OVERWRITE to replace the canonical result table, or press "
            "Enter to merge only with results from the same runtime: "
        ).strip()
        == "OVERWRITE"
    )
    run_tests(
        selected_jobs,
        selected_datasets,
        merge_existing=not overwrite_results,
    )


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Evaluate organized BRISC2025 checkpoints.")
    parser.add_argument("--models", default="all")
    parser.add_argument("--types", default="trained,pruned,retrained")
    parser.add_argument("--seeds", default="1,10,11,100,110")
    parser.add_argument("--datasets", default="original")
    parser.add_argument(
        "--overwrite-results",
        action="store_true",
        help="Replace, rather than merge, the canonical result table.",
    )
    return parser


def cli_main(args):
    jobs = discover_checkpoint_jobs()
    model_filter = None if args.models.lower() == "all" else {item.strip() for item in args.models.split(",")}
    type_filter = {item.strip() for item in args.types.split(",")}
    seeds = set(parse_seed_input(args.seeds))
    jobs = [
        job
        for job in jobs
        if (model_filter is None or job["model_name"] in model_filter)
        and job["checkpoint_type"] in type_filter
        and job["seed"] in seeds
    ]
    dataset_filter = {item.strip().lower() for item in args.datasets.split(",")}
    datasets_to_test = [
        dataset
        for dataset in get_available_test_datasets()
        if "all" in dataset_filter
        or dataset["key"].lower() in dataset_filter
        or dataset["name"].lower() in dataset_filter
    ]
    run_tests(
        jobs,
        datasets_to_test,
        merge_existing=not args.overwrite_results,
    )


if __name__ == "__main__":
    require_validated_runtime()
    if len(sys.argv) > 1:
        cli_main(build_arg_parser().parse_args())
    else:
        interactive_main()

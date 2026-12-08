import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import brisc2025 as main_config
from configs import retraining as config
from models import get_mslknet, get_mslknet_maxpooling
from tools import train as train_utils
from tools.prune import MAXPOOL_MODEL, PROPOSED_MODEL, normalize_model_name, parse_ratio_input, parse_seed_input
from utils.checkpointing import (
    atomic_json_dump,
    portable_project_path,
    atomic_torch_save,
    load_pruning_masks,
    pruning_mask_path,
    reapply_masks_,
    register_gradient_masks,
    require_new_outputs,
    validate_checkpoint_metadata,
)
from utils.amp import (
    amp_is_enabled,
    amp_metadata,
    autocast_context,
    backward_and_step,
    make_grad_scaler,
    require_finite_tensor,
    require_finite_model_state,
    require_finite_optimizer_state,
)
from utils.runtime import require_validated_runtime, runtime_provenance


EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_WINDOW = 5


def build_model(num_classes, model_name=PROPOSED_MODEL):
    model_name = normalize_model_name(model_name)
    if model_name == MAXPOOL_MODEL:
        return get_mslknet_maxpooling(num_classes=num_classes, layers=[1, 1, 1])
    return get_mslknet(num_classes=num_classes, layers=[1, 1, 1])


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_loaders(loader_seed=42, return_metadata=False):
    return train_utils.get_loaders(
        loader_seed=loader_seed,
        return_metadata=return_metadata,
        dataset_config=config,
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_metrics(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    running_loss, predictions, labels = 0.0, [], []
    require_finite_model_state(model, "pre-validation model state")
    with torch.no_grad():
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            require_finite_tensor(outputs, "validation logits")
            loss = criterion(outputs, targets)
            require_finite_tensor(loss, "validation loss")
            running_loss += loss.item() * targets.size(0)
            predictions.extend(outputs.argmax(1).cpu().numpy())
            labels.extend(targets.cpu().numpy())
    if not labels:
        raise ValueError("Validation loader produced no examples")
    return running_loss / len(labels), float((np.asarray(predictions) == np.asarray(labels)).mean())


def run_retrain(
    ratio_9x9=0.6,
    ratio_15x15=0.8,
    seed=1,
    model_name=PROPOSED_MODEL,
    overwrite=False,
):
    model_name = normalize_model_name(model_name)
    ratio_label = f"{int(ratio_9x9 * 100)}_{int(ratio_15x15 * 100)}%"
    prune_path = os.path.join(
        main_config.pruned_model_dir(model_name), ratio_label, f"pruned_model_seed{seed}.pt"
    )
    save_dir = os.path.join(
        main_config.retrained_model_dir(model_name), ratio_label, f"seed_{seed}"
    )
    best_checkpoint = os.path.join(
        save_dir, f"best_model_{model_name}_retrained.pt"
    )
    metrics_path = os.path.join(save_dir, "train_val_metrics.pt")
    metadata_path = os.path.join(save_dir, "retraining_metadata.json")
    require_new_outputs(
        (best_checkpoint, metrics_path, metadata_path),
        overwrite=overwrite,
        operation=f"retraining ({model_name}, seed={seed}, ratio={ratio_label})",
    )

    print(f"\n{'=' * 70}")
    print(f"  Retraining: {model_name:<24} Seed: {seed}")
    print(f"  9x9={ratio_9x9 * 100:.0f}% | 15x15={ratio_15x15 * 100:.0f}%")
    print(f"{'=' * 70}")
    set_seed(seed)
    os.makedirs(save_dir, exist_ok=True)
    if not os.path.exists(prune_path):
        raise FileNotFoundError(f"Pruned model not found: {prune_path}")
    model = build_model(main_config.num_classes, model_name)
    architecture_variant = getattr(
        model, "architecture_variant", model_name
    )
    pruning_metadata = validate_checkpoint_metadata(
        prune_path,
        f"{prune_path}.metadata.json",
        expected_model_name=model_name,
        expected_seed=seed,
        expected_dataset_name=getattr(main_config, "dataset_name", "unknown"),
        expected_dataset_fingerprint=getattr(
            main_config, "dataset_fingerprint", None
        ),
        expected_ratio_label=ratio_label,
        expected_architecture_variant=architecture_variant,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
    amp_requested = bool(getattr(config, "use_amp", True))
    amp_init_scale = float(getattr(config, "amp_init_scale", 128.0))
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
    model.load_state_dict(torch.load(prune_path, map_location=device, weights_only=True))
    require_finite_model_state(model, "loaded pruned checkpoint")
    print(f"Loaded pruned weights: {prune_path}")

    masks = load_pruning_masks(
        prune_path,
        model,
        expected_model_name=model_name,
        expected_seed=seed,
        expected_dataset_name=getattr(main_config, "dataset_name", "unknown"),
        expected_dataset_fingerprint=getattr(
            main_config, "dataset_fingerprint", None
        ),
        expected_ratio_label=ratio_label,
        expected_architecture_variant=architecture_variant,
    )
    hooks = register_gradient_masks(model, masks)
    train_loader, val_loader, loader_metadata = get_loaders(
        loader_seed=seed,
        return_metadata=True,
    )
    metadata = {
            **loader_metadata,
            **amp_metadata(device, amp_requested, scaler, amp_init_scale),
            **runtime_provenance(),
            "model_name": model_name,
            "model_type": model_name,
            "architecture_variant": architecture_variant,
            "pipeline_role": (
                "proposed_model"
                if model_name == PROPOSED_MODEL
                else "ablation"
            ),
            "excluded_pruning_prefixes": list(
                pruning_metadata.get("excluded_pruning_prefixes", ())
            ),
            "seed": int(seed),
            "source_pruned_checkpoint": portable_project_path(prune_path),
            "source_pruned_checkpoint_sha256": sha256_file(prune_path),
            "source_pruning_mask": portable_project_path(pruning_mask_path(prune_path)),
            "source_pruning_mask_sha256": sha256_file(
                pruning_mask_path(prune_path)
            ),
            "ratio_9x9": float(ratio_9x9),
            "ratio_15x15": float(ratio_15x15),
            "ratio_label": ratio_label,
            "epochs": int(config.epochs),
            "batch_size": int(config.batch_size),
            "learning_rate": float(config.learning_rate),
            "weight_decay": float(config.weight_decay),
            "run_status": "running",
            "stop_reason": None,
            "epochs_completed": 0,
            "successful_optimizer_steps": 0,
            "amp_overflow_skipped_steps": 0,
            "epoch_optimizer_steps": [],
            "numerical_guard_version": 1,
        }
    atomic_json_dump(metadata, metadata_path)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    best_loss, best_epoch, best_val_accuracy = float("inf"), 0, 0.0
    patience = EARLY_STOPPING_PATIENCE
    window = EARLY_STOPPING_WINDOW
    patience_counter = 0
    val_losses, best_moving_avg = [], float("inf")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    successful_optimizer_steps = 0
    overflow_skipped_steps = 0
    epoch_record = None
    stop_reason = "max_epochs"
    try:
        print(f"{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Status':<10}")
        print("-" * 70)
        for epoch in range(config.epochs):
            epoch_record = {
                "epoch": epoch + 1, "successful_optimizer_steps": 0,
                "amp_overflow_skipped_steps": 0, "completed": False,
            }
            metadata["epoch_optimizer_steps"].append(epoch_record)
            model.train()
            running_loss, correct, total = 0.0, 0, 0
            progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.epochs}", leave=False, ncols=100)
            for images, targets in progress:
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                with autocast_context(device, amp_enabled):
                    outputs = model(images)
                    require_finite_tensor(outputs, "training logits")
                    loss = criterion(outputs, targets)
                    require_finite_tensor(loss, "training loss")
                step_result = backward_and_step(loss, optimizer, scaler)
                if step_result.succeeded:
                    successful_optimizer_steps += 1
                    epoch_record["successful_optimizer_steps"] += 1
                    reapply_masks_(model, masks)
                else:
                    overflow_skipped_steps += 1
                    epoch_record["amp_overflow_skipped_steps"] += 1
                running_loss += loss.item() * targets.size(0)
                correct += (outputs.argmax(1) == targets).sum().item()
                total += targets.size(0)

            if total == 0:
                raise ValueError("Training loader produced no examples")
            if epoch_record["successful_optimizer_steps"] == 0:
                raise FloatingPointError("No successful optimizer updates in the epoch")
            require_finite_optimizer_state(optimizer)
            require_finite_model_state(model, "post-training model state")
            train_loss, train_accuracy = running_loss / total, correct / total
            val_loss, val_accuracy = compute_metrics(model, val_loader, device)
            if not all(np.isfinite(value) for value in (train_loss, train_accuracy, val_loss, val_accuracy)):
                raise FloatingPointError("Non-finite epoch metrics")
            require_finite_model_state(model, "post-validation model state")
            for key, value in (
                ("train_loss", train_loss), ("val_loss", val_loss),
                ("train_acc", train_accuracy), ("val_acc", val_accuracy),
            ):
                history[key].append(float(value))
            atomic_torch_save(history, metrics_path)
            val_losses.append(val_loss)

            status = "Best" if val_loss < best_loss else ""
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch + 1
                best_val_accuracy = val_accuracy
                atomic_torch_save(model.state_dict(), best_checkpoint)
            epoch_record["completed"] = True
            metadata.update({
                **amp_metadata(device, amp_requested, scaler, amp_init_scale),
                "successful_optimizer_steps": int(successful_optimizer_steps),
                "amp_overflow_skipped_steps": int(overflow_skipped_steps),
                "epochs_completed": len(history["train_loss"]),
                "best_epoch": int(best_epoch),
                "best_validation_loss": float(best_loss),
                "best_validation_accuracy": float(best_val_accuracy),
            })
            atomic_json_dump(metadata, metadata_path)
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
                if patience_counter >= patience:
                    stop_reason = "early_stopping"
                    print(f"\nEarly stopping at epoch {epoch + 1}")
                    break

        if best_epoch == 0:
            raise RuntimeError("Retraining produced no validated checkpoint")
        require_finite_model_state(model, "completed model state")
        metadata.update({
            "run_status": "completed", "stop_reason": stop_reason,
            "output_checkpoint": portable_project_path(best_checkpoint),
            "output_checkpoint_sha256": sha256_file(best_checkpoint),
        })
        atomic_json_dump(metadata, metadata_path)
    except BaseException as error:
        metadata.update({
            "run_status": "failed",
            "stop_reason": (
                "nonfinite_numerics" if isinstance(error, FloatingPointError)
                else "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit))
                else "execution_error"
            ),
            "failure_type": type(error).__name__, "failure_message": str(error),
            "successful_optimizer_steps": int(successful_optimizer_steps),
            "amp_overflow_skipped_steps": int(overflow_skipped_steps),
            "epochs_completed": sum(item["completed"] for item in metadata["epoch_optimizer_steps"]),
        })
        atomic_json_dump(metadata, metadata_path)
        raise
    finally:
        for hook in hooks:
            hook.remove()
    print(f"Best validation loss: {best_loss:.4f} at epoch {best_epoch}")
    return save_dir


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Retrain pruned MSLKNet checkpoints.")
    parser.add_argument("--model", choices=[PROPOSED_MODEL, MAXPOOL_MODEL], default=PROPOSED_MODEL)
    parser.add_argument("--ratios", default="2040 3050 4060 5070 5080 6080 6090 7090 8090 8996 9598 9799")
    parser.add_argument("--seeds", default="1,10,11,100,110")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="use_amp", action="store_true")
    amp_group.add_argument("--no-amp", dest="use_amp", action="store_false")
    parser.set_defaults(use_amp=None)
    parser.add_argument("--amp-init-scale", type=float, default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace outputs for the same model, ratio, and seed.",
    )
    return parser


def retraining_output_paths(model_name, ratio_9x9, ratio_15x15, seed):
    model_name = normalize_model_name(model_name)
    ratio_label = (
        f"{int(round(ratio_9x9 * 100))}_"
        f"{int(round(ratio_15x15 * 100))}%"
    )
    save_dir = (
        Path(main_config.retrained_model_dir(model_name))
        / ratio_label
        / f"seed_{int(seed)}"
    )
    return {
        "checkpoint": save_dir / f"best_model_{model_name}_retrained.pt",
        "metadata": save_dir / "retraining_metadata.json",
        "metrics": save_dir / "train_val_metrics.pt",
        "ratio_label": ratio_label,
    }


def completed_retraining_output(model_name, ratio_9x9, ratio_15x15, seed):
    paths = retraining_output_paths(
        model_name,
        ratio_9x9,
        ratio_15x15,
        seed,
    )
    required = (paths["checkpoint"], paths["metadata"], paths["metrics"])
    existing = [path for path in required if path.is_file()]
    if not existing:
        return False
    if len(existing) != len(required):
        missing = [str(path) for path in required if not path.is_file()]
        raise RuntimeError(
            f"Incomplete retraining output for {model_name} seed={seed} "
            f"ratio={paths['ratio_label']}. Missing: {missing}"
        )
    with paths["metadata"].open(encoding="utf-8") as handle:
        completion_metadata = json.load(handle)
    if completion_metadata.get("run_status", "completed") != "completed":
        raise RuntimeError(
            f"Retraining output is not completed: {paths['metadata']} "
            f"(status={completion_metadata.get('run_status')!r})"
        )
    normalized = normalize_model_name(model_name)
    model = build_model(main_config.num_classes, normalized)
    validate_checkpoint_metadata(
        paths["checkpoint"],
        paths["metadata"],
        expected_model_name=normalized,
        expected_seed=int(seed),
        expected_dataset_name=main_config.dataset_name,
        expected_dataset_fingerprint=main_config.dataset_fingerprint,
        expected_ratio_label=paths["ratio_label"],
        expected_architecture_variant=getattr(
            model,
            "architecture_variant",
            normalized,
        ),
    )
    return True


def run_selected(model_name, ratios, seeds, overwrite=False):
    pending = []
    for ratio_9x9, ratio_15x15 in ratios:
        for seed in seeds:
            if not overwrite and completed_retraining_output(
                model_name,
                ratio_9x9,
                ratio_15x15,
                seed,
            ):
                print(
                    "SKIP completed and validated: retraining "
                    f"{normalize_model_name(model_name)} seed={seed} "
                    f"ratio={int(round(ratio_9x9 * 100))}_"
                    f"{int(round(ratio_15x15 * 100))}%"
                )
                continue
            pending.append((ratio_9x9, ratio_15x15, seed))
    for ratio_9x9, ratio_15x15, seed in pending:
        run_retrain(
            ratio_9x9,
            ratio_15x15,
            seed,
            model_name,
            overwrite=overwrite,
        )


def interactive_main():
    print("=" * 70)
    print("Retrain Pruned MSLKNet Models")
    print("=" * 70)
    print(f"  1. {PROPOSED_MODEL}")
    print(f"  2. {MAXPOOL_MODEL}")
    model_name = MAXPOOL_MODEL if input("Select model (Enter for 1): ").strip() == "2" else PROPOSED_MODEL
    ratios = parse_ratio_input(input("Ratios (default 5070): ").strip()) or [(0.5, 0.7)]
    seeds = parse_seed_input(input("Seeds (Enter for 1,10,11,100,110): ").strip())
    run_selected(model_name, ratios, seeds)


if __name__ == "__main__":
    require_validated_runtime()
    if len(sys.argv) > 1:
        args = build_arg_parser().parse_args()
        if args.epochs is not None:
            config.epochs = args.epochs
        if args.batch_size is not None:
            config.batch_size = args.batch_size
        if args.lr is not None:
            config.learning_rate = args.lr
        if args.use_amp is not None:
            config.use_amp = args.use_amp
        if args.amp_init_scale is not None:
            if args.amp_init_scale <= 0.0:
                raise ValueError("--amp-init-scale must be positive")
            config.amp_init_scale = args.amp_init_scale
        ratios = parse_ratio_input(args.ratios)
        if not ratios:
            raise ValueError("No valid pruning ratios.")
        run_selected(
            args.model,
            ratios,
            parse_seed_input(args.seeds),
            overwrite=args.overwrite,
        )
    else:
        interactive_main()

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import brisc2025 as config
from models import get_mslknet, get_mslknet_maxpooling
from utils.checkpointing import (
    atomic_json_dump,
    portable_project_path,
    atomic_torch_save,
    pruning_mask_path,
    require_new_outputs,
    save_pruning_masks,
    summarize_pruning_masks,
    validate_checkpoint_metadata,
)
from utils.runtime import require_validated_runtime, runtime_provenance


PROPOSED_MODEL = "MSLKNet"
MAXPOOL_MODEL = "MSLKNet_maxpooling"
# The proposed input projection is a dense representation-learning module.
# Selective pruning targets the 9x9/15x15 branches in Stages 1-3 only, exactly
# matching the experiment that established the promoted architecture.
SELECTIVE_PRUNING_EXCLUDED_PREFIXES = ("stem.",)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_model_name(model_name):
    aliases = {
        "mslknet": PROPOSED_MODEL,
        "mslknet_maxpooling": MAXPOOL_MODEL,
        "mslknet-maxpooling": MAXPOOL_MODEL,
        "mslknetmaxpooling": MAXPOOL_MODEL,
    }
    key = (model_name or PROPOSED_MODEL).strip().lower()
    if key not in aliases:
        raise ValueError(f"Unknown model '{model_name}'.")
    return aliases[key]


def build_model(num_classes, model_name=PROPOSED_MODEL):
    model_name = normalize_model_name(model_name)
    if model_name == MAXPOOL_MODEL:
        return get_mslknet_maxpooling(num_classes=num_classes, layers=[1, 1, 1])
    return get_mslknet(num_classes=num_classes, layers=[1, 1, 1])


def verify_pruned_parameters(
    model,
    excluded_prefixes=SELECTIVE_PRUNING_EXCLUDED_PREFIXES,
):
    print("\n[Verification] Target conv weights (9x9, 15x15)")
    target_total = 0
    target_nonzero = 0
    for module_name, module in model.named_modules():
        if any(module_name.startswith(prefix) for prefix in excluded_prefixes):
            continue
        if isinstance(module, nn.Conv2d) and module.kernel_size in ((9, 9), (15, 15)):
            target_total += module.weight.numel()
            target_nonzero += (module.weight != 0).sum().item()
    target_zero = target_total - target_nonzero
    sparsity = 100.0 * target_zero / target_total if target_total else 0.0
    print(f"  Total weights: {target_total:,}")
    print(f"  Non-zero weights: {target_nonzero:,}")
    print(f"  Zero weights: {target_zero:,}")
    print(f"  Realized sparsity: {sparsity:.2f}%")

    full_total = sum(parameter.numel() for parameter in model.parameters())
    full_nonzero = sum((parameter != 0).sum().item() for parameter in model.parameters())
    print(f"  Whole model: {full_nonzero:,}/{full_total:,} non-zero parameters")
    return {
        "target_total": int(target_total),
        "target_nonzero": int(target_nonzero),
        "target_zero": int(target_zero),
        "target_sparsity": float(target_zero / target_total if target_total else 0.0),
        "full_total": int(full_total),
        "full_nonzero": int(full_nonzero),
    }


def prune_and_save(
    model,
    ratio_9x9,
    ratio_15x15,
    seed,
    model_name=PROPOSED_MODEL,
    source_checkpoint=None,
    overwrite=False,
):
    model_name = normalize_model_name(model_name)
    architecture_variant = getattr(
        model, "architecture_variant", model_name
    )
    ratio_label = f"{int(round(ratio_9x9 * 100))}_{int(round(ratio_15x15 * 100))}%"
    save_dir = os.path.join(config.pruned_model_dir(model_name), ratio_label)
    save_path = os.path.join(save_dir, f"pruned_model_seed{seed}.pt")
    metadata_path = f"{save_path}.metadata.json"
    require_new_outputs(
        (save_path, pruning_mask_path(save_path), metadata_path),
        overwrite=overwrite,
        operation=f"pruning ({model_name}, seed={seed}, ratio={ratio_label})",
    )
    print(
        f"Pruning target: 9x9={ratio_9x9 * 100:.0f}%, "
        f"15x15={ratio_15x15 * 100:.0f}%"
    )
    pruned_layer_count = 0
    total_convs = 0
    pruning_masks = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, nn.Conv2d):
            continue
        total_convs += 1
        if any(
            module_name.startswith(prefix)
            for prefix in SELECTIVE_PRUNING_EXCLUDED_PREFIXES
        ):
            continue
        kernel_size = (
            module.kernel_size[0]
            if module.kernel_size[0] == module.kernel_size[1]
            else None
        )
        amount = {9: ratio_9x9, 15: ratio_15x15}.get(kernel_size)
        if amount is None:
            continue
        if amount > 0:
            prune.l1_unstructured(module, name="weight", amount=amount)
            pruning_masks[f"{module_name}.weight"] = (
                module.weight_mask.detach().to(device="cpu", dtype=torch.bool)
            )
            prune.remove(module, "weight")
            pruned_layer_count += 1
        else:
            # A zero amount retains all weights with an explicit keep mask.
            pruning_masks[f"{module_name}.weight"] = torch.ones_like(
                module.weight,
                device="cpu",
                dtype=torch.bool,
            )

    print(f"Pruned {pruned_layer_count}/{total_convs} Conv2d layers.")
    sparsity = verify_pruned_parameters(model)
    os.makedirs(save_dir, exist_ok=True)
    atomic_torch_save(model.state_dict(), save_path)
    mask_path = save_pruning_masks(
        save_path,
        pruning_masks,
        model_name=model_name,
        seed=seed,
        dataset_name=getattr(config, "dataset_name", "unknown"),
        dataset_fingerprint=getattr(config, "dataset_fingerprint", None),
        ratio_label=ratio_label,
        architecture_variant=architecture_variant,
    )
    mask_summary = summarize_pruning_masks(pruning_masks)
    metadata = {
        **runtime_provenance(),
        "model_name": model_name,
        "model_type": model_name,
        "architecture_variant": architecture_variant,
        "pipeline_role": (
            "proposed_model"
            if model_name == PROPOSED_MODEL
            else "ablation"
        ),
        "seed": int(seed),
        "ratio_9x9": float(ratio_9x9),
        "ratio_15x15": float(ratio_15x15),
        "ratio_label": ratio_label,
        "dataset_name": getattr(config, "dataset_name", "unknown"),
        "dataset_fingerprint": getattr(config, "dataset_fingerprint", None),
        "source_checkpoint": portable_project_path(source_checkpoint) if source_checkpoint else None,
        "source_checkpoint_sha256": sha256_file(source_checkpoint) if source_checkpoint else None,
        "output_checkpoint": portable_project_path(save_path),
        "output_checkpoint_sha256": sha256_file(save_path),
        "pruning_mask": os.path.abspath(mask_path),
        "pruning_mask_sha256": sha256_file(mask_path),
        "excluded_pruning_prefixes": list(
            SELECTIVE_PRUNING_EXCLUDED_PREFIXES
        ),
        **mask_summary,
        **sparsity,
    }
    atomic_json_dump(metadata, metadata_path)
    print(f"Saved: {save_path}")
    return save_path


def prune_model(
    ratio_9x9,
    ratio_15x15,
    seed,
    model_name=PROPOSED_MODEL,
    overwrite=False,
):
    model_name = normalize_model_name(model_name)
    model_path = os.path.join(
        config.trained_model_dir(model_name),
        f"seed_{seed}",
        f"best_model_{model_name}.pt",
    )
    print(f"\nLoading {model_name} seed {seed}: {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found: {model_path}")
    model = build_model(config.num_classes, model_name)
    validate_checkpoint_metadata(
        model_path,
        os.path.join(os.path.dirname(model_path), "training_metadata.json"),
        expected_model_name=model_name,
        expected_seed=seed,
        expected_dataset_name=getattr(config, "dataset_name", "unknown"),
        expected_dataset_fingerprint=getattr(config, "dataset_fingerprint", None),
        expected_architecture_variant=getattr(
            model, "architecture_variant", model_name
        ),
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    return prune_and_save(
        model,
        ratio_9x9,
        ratio_15x15,
        seed,
        model_name,
        source_checkpoint=model_path,
        overwrite=overwrite,
    )


def parse_ratio_input(ratio_input):
    ratios = []
    for part in (ratio_input or "").split():
        if len(part) != 4 or not part.isdigit():
            print(f"WARNING: '{part}' must be a 4-digit value such as 6080.")
            continue
        ratio_9x9, ratio_15x15 = int(part[:2]) / 100.0, int(part[2:]) / 100.0
        if 0 <= ratio_9x9 < 1 and 0 <= ratio_15x15 < 1:
            ratios.append((ratio_9x9, ratio_15x15))
    return ratios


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


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Prune trained MSLKNet checkpoints.")
    parser.add_argument("--model", choices=[PROPOSED_MODEL, MAXPOOL_MODEL], default=PROPOSED_MODEL)
    parser.add_argument("--ratios", default="2040 3050 4060 5070 5080 6080 6090 7090 8090 8996 9598 9799")
    parser.add_argument("--seeds", default="1,10,11,100,110")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace outputs for the same model, ratio, and seed.",
    )
    return parser


def pruning_output_paths(model_name, ratio_9x9, ratio_15x15, seed):
    model_name = normalize_model_name(model_name)
    ratio_label = (
        f"{int(round(ratio_9x9 * 100))}_"
        f"{int(round(ratio_15x15 * 100))}%"
    )
    checkpoint = Path(config.pruned_model_dir(model_name)) / ratio_label / (
        f"pruned_model_seed{int(seed)}.pt"
    )
    return {
        "checkpoint": checkpoint,
        "metadata": Path(f"{checkpoint}.metadata.json"),
        "mask": Path(pruning_mask_path(checkpoint)),
        "ratio_label": ratio_label,
    }


def completed_pruning_output(model_name, ratio_9x9, ratio_15x15, seed):
    paths = pruning_output_paths(
        model_name,
        ratio_9x9,
        ratio_15x15,
        seed,
    )
    required = (paths["checkpoint"], paths["metadata"], paths["mask"])
    existing = [path for path in required if path.is_file()]
    if not existing:
        return False
    if len(existing) != len(required):
        missing = [str(path) for path in required if not path.is_file()]
        raise RuntimeError(
            f"Incomplete pruning output for {model_name} seed={seed} "
            f"ratio={paths['ratio_label']}. Missing: {missing}"
        )
    normalized = normalize_model_name(model_name)
    model = build_model(config.num_classes, normalized)
    validate_checkpoint_metadata(
        paths["checkpoint"],
        paths["metadata"],
        expected_model_name=normalized,
        expected_seed=int(seed),
        expected_dataset_name=config.dataset_name,
        expected_dataset_fingerprint=config.dataset_fingerprint,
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
            if not overwrite and completed_pruning_output(
                model_name,
                ratio_9x9,
                ratio_15x15,
                seed,
            ):
                print(
                    "SKIP completed and validated: pruning "
                    f"{normalize_model_name(model_name)} seed={seed} "
                    f"ratio={int(round(ratio_9x9 * 100))}_"
                    f"{int(round(ratio_15x15 * 100))}%"
                )
                continue
            pending.append((ratio_9x9, ratio_15x15, seed))
    for ratio_9x9, ratio_15x15, seed in pending:
        prune_model(
            ratio_9x9,
            ratio_15x15,
            seed,
            model_name,
            overwrite=overwrite,
        )


def interactive_main():
    print("=" * 70)
    print("MSLKNet Layer-wise Pruning (9x9 and 15x15)")
    print("=" * 70)
    print(f"  1. {PROPOSED_MODEL}")
    print(f"  2. {MAXPOOL_MODEL}")
    model_choice = input("Select model (Enter for 1): ").strip()
    model_name = MAXPOOL_MODEL if model_choice == "2" else PROPOSED_MODEL
    ratio_input = input("Ratios (default 5070): ").strip()
    ratios = parse_ratio_input(ratio_input) or [(0.5, 0.7)]
    seeds = parse_seed_input(input("Seeds (Enter for 1,10,11,100,110): ").strip())
    run_selected(model_name, ratios, seeds)


if __name__ == "__main__":
    require_validated_runtime()
    if len(sys.argv) > 1:
        args = build_arg_parser().parse_args()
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

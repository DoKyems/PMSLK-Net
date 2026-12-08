#!/usr/bin/env python3
"""Run the heterogeneous circle/triangle kernel-size experiment."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from utils.runtime import require_validated_runtime, runtime_provenance
from utils.synthetic_data_contract import validate_prepared_split, validate_loaded_split
from experiments.synthetic.spatial_relation.config import DIFFICULTIES
from experiments.synthetic.spatial_relation.data import (
    HeterogeneousLesionPairDataset,
    PreparedLesionPairDataset,
)
from experiments.synthetic.spatial_relation.engine import set_seed, train_one_model
from experiments.synthetic.spatial_relation.models import (
    MODEL_FAMILIES,
    build_model,
    count_trainable_parameters,
    normalize_stem_config,
    stem_config_display,
    stem_config_tag,
)
from experiments.synthetic.spatial_relation.reporting import (
    aggregate_results,
    save_accuracy_plot,
    save_distance_sweep_plots,
    save_sample_grid,
    save_stem_feature_maps,
    write_csv,
    write_json,
    write_torch,
)


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = REPOSITORY_ROOT / "data" / "synthetic" / "spatial_relation" / "prepared"
DEFAULT_OUTPUT_ROOT = REPOSITORY_ROOT / "outputs" / "synthetic" / "spatial_relation"


def resolve_output_dir(path: Path) -> Path:
    """Keep generated experiment results and checkpoints inside the project."""
    resolved = path.expanduser().resolve()
    if not resolved.is_relative_to(REPOSITORY_ROOT):
        raise ValueError(
            f"Synthetic output directory must stay inside the project: {resolved}"
        )
    return resolved


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare single and parallel multi-scale stems on a deterministic "
            "heterogeneous-feature relation task."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT / "single_kernel",
    )
    parser.add_argument(
        "--data-mode",
        choices=["prepared", "on_the_fly"],
        default="prepared",
        help="Use fixed NPZ splits by default; generation remains available.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
    )
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--shape-size", type=int, default=5)
    parser.add_argument(
        "--distances",
        type=int,
        nargs="+",
        default=[4, 6, 8, 10],
        help="Circle-triangle center distances in pixels.",
    )
    parser.add_argument(
        "--difficulties",
        nargs="+",
        choices=list(DIFFICULTIES),
        default=["clear", "weak"],
    )
    parser.add_argument(
        "--families",
        nargs="+",
        choices=list(MODEL_FAMILIES),
        default=["shallow_gap", "shallow_gmp"],
    )
    parser.add_argument(
        "--stem-configs",
        nargs="+",
        default=None,
        help=(
            "Stem kernel sizes: 3 and 15."
        ),
    )
    parser.add_argument(
        "--stem-kernels",
        type=int,
        nargs="+",
        default=None,
        help="Legacy alias for single-branch --stem-configs.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--train-samples",
        type=int,
        nargs="+",
        default=[4000],
        help=(
            "One or more training-set sizes."
        ),
    )
    parser.add_argument("--val-samples", type=int, default=1000)
    parser.add_argument("--test-samples", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use one condition/seed and capped data/epochs for a code check.",
    )
    parser.add_argument("--no-feature-maps", action="store_true")
    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="Persist validation-selected model weights under the output dir.",
    )
    parser.add_argument(
        "--overwrite-results",
        action="store_true",
        help=(
            "Explicitly replace an existing manifest/raw-results pair in the "
            "selected output directory."
        ),
    )
    return parser.parse_args()


def validate_arguments(args: argparse.Namespace) -> None:
    if args.stem_configs is not None and args.stem_kernels is not None:
        raise ValueError(
            "Use either --stem-configs or the legacy --stem-kernels, not both."
        )
    requested_stems = args.stem_configs
    if requested_stems is None:
        requested_stems = args.stem_kernels
    if requested_stems is None:
        requested_stems = ["3", "15"]
    args.stem_configs = [
        normalize_stem_config(stem_config)
        for stem_config in requested_stems
    ]
    if any(distance < 1 for distance in args.distances):
        raise ValueError("--distances must contain positive integers.")
    if any(size < 2 for size in args.train_samples):
        raise ValueError("--train-samples values must be at least 2.")
    if args.val_samples < 2 or args.test_samples < 2:
        raise ValueError("Validation and test sample counts must be at least 2.")
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable.")
    return torch.device(name)


def make_loader(
    dataset: torch.utils.data.Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )


def prepared_split_path(
    root: Path,
    difficulty: str,
    pair_distance: int,
    seed: int,
    split: str,
    num_samples: int,
) -> Path:
    return (
        root
        / f"distance_{pair_distance}"
        / difficulty
        / f"seed_{seed}"
        / f"{split}_n{num_samples}.npz"
    )


def build_dataset(
    args: argparse.Namespace,
    difficulty: str,
    pair_distance: int,
    seed: int,
    split: str,
    num_samples: int,
) -> torch.utils.data.Dataset:
    if args.data_mode == "prepared":
        path = prepared_split_path(args.data_root.resolve(), difficulty,
                                   pair_distance, seed, split, num_samples)
        condition = dict(image_size=args.image_size, shape_size=args.shape_size,
                         distance=pair_distance, difficulty=difficulty,
                         num_samples=num_samples)
        validate_prepared_split(path, args.data_root, seed=seed, split=split,
                                **condition)
        dataset = PreparedLesionPairDataset(path)
        validate_loaded_split(dataset, **condition)
        return dataset
    seed_offsets = {"train": 10_000, "val": 20_000, "test": 30_000}
    return HeterogeneousLesionPairDataset(
        num_samples=num_samples,
        image_size=args.image_size,
        shape_size=args.shape_size,
        pair_distance=pair_distance,
        difficulty=difficulty,
        seed=seed_offsets[split] + seed,
    )


def condition_suffix(train_samples: int, multiple_sizes: bool) -> str:
    return f"_n{train_samples}" if multiple_sizes else ""


def feature_map_output_path(
    output_dir: Path,
    difficulty: str,
    pair_distance: int,
    train_samples: int,
    family: str,
    stem_config: str,
) -> Path:
    """Return the canonical, human-readable feature-map location."""
    kernels = normalize_stem_config(stem_config).split("+")
    stem_name = "stem_" + "_".join(
        f"{kernel}x{kernel}" for kernel in kernels
    )
    return (
        output_dir
        / "feature_maps"
        / difficulty
        / f"distance_{pair_distance:02d}"
        / f"train_n{train_samples}"
        / family
        / f"{stem_name}.png"
    )


def main() -> None:
    args = parse_arguments()
    validate_arguments(args)
    if args.quick:
        args.seeds = [args.seeds[0]]
        args.difficulties = [args.difficulties[0]]
        args.distances = [args.distances[0]]
        args.train_samples = [min(args.train_samples[0], 1000)]
        args.val_samples = min(args.val_samples, 300)
        args.test_samples = min(args.test_samples, 500)
        args.epochs = min(args.epochs, 6)
        args.patience = 0

    output_dir = resolve_output_dir(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    protected_outputs = [
        output_dir / "experiment_manifest.json",
        output_dir / "raw_results.csv",
        output_dir / "summary_results.csv",
    ]
    existing_outputs = [path for path in protected_outputs if path.exists()]
    if existing_outputs and not args.overwrite_results:
        listing = "\n  - ".join(str(path) for path in existing_outputs)
        raise FileExistsError(
            "Refusing to mix or overwrite an existing synthetic run:\n"
            f"  - {listing}\n"
            "Use a new --output-dir, or pass --overwrite-results only when "
            "rerunning the complete requested grid."
        )
    device = choose_device(args.device)
    pin_memory = device.type == "cuda"
    multiple_train_sizes = len(args.train_samples) > 1

    prepared_manifest = args.data_root.resolve() / "manifest.json"
    if args.data_mode == "prepared" and not prepared_manifest.is_file():
        raise FileNotFoundError(
            f"Prepared-data manifest not found: {prepared_manifest}"
        )
    manifest = {
        "hypothesis": (
            "Large first-layer kernels can directly encode a spatially "
            "separated circle-triangle configuration, while small kernels "
            "depend on preserving constituent features for later combination."
        ),
        "data_mode": args.data_mode,
        "data_root": portable_path(args.data_root),
        "data_manifest": (
            portable_path(prepared_manifest)
            if args.data_mode == "prepared"
            else None
        ),
        "data_manifest_sha256": (
            sha256_file(prepared_manifest)
            if args.data_mode == "prepared"
            else None
        ),
        "image_size": args.image_size,
        "shape_size": args.shape_size,
        "distances": args.distances,
        "difficulties": args.difficulties,
        "difficulty_configs": {
            name: DIFFICULTIES[name].to_dict()
            for name in args.difficulties
        },
        "families": args.families,
        "stem_configs": args.stem_configs,
        "deep_plain_definition": "BatchNorm after all seven convolutions",
        "parallel_stem_channel_allocation": (
            "fixed total output width; distribute channels as evenly as "
            "possible in ascending kernel order; concatenate along channels"
        ),
        "seeds": args.seeds,
        "train_samples": args.train_samples,
        "val_samples": args.val_samples,
        "test_samples": args.test_samples,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "device": str(device),
        "torch_version": torch.__version__,
        **runtime_provenance(),
    }
    write_json(manifest, output_dir / "experiment_manifest.json")

    print("=" * 80)
    print("Device:", device)
    print("Output:", output_dir)
    print("Data mode:", args.data_mode)
    print("Data root:", args.data_root.resolve())
    print("Families:", args.families)
    print("Difficulties:", args.difficulties)
    print("Distances:", args.distances)
    print("Stem configurations:", args.stem_configs)
    print("Training sizes:", args.train_samples)
    print("Seeds:", args.seeds)
    print("=" * 80)

    raw_rows: List[Dict[str, object]] = []
    feature_map_rows: List[Dict[str, object]] = []
    for difficulty in args.difficulties:
        for pair_distance in args.distances:
            if args.data_mode == "prepared":
                sample_dataset = build_dataset(
                    args,
                    difficulty,
                    pair_distance,
                    args.seeds[0],
                    "test",
                    args.test_samples,
                )
            else:
                sample_dataset = HeterogeneousLesionPairDataset(
                    num_samples=100,
                    image_size=args.image_size,
                    shape_size=args.shape_size,
                    pair_distance=pair_distance,
                    difficulty=difficulty,
                    seed=9999,
                )
            save_sample_grid(
                sample_dataset,
                output_dir / f"samples_{difficulty}_d{pair_distance}.png",
            )
            write_json(
                sample_dataset.audit_summary(),
                output_dir
                / f"dataset_audit_{difficulty}_d{pair_distance}.json",
            )

            for train_samples in args.train_samples:
                size_suffix = condition_suffix(
                    train_samples,
                    multiple_train_sizes,
                )
                for seed in args.seeds:
                    datasets = {
                        "train": build_dataset(
                            args,
                            difficulty,
                            pair_distance,
                            seed,
                            "train",
                            train_samples,
                        ),
                        "val": build_dataset(
                            args,
                            difficulty,
                            pair_distance,
                            seed,
                            "val",
                            args.val_samples,
                        ),
                        "test": build_dataset(
                            args,
                            difficulty,
                            pair_distance,
                            seed,
                            "test",
                            args.test_samples,
                        ),
                    }

                    for family in args.families:
                        # Kernel variants share model/data-order seed by design.
                        model_seed = (
                            seed
                            + 100_000 * MODEL_FAMILIES.index(family)
                        )
                        for stem_config in args.stem_configs:
                            stem_display = stem_config_display(stem_config)
                            stem_tag = stem_config_tag(stem_config)
                            print("\n" + "-" * 80)
                            print(
                                f"family={family} | stem={stem_display} | "
                                f"difficulty={difficulty} | "
                                f"distance={pair_distance} | "
                                f"train_n={train_samples} | seed={seed}"
                            )
                            set_seed(model_seed)
                            model = build_model(
                                family,
                                stem_config,
                                args.image_size,
                            ).to(device)
                            parameters = count_trainable_parameters(model)
                            print(f"Trainable parameters: {parameters:,}")

                            train_loader = make_loader(
                                datasets["train"],
                                args.batch_size,
                                True,
                                args.num_workers,
                                pin_memory,
                                seed=40_000 + seed,
                            )
                            val_loader = make_loader(
                                datasets["val"],
                                args.batch_size * 2,
                                False,
                                args.num_workers,
                                pin_memory,
                                seed=50_000 + seed,
                            )
                            test_loader = make_loader(
                                datasets["test"],
                                args.batch_size * 2,
                                False,
                                args.num_workers,
                                pin_memory,
                                seed=60_000 + seed,
                            )
                            metrics, history, trained_model = train_one_model(
                                model=model,
                                train_loader=train_loader,
                                val_loader=val_loader,
                                test_loader=test_loader,
                                device=device,
                                epochs=args.epochs,
                                learning_rate=args.learning_rate,
                                weight_decay=args.weight_decay,
                                patience=args.patience,
                            )
                            print(
                                f"  test_acc={metrics['accuracy']:.4f} "
                                f"test_macro_f1={metrics['macro_f1']:.4f} "
                                f"best_val_acc="
                                f"{metrics['best_val_accuracy']:.4f}"
                            )

                            run_id = (
                                f"{difficulty}_d{pair_distance}"
                                f"_n{train_samples}_{family}"
                                f"_stem{stem_tag}_seed{seed}"
                            )
                            history_rows = [
                                {
                                    "run_id": run_id,
                                    **row,
                                }
                                for row in history
                            ]
                            write_csv(
                                history_rows,
                                output_dir / "histories" / f"{run_id}.csv",
                            )
                            if args.save_checkpoints:
                                checkpoint_dir = output_dir / "checkpoints"
                                checkpoint_dir.mkdir(
                                    parents=True,
                                    exist_ok=True,
                                )
                                write_torch(
                                    {
                                        "run_id": run_id,
                                        "model_state_dict": (
                                            trained_model.state_dict()
                                        ),
                                        "metrics": metrics,
                                        "model": {
                                            "family": family,
                                            "stem_config": stem_config,
                                            "image_size": args.image_size,
                                        },
                                    },
                                    checkpoint_dir / f"{run_id}.pt",
                                )

                            raw_rows.append(
                                {
                                    "difficulty": difficulty,
                                    "pair_distance": pair_distance,
                                    "train_samples": train_samples,
                                    "seed": seed,
                                    "family": family,
                                    "stem_config": stem_config,
                                    "parameters": parameters,
                                    "best_epoch": int(
                                        metrics["best_epoch"]
                                    ),
                                    "best_val_accuracy": metrics[
                                        "best_val_accuracy"
                                    ],
                                    "best_val_loss": metrics[
                                        "best_val_loss"
                                    ],
                                    "test_accuracy": metrics["accuracy"],
                                    "test_macro_f1": metrics["macro_f1"],
                                    "test_loss": metrics["loss"],
                                    "trained_epochs": len(history),
                                }
                            )
                            # Persist after every run so interrupted sweeps keep data.
                            write_csv(
                                raw_rows,
                                output_dir / "raw_results.csv",
                            )

                            if (
                                not args.no_feature_maps
                                and seed == args.seeds[0]
                            ):
                                feature_map_path = feature_map_output_path(
                                    output_dir=output_dir,
                                    difficulty=difficulty,
                                    pair_distance=pair_distance,
                                    train_samples=train_samples,
                                    family=family,
                                    stem_config=stem_config,
                                )
                                save_stem_feature_maps(
                                    trained_model,
                                    datasets["test"],
                                    feature_map_path,
                                    device,
                                )
                                feature_map_rows.append(
                                    {
                                        "difficulty": difficulty,
                                        "pair_distance": pair_distance,
                                        "train_samples": train_samples,
                                        "family": family,
                                        "stem_config": stem_config,
                                        "source_seed": seed,
                                        "sample_selection": (
                                            "first positive test sample"
                                        ),
                                        "path": feature_map_path.relative_to(
                                            output_dir
                                        ).as_posix(),
                                    }
                                )
                                write_csv(
                                    feature_map_rows,
                                    output_dir
                                    / "feature_maps"
                                    / "index.csv",
                                )

    summary_rows = aggregate_results(raw_rows)
    write_csv(summary_rows, output_dir / "summary_results.csv")
    for difficulty in args.difficulties:
        for pair_distance in args.distances:
            for train_samples in args.train_samples:
                suffix = condition_suffix(
                    train_samples,
                    multiple_train_sizes,
                )
                save_accuracy_plot(
                    summary_rows,
                    difficulty,
                    pair_distance,
                    train_samples,
                    output_dir
                    / f"accuracy_{difficulty}_d{pair_distance}{suffix}.png",
                )
    save_distance_sweep_plots(summary_rows, output_dir)

    print("\n" + "=" * 80)
    print("Experiment completed")
    print("Raw results:", output_dir / "raw_results.csv")
    print("Summary:", output_dir / "summary_results.csv")
    print("=" * 80)
    for row in summary_rows:
        print(
            f"{row['difficulty']:5s} | "
            f"d={int(row['pair_distance']):2d} | "
            f"n={int(row['train_samples']):4d} | "
            f"{row['family']:16s} | "
            f"stem={str(row['stem_config']):5s} | "
            f"Acc={float(row['mean_test_accuracy']):.4f}"
            f"+/-{float(row['std_test_accuracy']):.4f} | "
            f"F1={float(row['mean_test_macro_f1']):.4f}"
            f"+/-{float(row['std_test_macro_f1']):.4f} | "
            f"Params={int(row['parameters']):,}"
        )


if __name__ == "__main__":
    require_validated_runtime()
    main()

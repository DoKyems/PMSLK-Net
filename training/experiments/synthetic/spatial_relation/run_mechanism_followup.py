#!/usr/bin/env python3
"""Run the matched FC/GAP/GMP compact-backbone comparison."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from utils.runtime import require_validated_runtime, runtime_provenance
from experiments.synthetic.spatial_relation.config import DIFFICULTIES
from experiments.synthetic.spatial_relation.engine import set_seed, train_one_model
from experiments.synthetic.spatial_relation.models import (
    COMPACT_HEAD_MODES,
    CompactCCPCNN,
    StemModel,
    count_trainable_parameters,
    normalize_stem_config,
    stem_config_tag,
)
from experiments.synthetic.spatial_relation.reporting import (
    save_sample_grid,
    write_csv,
    write_json,
    write_torch,
)
from experiments.synthetic.spatial_relation.run_experiment import (
    DEFAULT_DATA_ROOT,
    DEFAULT_OUTPUT_ROOT,
    build_dataset,
    choose_device,
    make_loader,
    portable_path,
    resolve_output_dir,
    sha256_file,
)


STUDIES = (
    "compact_heads",
)


def model_seed_for_study(study: str, seed: int) -> int:
    """Return the fixed compact-control initialization seed."""
    if study == "compact_heads":
        return seed + 700_000
    raise ValueError(f"Unsupported study: {study}")


@dataclass(frozen=True)
class VariantSpec:
    study: str
    name: str
    stem_config: str
    head_mode: str
    use_batch_norm: bool
    use_max_pool: bool

    def build(self, image_size: int) -> StemModel:
        if self.study == "compact_heads":
            return CompactCCPCNN(
                stem_config=self.stem_config,
                head_mode=self.head_mode,
                image_size=image_size,
            )
        raise ValueError(f"Unsupported study: {self.study}")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare FC, GAP, and GMP on one compact backbone."
    )
    parser.add_argument(
        "--studies",
        nargs="+",
        choices=STUDIES,
        default=list(STUDIES),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT / "mechanism_followup",
    )
    parser.add_argument(
        "--data-mode",
        choices=("prepared", "on_the_fly"),
        default="prepared",
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--shape-size", type=int, default=5)
    parser.add_argument("--distances", type=int, nargs="+", default=[8])
    parser.add_argument(
        "--compact-difficulties",
        nargs="+",
        choices=tuple(DIFFICULTIES),
        default=["clear", "weak"],
    )
    parser.add_argument(
        "--compact-heads",
        nargs="+",
        choices=COMPACT_HEAD_MODES,
        default=list(COMPACT_HEAD_MODES),
    )
    parser.add_argument(
        "--compact-stems",
        nargs="+",
        default=["3", "15"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--train-samples", type=int, default=4000)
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
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument(
        "--rerun-existing",
        action="store_true",
        help="Rerun completed run IDs instead of resuming around them.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run one weak condition with capped data and two epochs.",
    )
    return parser.parse_args()


def validate_arguments(args: argparse.Namespace) -> None:
    args.compact_stems = [
        normalize_stem_config(stem) for stem in args.compact_stems
    ]
    if any(distance < 1 for distance in args.distances):
        raise ValueError("--distances must be positive.")
    if min(args.train_samples, args.val_samples, args.test_samples) < 2:
        raise ValueError("All split sizes must be at least two.")
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("--epochs and --batch-size must be positive.")


def read_csv_rows(path: Path) -> List[Dict[str, object]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def validate_existing_output_config(
    output_dir: Path,
    requested_manifest: Dict[str, object],
) -> None:
    """Reject resuming rows produced by a different experimental protocol."""
    raw_path = output_dir / "raw_results.csv"
    if not raw_path.is_file():
        return
    manifest_path = output_dir / "experiment_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(
            f"Existing results have no manifest: {raw_path}. Use a new "
            "--output-dir or explicitly pass --rerun-existing."
        )
    import json

    with manifest_path.open("r", encoding="utf-8") as handle:
        previous = json.load(handle)
    protocol_keys = (
        "study",
        "data_mode",
        "data_root",
        "data_manifest",
        "data_manifest_sha256",
        "image_size",
        "shape_size",
        "distances",
        "difficulties",
        "seeds",
        "train_samples",
        "val_samples",
        "test_samples",
        "epochs",
        "patience",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "variants",
        "runtime_fingerprint",
    )
    mismatches = {
        key: {"existing": previous.get(key), "requested": requested_manifest.get(key)}
        for key in protocol_keys
        if previous.get(key) != requested_manifest.get(key)
    }
    if mismatches:
        raise RuntimeError(
            "Refusing to mix incompatible mechanism-followup protocols in one "
            f"output directory: {mismatches}. Use a new --output-dir or pass "
            "--rerun-existing to recompute the complete selected grid."
        )


def variant_specs(args: argparse.Namespace, study: str) -> List[VariantSpec]:
    if study == "compact_heads":
        return [
            VariantSpec(
                study=study,
                name=f"compact_{head}",
                stem_config=stem,
                head_mode=head,
                use_batch_norm=True,
                use_max_pool=True,
            )
            for head in args.compact_heads
            for stem in args.compact_stems
        ]

    raise ValueError(f"Unsupported study: {study}")


def study_difficulties(args: argparse.Namespace, study: str) -> List[str]:
    if study == "compact_heads":
        return list(args.compact_difficulties)
    raise ValueError(f"Unsupported study: {study}")


def aggregate_rows(
    raw_rows: Sequence[Dict[str, object]],
) -> List[Dict[str, object]]:
    groups: Dict[tuple, List[Dict[str, object]]] = {}
    keys = (
        "study",
        "difficulty",
        "pair_distance",
        "train_samples",
        "variant",
        "stem_config",
        "head_mode",
        "use_batch_norm",
        "use_max_pool",
    )
    for row in raw_rows:
        group_key = tuple(str(row[key]) for key in keys)
        groups.setdefault(group_key, []).append(row)

    summary: List[Dict[str, object]] = []
    for group_key, rows in sorted(groups.items()):
        accuracies = np.array(
            [float(row["test_accuracy"]) for row in rows]
        )
        f1_scores = np.array(
            [float(row["test_macro_f1"]) for row in rows]
        )
        validation = np.array(
            [float(row["best_val_accuracy"]) for row in rows]
        )
        ddof = 1 if len(rows) > 1 else 0
        result: Dict[str, object] = dict(zip(keys, group_key))
        result.update(
            {
                "num_seeds": len(rows),
                "mean_test_accuracy": float(accuracies.mean()),
                "std_test_accuracy": float(accuracies.std(ddof=ddof)),
                "mean_test_macro_f1": float(f1_scores.mean()),
                "std_test_macro_f1": float(f1_scores.std(ddof=ddof)),
                "mean_best_val_accuracy": float(validation.mean()),
                "std_best_val_accuracy": float(
                    validation.std(ddof=ddof)
                ),
                "parameters": int(rows[0]["parameters"]),
            }
        )
        summary.append(result)
    return summary


def save_summary_plot(
    study: str,
    summary_rows: Sequence[Dict[str, object]],
    difficulty: str,
    path: Path,
) -> None:
    rows = [
        row for row in summary_rows if row["difficulty"] == difficulty
    ]
    if not rows:
        return

    figure, axis = plt.subplots(figsize=(8, 4.8))
    if study == "compact_heads":
        heads = list(
            dict.fromkeys(str(row["head_mode"]) for row in rows)
        )
        stems = list(
            dict.fromkeys(str(row["stem_config"]) for row in rows)
        )
        positions = np.arange(len(heads))
        width = 0.8 / len(stems)
        for offset, stem in enumerate(stems):
            stem_rows = {
                str(row["head_mode"]): row
                for row in rows
                if str(row["stem_config"]) == stem
            }
            means = [
                float(stem_rows[head]["mean_test_accuracy"])
                for head in heads
            ]
            errors = [
                float(stem_rows[head]["std_test_accuracy"])
                for head in heads
            ]
            shift = (offset - (len(stems) - 1) / 2) * width
            axis.bar(
                positions + shift,
                means,
                width,
                yerr=errors,
                capsize=3,
                label=f"stem {stem}",
            )
        axis.set_xticks(positions)
        axis.set_xticklabels(heads)
        axis.legend()

    axis.axhline(0.5, color="black", linestyle="--", linewidth=1)
    axis.set_ylim(0.4, 1.02)
    axis.set_ylabel("Test accuracy")
    axis.set_title(f"{study}: difficulty={difficulty}")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_study(
    args: argparse.Namespace,
    study: str,
    device: torch.device,
) -> None:
    output_dir = resolve_output_dir(args.output_dir / study)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "raw_results.csv"
    raw_rows = [] if args.rerun_existing else read_csv_rows(raw_path)
    completed = {str(row["run_id"]) for row in raw_rows}
    specs = variant_specs(args, study)
    difficulties = study_difficulties(args, study)
    pin_memory = device.type == "cuda"

    prepared_manifest = args.data_root.resolve() / "manifest.json"
    if args.data_mode == "prepared" and not prepared_manifest.is_file():
        raise FileNotFoundError(
            f"Prepared-data manifest not found: {prepared_manifest}"
        )
    manifest = {
        "study": study,
        "purpose": "Matched FC/GAP/GMP readout comparison on one compact backbone.",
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
        "difficulties": difficulties,
        "seeds": args.seeds,
        "train_samples": args.train_samples,
        "val_samples": args.val_samples,
        "test_samples": args.test_samples,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "model_seed_policy": "compact-control seed (700000 + seed)",
        "variants": [spec.__dict__ for spec in specs],
        "device": str(device),
        "torch_version": torch.__version__,
        **runtime_provenance(),
        "resume_policy": "skip completed run_id unless --rerun-existing",
    }
    if not args.rerun_existing:
        validate_existing_output_config(output_dir, manifest)
    write_json(manifest, output_dir / "experiment_manifest.json")

    print("=" * 80)
    print("Study:", study)
    print("Output:", output_dir)
    print("Difficulties:", difficulties)
    print("Variants:", [spec.name for spec in specs])
    print("Device:", device)
    print("Already completed:", len(completed))
    print("=" * 80)

    for difficulty in difficulties:
        for pair_distance in args.distances:
            sample_dataset = build_dataset(
                args,
                difficulty,
                pair_distance,
                args.seeds[0],
                "test",
                args.test_samples,
            )
            write_json(
                sample_dataset.audit_summary(),
                output_dir
                / f"dataset_audit_{difficulty}_d{pair_distance}.json",
            )
            sample_path = output_dir / f"samples_{difficulty}_d{pair_distance}.png"
            if not sample_path.is_file():
                save_sample_grid(sample_dataset, sample_path)

            for seed in args.seeds:
                datasets = {
                    "train": build_dataset(
                        args,
                        difficulty,
                        pair_distance,
                        seed,
                        "train",
                        args.train_samples,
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

                for spec in specs:
                    run_id = (
                        f"{difficulty}_d{pair_distance}_n{args.train_samples}"
                        f"_{spec.name}_stem{stem_config_tag(spec.stem_config)}"
                        f"_seed{seed}"
                    )
                    if run_id in completed:
                        print("Skipping completed:", run_id)
                        continue

                    print("\n" + "-" * 80)
                    print("Run:", run_id)
                    set_seed(model_seed_for_study(study, seed))
                    model = spec.build(args.image_size).to(device)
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
                        f"test_acc={metrics['accuracy']:.4f} "
                        f"test_f1={metrics['macro_f1']:.4f} "
                        f"best_val={metrics['best_val_accuracy']:.4f}"
                    )
                    write_csv(
                        [{"run_id": run_id, **row} for row in history],
                        output_dir / "histories" / f"{run_id}.csv",
                    )
                    if args.save_checkpoints:
                        checkpoint_dir = output_dir / "checkpoints"
                        checkpoint_dir.mkdir(parents=True, exist_ok=True)
                        write_torch(
                            {
                                "run_id": run_id,
                                "model_state_dict": trained_model.state_dict(),
                                "metrics": metrics,
                                "variant": spec.__dict__,
                                "image_size": args.image_size,
                            },
                            checkpoint_dir / f"{run_id}.pt",
                        )

                    raw_rows.append(
                        {
                            "run_id": run_id,
                            "study": study,
                            "difficulty": difficulty,
                            "pair_distance": pair_distance,
                            "train_samples": args.train_samples,
                            "seed": seed,
                            "variant": spec.name,
                            "stem_config": spec.stem_config,
                            "head_mode": spec.head_mode,
                            "use_batch_norm": spec.use_batch_norm,
                            "use_max_pool": spec.use_max_pool,
                            "parameters": parameters,
                            "best_epoch": int(metrics["best_epoch"]),
                            "best_val_accuracy": metrics[
                                "best_val_accuracy"
                            ],
                            "best_val_loss": metrics["best_val_loss"],
                            "test_accuracy": metrics["accuracy"],
                            "test_macro_f1": metrics["macro_f1"],
                            "test_loss": metrics["loss"],
                            "trained_epochs": len(history),
                        }
                    )
                    completed.add(run_id)
                    write_csv(raw_rows, raw_path)

    summary_rows = aggregate_rows(raw_rows)
    write_csv(summary_rows, output_dir / "summary_results.csv")
    for difficulty in difficulties:
        save_summary_plot(
            study,
            summary_rows,
            difficulty,
            output_dir / f"accuracy_{difficulty}.png",
        )

    print("\nCompleted study:", study)
    print("Raw results:", raw_path)
    print("Summary:", output_dir / "summary_results.csv")
    for row in summary_rows:
        print(
            f"{row['difficulty']:5s} | {row['variant']:16s} | "
            f"stem={row['stem_config']:5s} | "
            f"Acc={float(row['mean_test_accuracy']):.4f}"
            f"+/-{float(row['std_test_accuracy']):.4f}"
        )


def main() -> None:
    args = parse_arguments()
    validate_arguments(args)
    if args.quick:
        args.seeds = [args.seeds[0]]
        args.compact_difficulties = ["weak"]
        args.train_samples = min(args.train_samples, 1000)
        args.val_samples = min(args.val_samples, 300)
        args.test_samples = min(args.test_samples, 500)
        args.epochs = min(args.epochs, 2)
        args.patience = 0
    device = choose_device(args.device)
    for study in args.studies:
        run_study(args, study, device)


if __name__ == "__main__":
    require_validated_runtime()
    main()

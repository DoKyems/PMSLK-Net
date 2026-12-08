"""CSV, manifest, and figure generation."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

if __package__:
    from .data import HeterogeneousLesionPairDataset
    from .models import StemModel, stem_config_display
else:
    from data import HeterogeneousLesionPairDataset
    from models import StemModel, stem_config_display


def write_csv(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(payload: Mapping[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_torch(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def aggregate_results(
    raw_rows: Sequence[Mapping[str, object]],
) -> List[Dict[str, object]]:
    group_keys = (
        "difficulty",
        "pair_distance",
        "train_samples",
        "family",
        "stem_config",
    )
    groups: Dict[tuple, List[Mapping[str, object]]] = defaultdict(list)
    for row in raw_rows:
        groups[tuple(row[key] for key in group_keys)].append(row)

    output: List[Dict[str, object]] = []
    for key, rows in sorted(groups.items()):
        accuracies = np.array(
            [float(row["test_accuracy"]) for row in rows],
            dtype=np.float64,
        )
        f1_scores = np.array(
            [float(row["test_macro_f1"]) for row in rows],
            dtype=np.float64,
        )
        validation_scores = np.array(
            [float(row["best_val_accuracy"]) for row in rows],
            dtype=np.float64,
        )
        ddof = 1 if len(rows) > 1 else 0
        result = dict(zip(group_keys, key))
        result.update(
            {
                "num_seeds": len(rows),
                "mean_test_accuracy": float(accuracies.mean()),
                "std_test_accuracy": float(accuracies.std(ddof=ddof)),
                "mean_test_macro_f1": float(f1_scores.mean()),
                "std_test_macro_f1": float(f1_scores.std(ddof=ddof)),
                "mean_best_val_accuracy": float(validation_scores.mean()),
                "std_best_val_accuracy": float(
                    validation_scores.std(ddof=ddof)
                ),
                "parameters": int(rows[0]["parameters"]),
            }
        )
        output.append(result)
    return output


def save_sample_grid(
    dataset: HeterogeneousLesionPairDataset,
    path: Path,
    samples_per_class: int = 5,
) -> None:
    chosen = {0: [], 1: []}
    for index, label in enumerate(dataset.labels):
        label_int = int(label)
        if len(chosen[label_int]) < samples_per_class:
            chosen[label_int].append(index)
        if all(len(indices) == samples_per_class for indices in chosen.values()):
            break

    figure, axes = plt.subplots(2, samples_per_class, figsize=(12, 5))
    for row, label in enumerate((1, 0)):
        for column, index in enumerate(chosen[label]):
            image, _, metadata = dataset.generate(index)
            axis = axes[row, column]
            axis.imshow(image.squeeze(0).numpy(), cmap="gray", vmin=0, vmax=1)
            detail = metadata.relation
            axis.set_title(
                f"y={label}\n{detail}",
                fontsize=9,
            )
            axis.axis("off")
    feature_suffix = (
        f", feature={dataset.feature_size}px"
        if hasattr(dataset, "feature_size")
        else ""
    )
    figure.suptitle(
        f"{dataset.difficulty_name}, center distance={dataset.pair_distance}"
        f"{feature_suffix}"
    )
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def stem_channel_labels(model: StemModel) -> List[str]:
    """Map concatenated stem channels back to their receptive-field branch."""
    stem = model.stem_conv
    if isinstance(stem, torch.nn.Conv2d):
        kernel_size = int(stem.kernel_size[0])
        return [
            f"{kernel_size}x{kernel_size} branch | ch {channel}"
            for channel in range(stem.out_channels)
        ]

    labels: List[str] = []
    for kernel_size in getattr(stem, "kernel_sizes", ()):
        branch = getattr(stem, f"branch_{kernel_size}", None)
        if branch is None:
            continue
        labels.extend(
            f"{kernel_size}x{kernel_size} branch | ch {channel}"
            for channel in range(branch.out_channels)
        )
    if len(labels) != int(getattr(stem, "out_channels", len(labels))):
        return [
            f"stem channel {channel}"
            for channel in range(int(getattr(stem, "out_channels", 0)))
        ]
    return labels


@torch.no_grad()
def save_stem_feature_maps(
    model: StemModel,
    dataset: HeterogeneousLesionPairDataset,
    path: Path,
    device: torch.device,
    max_channels: int = 6,
) -> None:
    positive_index = int(np.flatnonzero(dataset.labels == 1)[0])
    image, label = dataset[positive_index]
    model.eval()
    features = model.stem_features(
        image.unsqueeze(0).to(device)
    ).cpu()[0]
    channel_strength = features.flatten(1).amax(dim=1)
    selected = torch.argsort(channel_strength, descending=True)[:max_channels]
    channel_labels = stem_channel_labels(model)
    activation_max = float(features[selected].max()) if len(selected) else 1.0
    if activation_max <= 0:
        activation_max = 1.0

    panels = 2 + len(selected)
    figure, axes = plt.subplots(
        1,
        panels,
        figsize=(2.5 * panels, 2.7),
        squeeze=False,
    )
    axes = axes[0]
    axes[0].imshow(image.squeeze(0).numpy(), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"input (y={int(label)})")
    axes[1].imshow(
        features.mean(dim=0).numpy(),
        cmap="magma",
        vmin=0,
        vmax=activation_max,
    )
    axes[1].set_title("all-channel mean")
    for offset, channel_index in enumerate(selected.tolist(), start=2):
        axes[offset].imshow(
            features[channel_index].numpy(),
            cmap="magma",
            vmin=0,
            vmax=activation_max,
        )
        label_text = (
            channel_labels[channel_index]
            if channel_index < len(channel_labels)
            else f"stem channel {channel_index}"
        )
        axes[offset].set_title(
            f"{label_text}\npeak={float(channel_strength[channel_index]):.3f}",
            fontsize=9,
        )
    for axis in axes:
        axis.axis("off")
    figure.suptitle(
        "Stem activations: first positive test sample; top channels by peak",
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_accuracy_plot(
    summary_rows: Sequence[Mapping[str, object]],
    difficulty: str,
    pair_distance: int,
    train_samples: int,
    path: Path,
) -> None:
    rows = [
        row
        for row in summary_rows
        if row["difficulty"] == difficulty
        and int(row["pair_distance"]) == pair_distance
        and int(row["train_samples"]) == train_samples
    ]
    if not rows:
        return
    families = list(dict.fromkeys(str(row["family"]) for row in rows))
    stem_order = {"3": 0, "15": 1}
    stem_configs = sorted(
        {str(row["stem_config"]) for row in rows},
        key=lambda item: (stem_order.get(item, 99), item),
    )
    x_positions = np.arange(len(families))
    width = 0.8 / len(stem_configs)

    figure, axis = plt.subplots(figsize=(11, 5))
    for config_offset, stem_config in enumerate(stem_configs):
        values = []
        errors = []
        for family in families:
            row = next(
                item
                for item in rows
                if item["family"] == family
                and str(item["stem_config"]) == stem_config
            )
            values.append(float(row["mean_test_accuracy"]))
            errors.append(float(row["std_test_accuracy"]))
        shift = (
            config_offset - (len(stem_configs) - 1) / 2
        ) * width
        axis.bar(
            x_positions + shift,
            values,
            width,
            yerr=errors,
            capsize=3,
            label=f"{stem_config_display(stem_config)} stem",
        )

    axis.axhline(0.5, color="black", linestyle="--", linewidth=1)
    axis.set_ylim(0.4, 1.02)
    axis.set_ylabel("Test accuracy")
    axis.set_xticks(x_positions)
    axis.set_xticklabels(families, rotation=20, ha="right")
    axis.set_title(
        f"difficulty={difficulty}, distance={pair_distance}, "
        f"train n={train_samples}"
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_distance_sweep_plots(
    summary_rows: Sequence[Mapping[str, object]],
    output_dir: Path,
) -> None:
    conditions = sorted(
        {
            (
                str(row["difficulty"]),
                int(row["train_samples"]),
                str(row["family"]),
            )
            for row in summary_rows
        }
    )
    for difficulty, train_samples, family in conditions:
        rows = [
            row
            for row in summary_rows
            if row["difficulty"] == difficulty
            and int(row["train_samples"]) == train_samples
            and row["family"] == family
        ]
        distances = sorted({int(row["pair_distance"]) for row in rows})
        if len(distances) < 2:
            continue
        stem_order = {"3": 0, "15": 1}
        stem_configs = sorted(
            {str(row["stem_config"]) for row in rows},
            key=lambda item: (stem_order.get(item, 99), item),
        )
        figure, axis = plt.subplots(figsize=(6.5, 4.5))
        for stem_config in stem_configs:
            config_rows = {
                int(row["pair_distance"]): row
                for row in rows
                if str(row["stem_config"]) == stem_config
            }
            means = [
                float(config_rows[distance]["mean_test_accuracy"])
                for distance in distances
            ]
            errors = [
                float(config_rows[distance]["std_test_accuracy"])
                for distance in distances
            ]
            axis.errorbar(
                distances,
                means,
                yerr=errors,
                marker="o",
                capsize=3,
                label=f"{stem_config_display(stem_config)} stem",
            )
        axis.axhline(0.5, color="black", linestyle="--", linewidth=1)
        axis.set_ylim(0.4, 1.02)
        axis.set_xlabel("Circle-triangle center distance (pixels)")
        axis.set_ylabel("Test accuracy")
        axis.set_title(
            f"{family}: {difficulty}, train n={train_samples}"
        )
        axis.grid(alpha=0.25)
        axis.legend()
        figure.tight_layout()
        figure.savefig(
            output_dir
            / f"distance_sweep_{difficulty}_n{train_samples}_{family}.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(figure)

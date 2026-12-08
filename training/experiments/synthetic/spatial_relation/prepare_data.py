#!/usr/bin/env python3
"""Materialize deterministic synthetic splits as fixed compressed datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from utils.runtime import require_validated_runtime, runtime_provenance
from experiments.synthetic.spatial_relation.config import DIFFICULTIES
from experiments.synthetic.spatial_relation.data import (
    HeterogeneousLesionPairDataset,
)


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = REPOSITORY_ROOT / "data" / "synthetic" / "spatial_relation" / "prepared"
SPLIT_SEED_OFFSETS = {
    "train": 10_000,
    "val": 20_000,
    "test": 30_000,
}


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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def materialize_split(
    path: Path,
    num_samples: int,
    image_size: int,
    shape_size: int,
    pair_distance: int,
    difficulty: str,
    seed: int,
    overwrite: bool,
) -> Dict[str, object]:
    try:
        display_path = str(path.relative_to(REPOSITORY_ROOT))
    except ValueError:
        display_path = str(path)
    if path.exists() and not overwrite:
        return {
            "path": display_path,
            "num_samples": num_samples,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
            "status": "reused",
        }

    dataset = HeterogeneousLesionPairDataset(
        num_samples=num_samples,
        image_size=image_size,
        shape_size=shape_size,
        pair_distance=pair_distance,
        difficulty=difficulty,
        seed=seed,
    )
    images = np.empty(
        (num_samples, image_size, image_size),
        dtype=np.uint8,
    )
    labels = np.empty(num_samples, dtype=np.uint8)
    relations = np.empty(num_samples, dtype="<U16")
    centers = np.empty((num_samples, 4), dtype=np.int16)

    for index in range(num_samples):
        image, label, metadata = dataset.generate(index)
        images[index] = np.rint(
            image.squeeze(0).numpy() * 255.0
        ).astype(np.uint8)
        labels[index] = int(label)
        relations[index] = metadata.relation
        centers[index] = (
            *metadata.circle_center,
            *metadata.triangle_center,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        images=images,
        labels=labels,
        relations=relations,
        centers=centers,
        image_size=np.int16(image_size),
        shape_size=np.int16(shape_size),
        pair_distance=np.int16(pair_distance),
        difficulty=np.array(difficulty),
    )
    return {
        "path": display_path,
        "num_samples": num_samples,
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
        "status": "created",
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT,
    )
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--shape-size", type=int, default=5)
    parser.add_argument("--distances", type=int, nargs="+", default=[8])
    parser.add_argument(
        "--difficulties",
        nargs="+",
        choices=list(DIFFICULTIES),
        default=["clear", "weak"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--train-samples",
        type=int,
        nargs="+",
        default=[4000],
    )
    parser.add_argument("--val-samples", type=int, default=1000)
    parser.add_argument("--test-samples", type=int, default=2000)
    parser.add_argument(
        "--no-quick-splits",
        action="store_true",
        help="Do not additionally prepare the default quick-run split sizes.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    output_root = args.output_dir.resolve()
    records: List[Dict[str, object]] = []

    for difficulty in args.difficulties:
        for distance in args.distances:
            for seed in args.seeds:
                split_sizes = [
                    ("val", args.val_samples),
                    ("test", args.test_samples),
                    *[
                        ("train", train_samples)
                        for train_samples in args.train_samples
                    ],
                ]
                if not args.no_quick_splits:
                    split_sizes.extend(
                        [
                            ("train", min(args.train_samples[0], 1000)),
                            ("val", min(args.val_samples, 300)),
                            ("test", min(args.test_samples, 500)),
                        ]
                    )
                split_sizes = list(dict.fromkeys(split_sizes))
                for split, num_samples in split_sizes:
                    path = prepared_split_path(
                        output_root,
                        difficulty,
                        distance,
                        seed,
                        split,
                        num_samples,
                    )
                    print(
                        f"Preparing {difficulty}, d={distance}, seed={seed}, "
                        f"{split} n={num_samples}"
                    )
                    record = materialize_split(
                        path=path,
                        num_samples=num_samples,
                        image_size=args.image_size,
                        shape_size=args.shape_size,
                        pair_distance=distance,
                        difficulty=difficulty,
                        seed=SPLIT_SEED_OFFSETS[split] + seed,
                        overwrite=args.overwrite,
                    )
                    record.update(
                        {
                            "difficulty": difficulty,
                            "pair_distance": distance,
                            "seed": seed,
                            "split": split,
                        }
                    )
                    records.append(record)

    manifest = {
        **runtime_provenance(),
        "format": "compressed NPZ",
        "image_encoding": "uint8 in [0,255]; loader returns float32 / 255",
        "generator": "HeterogeneousLesionPairDataset",
        "image_size": args.image_size,
        "shape_size": args.shape_size,
        "distances": args.distances,
        "difficulties": args.difficulties,
        "seeds": args.seeds,
        "train_samples": args.train_samples,
        "val_samples": args.val_samples,
        "test_samples": args.test_samples,
        "files": records,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
    print(f"Prepared manifest: {manifest_path}")


if __name__ == "__main__":
    require_validated_runtime()
    main()

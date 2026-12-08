import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import config
from utils.runtime import require_validated_runtime


TEST_IMAGES_PER_CLASS = 200
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}


def list_images(directory):
    return sorted(
        path for path in Path(directory).iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def copy_images(paths, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for src in paths:
        shutil.copy2(src, destination / src.name)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preprocess_dataset(dataset_key, overwrite=False):
    config.configure_dataset(dataset_key)
    raw_root = Path(config.raw_dataset_dir)
    output_root = Path(config.processed_dataset_dir).resolve()
    allowed_root = (Path(config.DATA_ROOT) / "processed").resolve()
    try:
        output_root.relative_to(allowed_root)
    except ValueError as exc:
        raise ValueError(
            f"Refusing to write outside the natural-image processed root: {output_root}"
        ) from exc
    if output_root == allowed_root:
        raise ValueError("Refusing to replace the entire processed-data root")
    rng = random.Random(config.dataset_seed)

    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_root}")
    if output_root.exists():
        if not overwrite:
            print(f"Skip existing processed dataset: {output_root}")
            return output_root
        shutil.rmtree(output_root)

    manifest_rows = []
    split_counts = []

    for class_code, class_name in config.selected_classes.items():
        raw_train_dir = raw_root / 'train' / class_code
        raw_val_dir = raw_root / 'val' / class_code
        if not raw_train_dir.is_dir():
            raise FileNotFoundError(f"Missing train class directory: {raw_train_dir}")
        if not raw_val_dir.is_dir():
            raise FileNotFoundError(f"Missing val class directory: {raw_val_dir}")

        train_images = list_images(raw_train_dir)
        val_images = list_images(raw_val_dir)
        if len(val_images) < TEST_IMAGES_PER_CLASS:
            raise ValueError(
                f"{class_code} has only {len(val_images)} val images; "
                f"{TEST_IMAGES_PER_CLASS} are required for test."
            )

        selected_test = set(rng.sample(val_images, TEST_IMAGES_PER_CLASS))
        selected_val = [path for path in val_images if path not in selected_test]
        selected_test = sorted(selected_test)

        copy_images(train_images, output_root / 'train' / class_name)
        copy_images(selected_val, output_root / 'val' / class_name)
        copy_images(selected_test, output_root / 'test' / class_name)

        display_name = config.display_names[class_name]
        split_counts.append({
            'class_code': class_code,
            'class_name': class_name,
            'display_name': display_name,
            'train': len(train_images),
            'val': len(selected_val),
            'test': len(selected_test),
        })

        for split_name, paths in (
            ('train', train_images),
            ('val', selected_val),
            ('test', selected_test),
        ):
            for src in paths:
                manifest_rows.append({
                    'split': split_name,
                    'class_name': class_name,
                    'display_name': display_name,
                    'class_code': class_code,
                    'source_path': src.relative_to(raw_root).as_posix(),
                    'filename': src.name,
                    'destination_path': (
                        Path(split_name) / class_name / src.name
                    ).as_posix(),
                    'sha256': file_sha256(src),
                })

    with (output_root / 'split_manifest.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                'split', 'class_name', 'display_name', 'class_code',
                'source_path', 'filename', 'destination_path', 'sha256',
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    with (output_root / 'split_counts.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['class_code', 'class_name', 'display_name', 'train', 'val', 'test'],
        )
        writer.writeheader()
        writer.writerows(split_counts)

    dataset_fingerprint = config.compute_dataset_fingerprint(output_root)
    manifest_payload = {
        "format_version": 1,
        "dataset_key": dataset_key,
        "dataset_name": config.dataset_name,
        "split_seed": config.dataset_seed,
        "test_images_per_class": TEST_IMAGES_PER_CLASS,
        "dataset_fingerprint": dataset_fingerprint,
        "images": manifest_rows,
        "split_counts": split_counts,
    }
    with (output_root / 'dataset_manifest.json').open('w', encoding='utf-8') as f:
        json.dump(manifest_payload, f, indent=2, ensure_ascii=False)

    print(f"Created: {output_root}")
    print(f"Dataset: {config.dataset_name}")
    print(f"Seed: {config.dataset_seed}")
    print(f"Dataset fingerprint: {dataset_fingerprint}")
    for row in split_counts:
        print(
            f"{row['class_code']} {row['display_name']}: "
            f"train={row['train']} val={row['val']} test={row['test']}"
        )
    return output_root


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Preprocess Imagenette2/Imagewoof2 4-class datasets.")
    parser.add_argument(
        "--dataset",
        choices=list(config.DATASET_CONFIGS.keys()) + ['all'],
        default=None,
        help="Dataset to preprocess. Omit for interactive selection.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Regenerate an existing processed dataset.")
    return parser


def main():
    args = build_arg_parser().parse_args()
    if args.dataset == 'all':
        for dataset_key in config.DATASET_CONFIGS:
            preprocess_dataset(dataset_key, overwrite=args.overwrite)
        return
    if args.dataset:
        preprocess_dataset(args.dataset, overwrite=args.overwrite)
        return

    dataset_key = config.select_dataset_interactive()
    preprocess_dataset(dataset_key, overwrite=args.overwrite)


if __name__ == '__main__':
    require_validated_runtime()
    main()

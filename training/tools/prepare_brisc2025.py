from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.runtime import require_validated_runtime

DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "brisc2025" / "raw"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "brisc2025" / "cleaned_test_dedup_v2"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
EXPECTED_RAW_COUNTS = {"train": 5000, "test": 1000}
EXPECTED_CLEANED_COUNTS = {
    "remove-train": {"train": 4864, "test": 992},
    "remove-test": {"train": 4962, "test": 894},
}
DEFAULT_CROSS_SPLIT_POLICY = "remove-test"
SCHEMA_VERSION = 2


@dataclass(frozen=True)
class ImageRecord:
    split: str
    class_name: str
    relative_path: str
    source_path: Path
    pixel_sha256: str
    file_sha256: str
    byte_size: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decoded_pixel_sha256(path: Path) -> str:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        digest = hashlib.sha256()
        digest.update(f"RGB:{rgb.width}x{rgb.height}:".encode("ascii"))
        digest.update(rgb.tobytes())
    return digest.hexdigest()


def image_paths(split_root: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in split_root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.relative_to(split_root).as_posix(),
    )


def scan_split(classification_root: Path, split: str) -> list[ImageRecord]:
    split_root = classification_root / split
    if not split_root.is_dir():
        raise FileNotFoundError(f"Missing BRISC2025 split directory: {split_root}")

    records: list[ImageRecord] = []
    for path in image_paths(split_root):
        relative_path = path.relative_to(split_root)
        if len(relative_path.parts) < 2:
            raise ValueError(f"Image is not inside a class directory: {path}")
        records.append(
            ImageRecord(
                split=split,
                class_name=relative_path.parts[0],
                relative_path=relative_path.as_posix(),
                source_path=path,
                pixel_sha256=decoded_pixel_sha256(path),
                file_sha256=sha256_file(path),
                byte_size=path.stat().st_size,
            )
        )
    if not records:
        raise ValueError(f"No supported images found in {split_root}")
    return records


def verify_official_manifest(
    raw_root: Path,
    records: Iterable[ImageRecord],
    required: bool,
) -> dict[str, object] | None:
    manifest_path = raw_root / "manifest.csv"
    if not manifest_path.is_file():
        if required:
            raise FileNotFoundError(f"Official BRISC2025 manifest is missing: {manifest_path}")
        return None

    expected: dict[str, str] = {}
    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("task") != "classification":
                continue
            relative_path = row["relative_path"].replace("\\", "/")
            expected[relative_path] = row["sha256"].lower()

    actual = {
        record.source_path.relative_to(raw_root).as_posix(): record.file_sha256
        for record in records
    }
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    mismatched = sorted(
        path for path in set(expected) & set(actual) if expected[path] != actual[path]
    )
    if missing or extra or mismatched:
        raise ValueError(
            "Raw BRISC2025 files do not match the official manifest: "
            f"missing={missing[:5]}, extra={extra[:5]}, sha256_mismatch={mismatched[:5]}"
        )
    return {
        "path": str(manifest_path),
        "sha256": sha256_file(manifest_path),
        "classification_entries": len(expected),
        "all_classification_files_verified": True,
    }


def group_by_pixel_hash(records: Iterable[ImageRecord]) -> dict[str, list[ImageRecord]]:
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        groups[record.pixel_sha256].append(record)
    for group in groups.values():
        group.sort(key=lambda record: record.relative_path)
    return dict(groups)


def validate_labels(groups: Iterable[list[ImageRecord]]) -> None:
    conflicts = []
    for group in groups:
        labels = sorted({record.class_name for record in group})
        if len(labels) > 1:
            conflicts.append(
                {
                    "pixel_sha256": group[0].pixel_sha256,
                    "labels": labels,
                    "paths": [f"{record.split}/{record.relative_path}" for record in group],
                }
            )
    if conflicts:
        preview = json.dumps(conflicts[:5], indent=2, ensure_ascii=False)
        raise ValueError(f"Pixel-identical images have conflicting labels:\n{preview}")


def class_counts(records: Iterable[ImageRecord]) -> dict[str, int]:
    return dict(sorted(Counter(record.class_name for record in records).items()))


def dataset_fingerprint(records: Iterable[ImageRecord]) -> str:
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda item: (item.split, item.relative_path)):
        digest.update(
            (
                f"{record.split}\0{record.relative_path}\0{record.class_name}\0"
                f"{record.pixel_sha256}\0{record.file_sha256}\n"
            ).encode("utf-8")
        )
    return digest.hexdigest()


def _deduplicate_within_split(
    records: list[ImageRecord],
) -> tuple[list[ImageRecord], list[tuple[ImageRecord, ImageRecord]]]:
    kept_records: list[ImageRecord] = []
    removed_pairs: list[tuple[ImageRecord, ImageRecord]] = []
    for group in group_by_pixel_hash(records).values():
        kept = group[0]
        kept_records.append(kept)
        removed_pairs.extend((duplicate, kept) for duplicate in group[1:])
    kept_records.sort(key=lambda record: record.relative_path)
    removed_pairs.sort(key=lambda pair: pair[0].relative_path)
    return kept_records, removed_pairs


def build_plan(
    train_records: list[ImageRecord],
    test_records: list[ImageRecord],
    cross_split_policy: str = DEFAULT_CROSS_SPLIT_POLICY,
) -> dict[str, object]:
    if cross_split_policy not in EXPECTED_CLEANED_COUNTS:
        raise ValueError(
            f"Unsupported cross-split policy: {cross_split_policy}. "
            f"Choose one of {sorted(EXPECTED_CLEANED_COUNTS)}"
        )
    train_groups = group_by_pixel_hash(train_records)
    test_groups = group_by_pixel_hash(test_records)
    validate_labels(list(train_groups.values()) + list(test_groups.values()))

    cross_hashes = sorted(set(train_groups) & set(test_groups))
    for pixel_hash in cross_hashes:
        validate_labels([train_groups[pixel_hash] + test_groups[pixel_hash]])

    train_cross_removed: list[ImageRecord] = []
    test_cross_removed: list[ImageRecord] = []
    remaining_train = train_records
    remaining_test = test_records
    if cross_split_policy == "remove-train":
        train_cross_removed = sorted(
            (record for pixel_hash in cross_hashes for record in train_groups[pixel_hash]),
            key=lambda record: record.relative_path,
        )
        removed_paths = {record.source_path for record in train_cross_removed}
        remaining_train = [
            record for record in train_records if record.source_path not in removed_paths
        ]
    else:
        test_cross_removed = sorted(
            (record for pixel_hash in cross_hashes for record in test_groups[pixel_hash]),
            key=lambda record: record.relative_path,
        )
        removed_paths = {record.source_path for record in test_cross_removed}
        remaining_test = [
            record for record in test_records if record.source_path not in removed_paths
        ]

    train_kept, train_internal_removed = _deduplicate_within_split(remaining_train)
    test_kept, test_internal_removed = _deduplicate_within_split(remaining_test)

    cross_pairs = [
        (train_record, test_record)
        for pixel_hash in cross_hashes
        for train_record in train_groups[pixel_hash]
        for test_record in test_groups[pixel_hash]
    ]
    return {
        "cross_hashes": cross_hashes,
        "cross_pairs": cross_pairs,
        "cross_split_policy": cross_split_policy,
        "train_cross_removed": train_cross_removed,
        "test_cross_removed": test_cross_removed,
        "train_internal_removed": train_internal_removed,
        "test_internal_removed": test_internal_removed,
        "train_kept": train_kept,
        "test_kept": test_kept,
    }


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_manifests(
    stage_root: Path,
    raw_root: Path,
    train_records: list[ImageRecord],
    test_records: list[ImageRecord],
    plan: dict[str, object],
    official_manifest: dict[str, object] | None,
) -> dict[str, object]:
    manifests = stage_root / "manifests"
    cross_pairs = plan["cross_pairs"]
    train_cross_removed = plan["train_cross_removed"]
    test_cross_removed = plan["test_cross_removed"]
    train_internal_removed = plan["train_internal_removed"]
    test_internal_removed = plan["test_internal_removed"]
    train_kept = plan["train_kept"]
    test_kept = plan["test_kept"]
    kept_records = [*train_kept, *test_kept]

    write_csv(
        manifests / "cross_split_pairs.csv",
        ["pixel_sha256", "train_path", "test_path", "byte_identical"],
        (
            {
                "pixel_sha256": train.pixel_sha256,
                "train_path": f"train/{train.relative_path}",
                "test_path": f"test/{test.relative_path}",
                "byte_identical": train.file_sha256 == test.file_sha256,
            }
            for train, test in cross_pairs
        ),
    )
    write_csv(
        manifests / "removed_train_cross_split.csv",
        ["pixel_sha256", "removed_path", "matching_other_split_paths"],
        (
            {
                "pixel_sha256": record.pixel_sha256,
                "removed_path": f"train/{record.relative_path}",
                "matching_other_split_paths": ";".join(
                    f"test/{test.relative_path}"
                    for test in test_records
                    if test.pixel_sha256 == record.pixel_sha256
                ),
            }
            for record in train_cross_removed
        ),
    )
    write_csv(
        manifests / "removed_test_cross_split.csv",
        ["pixel_sha256", "removed_path", "matching_other_split_paths"],
        (
            {
                "pixel_sha256": record.pixel_sha256,
                "removed_path": f"test/{record.relative_path}",
                "matching_other_split_paths": ";".join(
                    f"train/{train.relative_path}"
                    for train in train_records
                    if train.pixel_sha256 == record.pixel_sha256
                ),
            }
            for record in test_cross_removed
        ),
    )
    for filename, pairs in (
        ("removed_train_internal.csv", train_internal_removed),
        ("removed_test_internal.csv", test_internal_removed),
    ):
        write_csv(
            manifests / filename,
            ["pixel_sha256", "removed_path", "kept_path", "byte_identical"],
            (
                {
                    "pixel_sha256": removed.pixel_sha256,
                    "removed_path": f"{removed.split}/{removed.relative_path}",
                    "kept_path": f"{kept.split}/{kept.relative_path}",
                    "byte_identical": removed.file_sha256 == kept.file_sha256,
                }
                for removed, kept in pairs
            ),
        )
    write_csv(
        manifests / "cleaned_inventory.csv",
        [
            "split",
            "class_name",
            "relative_path",
            "pixel_sha256",
            "file_sha256",
            "byte_size",
        ],
        (
            {
                key: value
                for key, value in asdict(record).items()
                if key != "source_path"
            }
            for record in kept_records
        ),
    )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "preparation_code_sha256": sha256_file(Path(__file__).resolve()),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(raw_root),
        "method": "SHA-256 over decoded RGB dimensions and pixels",
        "cross_split_policy": plan["cross_split_policy"],
        "policy": [
            (
                "remove every train image whose decoded pixels occur in test"
                if plan["cross_split_policy"] == "remove-train"
                else "remove every test image whose decoded pixels occur in train"
            ),
            "within each remaining split, keep the lexicographically first relative path",
        ],
        "raw": {
            "train_images": len(train_records),
            "test_images": len(test_records),
            "train_unique_pixel_hashes": len(group_by_pixel_hash(train_records)),
            "test_unique_pixel_hashes": len(group_by_pixel_hash(test_records)),
            "train_class_counts": class_counts(train_records),
            "test_class_counts": class_counts(test_records),
            "fingerprint": dataset_fingerprint([*train_records, *test_records]),
            "official_manifest": official_manifest,
        },
        "removed": {
            "cross_split_unique_pixel_hashes": len(plan["cross_hashes"]),
            "cross_split_pairs": len(cross_pairs),
            "train_cross_split_images": len(train_cross_removed),
            "test_cross_split_images": len(test_cross_removed),
            "train_internal_images": len(train_internal_removed),
            "test_internal_images": len(test_internal_removed),
        },
        "cleaned": {
            "train_images": len(train_kept),
            "test_images": len(test_kept),
            "train_class_counts": class_counts(train_kept),
            "test_class_counts": class_counts(test_kept),
            "fingerprint": dataset_fingerprint(kept_records),
        },
    }
    with (manifests / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    return summary


def validate_expected_counts(summary: dict[str, object], allow_nonofficial_counts: bool) -> None:
    if allow_nonofficial_counts:
        return
    raw = summary["raw"]
    cleaned = summary["cleaned"]
    for split, expected in EXPECTED_RAW_COUNTS.items():
        actual = raw[f"{split}_images"]
        if actual != expected:
            raise ValueError(
                f"Official raw {split} count should be {expected}, found {actual}. "
                "Use --allow-nonofficial-counts only for deliberate fixture/custom data."
            )
    cross_split_policy = summary["cross_split_policy"]
    for split, expected in EXPECTED_CLEANED_COUNTS[cross_split_policy].items():
        actual = cleaned[f"{split}_images"]
        if actual != expected:
            raise ValueError(
                f"Expected cleaned {split} count {expected}, found {actual}. "
                "The raw release or deduplication result differs from the audited BRISC2025 copy."
            )


def validate_cleaned(records: list[ImageRecord]) -> None:
    train = [record for record in records if record.split == "train"]
    test = [record for record in records if record.split == "test"]
    train_hashes = {record.pixel_sha256 for record in train}
    test_hashes = {record.pixel_sha256 for record in test}
    if len(train_hashes) != len(train):
        raise AssertionError("Cleaned train split still contains decoded-pixel duplicates")
    if len(test_hashes) != len(test):
        raise AssertionError("Cleaned test split still contains decoded-pixel duplicates")
    if train_hashes & test_hashes:
        raise AssertionError("Cleaned train and test splits still overlap")


def copy_kept_records(stage_root: Path, records: Iterable[ImageRecord]) -> None:
    classification_root = stage_root / "classification_task"
    for record in records:
        destination = classification_root / record.split / Path(record.relative_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(record.source_path, destination)


def ensure_safe_roots(raw_root: Path, output_root: Path) -> None:
    raw_root = raw_root.resolve()
    output_root = output_root.resolve()
    if raw_root == output_root or raw_root in output_root.parents or output_root in raw_root.parents:
        raise ValueError(
            "Raw and cleaned roots must be separate, non-nested directories to keep raw data immutable"
        )


def prepare(
    raw_root: Path,
    output_root: Path,
    apply: bool,
    allow_nonofficial_counts: bool,
    cross_split_policy: str = DEFAULT_CROSS_SPLIT_POLICY,
) -> dict[str, object]:
    raw_root = raw_root.resolve()
    output_root = output_root.resolve()
    ensure_safe_roots(raw_root, output_root)
    classification_root = raw_root / "classification_task"
    train_records = scan_split(classification_root, "train")
    test_records = scan_split(classification_root, "test")
    official_manifest = verify_official_manifest(
        raw_root,
        [*train_records, *test_records],
        required=not allow_nonofficial_counts,
    )
    plan = build_plan(train_records, test_records, cross_split_policy)

    preview = {
        "raw_train": len(train_records),
        "raw_test": len(test_records),
        "cross_unique_hashes": len(plan["cross_hashes"]),
        "cross_pairs": len(plan["cross_pairs"]),
        "cross_split_policy": plan["cross_split_policy"],
        "remove_train_cross": len(plan["train_cross_removed"]),
        "remove_test_cross": len(plan["test_cross_removed"]),
        "remove_train_internal": len(plan["train_internal_removed"]),
        "remove_test_internal": len(plan["test_internal_removed"]),
        "cleaned_train": len(plan["train_kept"]),
        "cleaned_test": len(plan["test_kept"]),
    }
    print(json.dumps(preview, indent=2, sort_keys=True))
    if not apply:
        print("Dry run only. Pass --apply to create the cleaned dataset and manifests.")
        return preview
    if output_root.exists():
        raise FileExistsError(
            f"Output already exists: {output_root}. Move it aside explicitly before rebuilding."
        )

    output_root.parent.mkdir(parents=True, exist_ok=True)
    stage_root = output_root.with_name(f".{output_root.name}.staging-{os.getpid()}")
    if stage_root.exists():
        raise FileExistsError(f"Staging directory already exists: {stage_root}")
    try:
        stage_root.mkdir()
        kept = [*plan["train_kept"], *plan["test_kept"]]
        copy_kept_records(stage_root, kept)
        summary = write_manifests(
            stage_root,
            raw_root,
            train_records,
            test_records,
            plan,
            official_manifest,
        )
        validate_expected_counts(summary, allow_nonofficial_counts)
        copied_train = scan_split(stage_root / "classification_task", "train")
        copied_test = scan_split(stage_root / "classification_task", "test")
        validate_cleaned([*copied_train, *copied_test])
        if dataset_fingerprint(kept) != dataset_fingerprint([*copied_train, *copied_test]):
            raise AssertionError("Copied cleaned dataset fingerprint does not match the plan")
        stage_root.replace(output_root)
    except Exception:
        shutil.rmtree(stage_root, ignore_errors=True)
        raise

    print(f"Created cleaned BRISC2025 dataset: {output_root}")
    print(f"Manifest: {output_root / 'manifests' / 'summary.json'}")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build an immutable-source BRISC2025 classification copy with exact decoded-pixel "
            "cross-split overlap removed according to an explicit policy, followed by "
            "within-train and within-test deduplication."
        )
    )
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--apply", action="store_true", help="Create the cleaned dataset; default is audit-only")
    parser.add_argument(
        "--cross-split-policy",
        choices=sorted(EXPECTED_CLEANED_COUNTS),
        default=DEFAULT_CROSS_SPLIT_POLICY,
        help=(
            "Which side of exact train-test overlap to remove. The default remove-test policy "
            "preserves the unique training pool and evaluates only on non-overlapping test images."
        ),
    )
    parser.add_argument(
        "--allow-nonofficial-counts",
        action="store_true",
        help="Permit counts other than the audited official BRISC2025 release (for tests/custom data)",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    try:
        prepare(
            args.raw_root,
            args.output_root,
            args.apply,
            args.allow_nonofficial_counts,
            args.cross_split_policy,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    require_validated_runtime()
    main()

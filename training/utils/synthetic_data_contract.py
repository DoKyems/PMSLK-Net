"""Check prepared synthetic bytes and experimental conditions before use."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def validate_prepared_split(path, root, *, image_size, shape_size, distance,
                            difficulty, seed, split, num_samples):
    root, path = Path(root).resolve(), Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Prepared split must be inside its declared data root")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
    for key, value in {"image_size": image_size, "shape_size": shape_size}.items():
        if manifest.get(key) != value:
            raise ValueError(f"Synthetic manifest condition mismatch: {key}")
    relative = path.relative_to(root).as_posix()
    # Imported manifests retain original project-relative paths, including
    # Windows separators. Match the complete condition suffix, never a basename.
    matches = [row for row in manifest.get("files", [])
               if str(row["path"]).replace("\\", "/").endswith("/" + relative)
               or str(row["path"]).replace("\\", "/") == relative]
    if len(matches) != 1:
        raise ValueError(f"Expected one prepared manifest entry: {relative}")
    row = matches[0]
    for key, value in {"pair_distance": distance, "difficulty": difficulty,
                       "seed": seed, "split": split, "num_samples": num_samples}.items():
        if row.get(key) != value:
            raise ValueError(f"Synthetic split condition mismatch: {key}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != row.get("sha256") or path.stat().st_size != row.get("bytes"):
        raise ValueError(f"Prepared split bytes differ from the manifest: {relative}")
    return row


def validate_loaded_split(dataset, *, image_size, shape_size, distance,
                          difficulty, num_samples):
    expected = {"image_size": image_size, "shape_size": shape_size,
                "pair_distance": distance, "difficulty_name": difficulty}
    for key, value in expected.items():
        if getattr(dataset, key) != value:
            raise ValueError(f"Prepared NPZ condition mismatch: {key}")
    if len(dataset) != num_samples:
        raise ValueError("Prepared NPZ sample count mismatch")
    if set(dataset.labels.tolist()) != {0, 1}:
        raise ValueError("Synthetic split must contain only both binary labels")
    if len(dataset.relations) != num_samples:
        raise ValueError("Synthetic relation metadata length mismatch")

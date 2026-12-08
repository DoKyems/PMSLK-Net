"""Pure validation for explicit ablation plans and reduced-data lineage."""

from decimal import Decimal
import math
import re


SUBSET_IDENTITY_KEYS = (
    "dataset_name", "dataset_fingerprint", "split_source", "split_seed",
    "train_fraction", "val_fraction", "subset_seed", "split_fingerprint",
    "selected_split_fingerprint", "class_to_idx", "full_train_samples",
    "selected_train_samples", "full_validation_samples",
    "selected_validation_samples", "full_train_class_counts",
    "selected_train_class_counts", "full_validation_class_counts",
    "selected_validation_class_counts",
)


def _fraction(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Pruning ratios must be JSON numbers, not booleans or strings")
    if not math.isfinite(value) or not 0 < value < 1:
        raise ValueError("Pruning ratios must be finite and strictly between zero and one")
    return float(value)


def _positive_count(value):
    if type(value) is not int or value <= 0:
        raise ValueError("global_prune_count must be a positive integer")
    return value


def _percent_token(value):
    value = _fraction(value)
    # Strip fractional zeros only, without turning 50 into 5.
    text = format(Decimal(str(value)) * 100, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", "p")


def ratio_label(ratios, mode, global_scope=None, global_prune_count=None):
    if mode == "global":
        if global_scope not in ("conv_all", "spatial_3_9_15"):
            raise ValueError("Invalid global scope")
        if global_prune_count is not None:
            return f"global_{global_scope}_count_{_positive_count(global_prune_count)}"
        return f"global_{global_scope}_{_percent_token(ratios['global'])}%"
    if global_prune_count is not None:
        raise ValueError("An exact global count is invalid for kernel-wise pruning")
    if mode == "selective":
        return f"{_percent_token(ratios[9])}_{_percent_token(ratios[15])}%"
    return "_".join(f"{k}x{k}_{_percent_token(v)}%" for k, v in sorted(ratios.items()))


def normalize_ratio_plan(payload, specs, selected_keys):
    """Accept an explicit key -> list-of-ratio-specs JSON object; no fallbacks."""
    if not isinstance(payload, dict) or not payload:
        raise ValueError("A ratio plan must be a nonempty JSON object")
    unknown = set(payload) - set(specs)
    if unknown:
        raise ValueError(f"Unknown ablation keys: {sorted(unknown)}")
    missing = set(selected_keys) - set(payload)
    if missing:
        raise ValueError(f"Missing selected ablation keys: {sorted(missing)}")
    normalized = {}
    # Validate the entire supplied document even when only a subset is selected.
    for key, entries in payload.items():
        spec = specs[key]
        if isinstance(entries, dict):
            entries = [entries if "ratios" in entries else {"ratios": entries}]
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"{key}: ratio specs must be a nonempty list")
        items, labels = [], set()
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) - {"ratios", "global_scope", "global_prune_count"}:
                raise ValueError(f"{key}: unsupported ratio-spec fields")
            raw = entry.get("ratios")
            if not isinstance(raw, dict) or not raw:
                raise ValueError(f"{key}: ratios must be a nonempty object")
            if spec.pruning_mode == "global":
                scope = "conv_all" if spec.global_target_kernels is None else "spatial_3_9_15"
                if set(raw) != {"global"} or entry.get("global_scope", scope) != scope:
                    raise ValueError(f"{key}: global ratio/scope mismatch")
                item = {"ratios": {"global": _fraction(raw["global"])}, "global_scope": scope}
                if "global_prune_count" in entry:
                    item["global_prune_count"] = _positive_count(entry["global_prune_count"])
            else:
                if set(entry) != {"ratios"}:
                    raise ValueError(f"{key}: global fields are invalid for kernel pruning")
                ratios = {}
                for kernel, value in raw.items():
                    if isinstance(kernel, bool) or not re.fullmatch(r"[1-9][0-9]*", str(kernel)):
                        raise ValueError(f"{key}: invalid kernel key {kernel!r}")
                    kernel = int(kernel)
                    if kernel in ratios:
                        raise ValueError(f"{key}: duplicate normalized kernel")
                    ratios[kernel] = _fraction(value)
                expected = set(spec.kernels) - {3}
                if set(ratios) != expected:
                    raise ValueError(f"{key}: expected pruning kernels {sorted(expected)}, got {sorted(ratios)}")
                item = {"ratios": ratios}
            label = ratio_label(item["ratios"], spec.pruning_mode, item.get("global_scope"), item.get("global_prune_count"))
            if label in labels:
                raise ValueError(f"{key}: duplicate/colliding ratio label {label}")
            labels.add(label)
            items.append(item)
        normalized[key] = items
    return {key: normalized[key] for key in selected_keys}


def global_pruning_amount(ratio_spec, target_total):
    if type(target_total) is not int or target_total <= 0:
        raise ValueError("Global pruning has no valid target weights")
    ratio = _fraction(ratio_spec["ratios"]["global"])
    if "global_prune_count" not in ratio_spec:
        return ratio
    count = _positive_count(ratio_spec["global_prune_count"])
    if count >= target_total:
        raise ValueError("Exact removal count must be less than the target weight count")
    if not math.isclose(ratio, count / target_total, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Reported global ratio does not match exact count / target count")
    return count


def validate_subset_identity(source_metadata, expected_loader_metadata):
    """Require recorded membership evidence; never backfill historical metadata."""
    errors = {}
    if not isinstance(source_metadata, dict) or not isinstance(expected_loader_metadata, dict):
        raise ValueError("Reduced-data identity records must be dictionaries")
    for label, record in (("recorded", source_metadata), ("expected", expected_loader_metadata)):
        for key in ("train_fraction", "val_fraction"):
            value = record.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 1:
                errors[f"{label}.{key}"] = "Invalid numeric fraction"
        for key in ("split_seed", "subset_seed", "full_train_samples", "selected_train_samples", "full_validation_samples", "selected_validation_samples"):
            value = record.get(key)
            if type(value) is not int or value < 0:
                errors[f"{label}.{key}"] = "Expected a nonnegative integer, not a boolean"
        for key in ("class_to_idx", "full_train_class_counts", "selected_train_class_counts", "full_validation_class_counts", "selected_validation_class_counts"):
            value = record.get(key)
            if not isinstance(value, dict) or not value or any(type(k) is not str or type(v) is not int or v < 0 for k, v in value.items()):
                errors[f"{label}.{key}"] = "Expected string keys and nonnegative integer values"
    for key in SUBSET_IDENTITY_KEYS:
        actual, expected = source_metadata.get(key), expected_loader_metadata.get(key)
        if actual is None or expected is None or type(actual) is not type(expected) or actual != expected:
            errors[key] = {"recorded": actual, "expected": expected}
    for key in ("dataset_fingerprint", "split_fingerprint", "selected_split_fingerprint"):
        if not isinstance(source_metadata.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", source_metadata[key]):
            errors[key] = "A recorded SHA-256 membership/data fingerprint is required"
    for key in ("training_status", "run_status"):
        if key in source_metadata and source_metadata[key] != "completed":
            errors[key] = "Source run is not completed"
    if errors:
        raise ValueError(f"Reduced-data predecessor identity mismatch: {errors}")
    return {key: source_metadata[key] for key in SUBSET_IDENTITY_KEYS}

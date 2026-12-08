"""Check the distributed files and reproduce the principal numerical summaries."""
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SEEDS = {1, 10, 11, 100, 110}


def require(test, message):
    if not test:
        raise ValueError(message)


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_hashes():
    entries = (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    seen = set()
    for entry in entries:
        digest, name = entry.split("  ", 1)
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and name not in seen, "Invalid manifest")
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
        seen.add(name)
    return len(seen)


def verify_splits():
    members = read("split_membership")
    actual = Counter()
    partitions = defaultdict(set)
    for r in members:
        dataset, split = r["dataset"], r["split"]
        digest = r["file_sha256"]
        require(re.fullmatch("[0-9a-f]{64}", digest), "Invalid file digest")
        actual[dataset, split, r["label_id"], r["class_name"]] += 1
        partitions[dataset, split].add(digest)
    report = {(r["dataset"], r["split"], r["label_id"], r["class_name"]): int(r["images"])
              for r in read("split_counts")}
    require(actual == report, "Per-class split counts differ")
    for dataset in {d for d, *_ in actual}:
        train, valid, test = (partitions[dataset, s] for s in ("train", "validation", "test"))
        require(train and valid and test and not (train & valid or train & test or valid & test),
                f"Overlapping or empty partitions in {dataset}")
    for dataset in ("brisc05", "brisc10", "brisc25", "brisc50"):
        require(partitions[dataset, "test"] == partitions["brisc100", "test"], dataset)
        for split in ("train", "validation"):
            require(partitions[dataset, split] <= partitions["brisc100", split], dataset)
    return len(members)


def verify_summary(seed_table, summary_table, keys, sd_suffix):
    groups = defaultdict(list)
    for r in read(seed_table):
        groups[tuple(r[k] for k in keys)].append(r)
    summary = read(summary_table)
    require(len(groups) == len(summary), f"Group counts differ in {summary_table}")
    for r in summary:
        group_id = tuple(r[k] for k in keys)
        group = groups.pop(group_id)
        require(len(group) == 5 and {int(s["seed"]) for s in group} == SEEDS, str(group_id))
        for metric in ("accuracy", "macro_f1"):
            scores = [100 * float(s[metric]) for s in group]
            for fn, suffix in ((mean, "mean_percent"), (stdev, sd_suffix)):
                require(abs(fn(scores) - float(r[metric + "_" + suffix])) < 0.0001, str(group_id))
    return len(summary)


def verify_pruning():
    rows = read("filter_pruning_seeds")
    require(len(rows) == 20, "Unexpected filter-pruning evaluation count")
    for pair in ("20/40", "50/70", "80/90", "95/98"):
        group = [r for r in rows if r["pair"] == pair]
        require({int(r["seed"]) for r in group} == SEEDS, pair)
        for r in group:
            for metric in ("accuracy", "macro_f1"):
                delta = float(r["filter_" + metric + "_pct"]) - float(r["unstructured_" + metric + "_pct"])
                require(abs(delta - float(r[metric + "_delta_pp"])) < 0.0001, pair)
    matrices = defaultdict(Counter)
    for r in read("brisc_confusion_counts"):
        matrices[r["phase"], int(r["seed"])][r["true_label"], r["predicted_label"]] = int(r["count"])
    require(set(matrices) == {(p, s) for p in ("trained", "retrained") for s in SEEDS}, "Missing matrix")
    for matrix in matrices.values():
        require(len(matrix) == 16 and sum(matrix.values()) == 894, "Invalid confusion matrix")


if __name__ == "__main__":
    files = verify_hashes()
    split_rows = verify_splits()
    recipes = verify_summary("brisc_recipe_seeds", "brisc_recipe_comparison",
                             ("model", "condition", "configuration_id"), "sample_sd_percent")
    transfers = verify_summary("transfer_seeds", "transfer_summary", ("dataset", "model"), "sd_percent")
    pbc = verify_summary("pbc_seeds", "pbc_summary", ("model", "state"), "sd_percent")
    verify_pruning()
    print(f"Verified {files} file checksums and {split_rows:,} split assignments.")
    print(f"Reproduced {recipes} BRISC, {transfers} follow-up, and {pbc} PBC summaries.")
    print("Verified the paired pruning differences and BRISC confusion-matrix totals.")

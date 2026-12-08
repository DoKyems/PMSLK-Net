"""Check the distributed files and reproduce the principal numerical summaries."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = {
    "data/splits": "split_membership split_counts erf_cohort",
    "configs": "brisc_recipe_settings",
    "results/brisc2025": ("brisc_main_model_specific brisc_supp_common brisc_recipe_seeds "
                         "brisc_recipe_comparison brisc_model_specific_contrasts "
                         "brisc_common_contrasts brisc_confusion_counts"),
    "results/ablations": ("common_experiments_seeds global_pruning_stem_excluded_seeds "
                         "global_pruning_masks filter_pruning_seeds dense_macs"),
    "results/follow_up": "transfer_seeds transfer_summary pbc_seeds pbc_summary",
    "results/erf": "erf_seeds",
}
TABLES = {name: f"{folder}/{name}.csv" for folder, names in FOLDERS.items() for name in names.split()}
OTHER_FILES = {
    "models/__init__.py", "data/__init__.py", "data/synthetic/__init__.py",
    "README.md", "training.zip", "docs/architecture.png", ".gitattributes", "requirements.txt", "configs/brisc_recipes.json",
    "docs/data_dictionary.md", "scripts/verify_release.py", "scripts/evaluate_brisc.py",
    "data/synthetic/config.py", "data/synthetic/synthetic_data.py", "results/erf/erf_figure_mean_maps.npz",
    "models/filter_pruning.py", "models/weight_pruning.py", "models/pmslk_model.py",
}
OTHER_FILES.update({
    "docs/figures/Figure_1.pdf",
    "docs/figures/Figure_2.pdf",
    "docs/figures/Figure_2.png",
    "docs/figures/Figure_3.pdf",
    "docs/figures/Figure_3.png",
    "docs/figures/Figure_4.pdf",
    "docs/figures/Figure_4.png",
    "docs/figures/Figure_5.pdf",
    "docs/figures/Figure_5.png",
})
SEEDS = {1, 10, 11, 100, 110}


def require(test, message):
    if not test:
        raise ValueError(message)


def read(name):
    with (ROOT / TABLES[name]).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_hashes():
    entries = (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    seen = set()
    expected = set(TABLES.values()) | OTHER_FILES
    for entry in entries:
        digest, name = entry.split("  ", 1)
        require(name in expected and name not in seen and re.fullmatch("[a-f0-9]{64}", digest),
                f"Invalid manifest entry: {name!r}")
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
        seen.add(name)
    require(seen == expected, f"Missing manifest entries: {sorted(expected - seen)}")
    import zipfile
    with zipfile.ZipFile(ROOT / 'training.zip') as source:
        for name in source.namelist():
            if not name.startswith('training/') or '..' in Path(name).parts:
                raise ValueError('Invalid training archive path')
            require((ROOT / name).is_file() and hashlib.sha256(source.read(name)).digest() == hashlib.sha256((ROOT / name).read_bytes()).digest(), name)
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
        require(digest not in partitions[dataset, split], f"Repeated image in {dataset}/{split}")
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


def verify_rankings():
    recipes = read("brisc_recipe_comparison")
    key = lambda r: (r["model"], r["condition"], r["configuration_id"])
    lookup = {key(r): r for r in recipes}
    settings = json.loads((ROOT / "configs/brisc_recipes.json").read_text(encoding="utf-8"))
    for source in (settings["brisc_candidates"], read("brisc_recipe_settings")):
        require(len(source) == 46 and {key(r) for r in source} == set(lookup), "Recipe coverage")
    dense = [r for r in read("common_experiments_seeds") if r["scope"] == "main_sweep"
             and r["phase"] == "trained" and r["ratio"] == "dense"]
    require(len(dense) == 5 and {int(r["seed"]) for r in dense} == SEEDS, "Dense seed group")
    for table in ("brisc_main_model_specific", "brisc_supp_common"):
        ranked = read(table)
        required_models = {r["model"] for r in recipes} | {"PMSLK-Net before pruning"}
        require(len(ranked) == 16 and {r["model"] for r in ranked} == required_models, table)
        accuracies = [float(r["accuracy_mean_percent"]) for r in ranked]
        require(accuracies == sorted(accuracies, reverse=True), f"Order in {table}")
        for row in ranked:
            require(int(row["n"]) == 5, table)
            if row["model"] == "PMSLK-Net before pruning":
                reference = {f"{m}_{label}_percent": fn([100 * float(s[m]) for s in dense])
                             for m in ("accuracy", "macro_f1")
                             for label, fn in (("mean", mean), ("sample_sd", stdev))}
            else:
                reference = lookup[key(row)]
                if table == "brisc_main_model_specific":
                    best = max(float(r["accuracy_mean_percent"]) for r in recipes if r["model"] == row["model"])
                    require(abs(float(reference["accuracy_mean_percent"]) - best) < 1e-6, row["model"])
                elif row["model"] == "PMSLK-Net 50/70":
                    require(row["configuration_id"] == "original_adamw_lr1e3_50_70", table)
                else:
                    require(row["condition"] == "original_common", table)
            for metric in ("accuracy", "macro_f1"):
                for stat in ("mean", "sample_sd"):
                    field = f"{metric}_{stat}_percent"
                    require(abs(float(reference[field]) - float(row[field])) < 1e-5, f"{table}: {row['model']}")


def verify_pruning():
    rows = read("filter_pruning_seeds")
    require(len(rows) == 20, "Unexpected filter-pruning evaluation count")
    for pair in ("20/40", "50/70", "80/90", "95/98"):
        group = [r for r in rows if r["pair"] == pair]
        require({int(r["seed"]) for r in group} == SEEDS, pair)
        for r in group:
            require(0 < int(r["filter_macs"]) < int(r["unstructured_dense_macs"]) == 61072221696, pair)
            for metric in ("accuracy", "macro_f1"):
                delta = float(r["filter_" + metric + "_pct"]) - float(r["unstructured_" + metric + "_pct"])
                require(abs(delta - float(r[metric + "_delta_pp"])) < 0.0001, pair)
    matrices = defaultdict(Counter)
    for r in read("brisc_confusion_counts"):
        matrices[r["phase"], int(r["seed"])][r["true_label"], r["predicted_label"]] = int(r["count"])
    require(set(matrices) == {(p, s) for p in ("trained", "retrained") for s in SEEDS}, "Missing matrix")
    dense_and_pruned = {(r["phase"], int(r["seed"])): r for r in read("common_experiments_seeds")
                        if r["scope"] == "main_sweep" and r["ratio"] in ("dense", "50/70")}
    for case, matrix in matrices.items():
        require(len(matrix) == 16 and sum(matrix.values()) == 894, "Invalid confusion matrix")
        labels = {i for i, _ in matrix}
        correct = sum(matrix[i,i] for i in labels)
        macro = mean(2 * matrix[i,i] / (sum(matrix[i,j] + matrix[j,i] for j in labels)) for i in labels)
        r = dense_and_pruned[case]
        require(abs(correct / 894 - float(r["accuracy"])) < 1e-6 and
                abs(macro - float(r["macro_f1"])) < 1e-6, f"Confusion-derived metrics: {case}")


if __name__ == "__main__":
    files = verify_hashes()
    split_rows = verify_splits()
    recipes = verify_summary("brisc_recipe_seeds", "brisc_recipe_comparison",
                             ("model", "condition", "configuration_id"), "sample_sd_percent")
    transfers = verify_summary("transfer_seeds", "transfer_summary", ("dataset", "model"), "sd_percent")
    pbc = verify_summary("pbc_seeds", "pbc_summary", ("model", "state"), "sd_percent")
    verify_rankings()
    verify_pruning()
    print(f"Verified {files} file checksums and {split_rows:,} split assignments.")
    print(f"Reproduced {recipes} BRISC, {transfers} follow-up, and {pbc} PBC summaries.")
    print("Verified both 16-row BRISC tables, pruning differences, MAC ordering and confusion-derived metrics.")

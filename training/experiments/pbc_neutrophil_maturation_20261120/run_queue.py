"""Train the five-stage Barcelona PBC experiment using the fixed PMRAM recipes."""
import argparse
import csv
import gc
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from prepare import CLASSES, DATA, DATASET, PMRAM, PROJECT, ROLES, ROOT, TRANSFER, sha, write_csv, write_json

IMAGES = DATA / DATASET
OUT = ROOT / "outputs"
NAME = "MSLKNet"
STATES = ("trained", "pruned", "retrained")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def ready_plan():
    plan = read(ROOT / "plan.json")
    transfer = read(TRANSFER)
    for file, expected in {**plan["reference_hashes"], **transfer["source_hashes"]}.items():
        require(sha(PROJECT / file) == expected, file)
    for file in ("common.py", "run.py"):
        require(sha(TRANSFER.parent / file) == transfer["scripts"][file], file)
    for record in read(PMRAM.parents[1] / "configs/source_copy_manifest.json"):
        require(sha(PMRAM.parents[1] / record["relative_path"]) == record["sha256"], record["relative_path"])
    inventory = records(IMAGES / "inventory.csv")
    require(len(inventory) == len({r["pixel_sha256"] for r in inventory}), "Exact pixel overlap")
    for role in ROLES:
        manifest = IMAGES / (role + ".csv")
        require(sha(manifest) == plan["datasets"][DATASET][role+"_sha256"], manifest)
        rows = records(manifest)
        expected = [{k: r[k] for k in ("relative_path", "label", "file_sha256")} for r in inventory if r["role"] == role]
        require(rows == expected, role)
        actual = {p.resolve() for p in (IMAGES / "images" / role).rglob("*") if p.is_file()}
        require(actual == {(PROJECT / r["relative_path"]).resolve() for r in rows}, role)
        for r in rows:
            require(sha(PROJECT / r["relative_path"]) == r["file_sha256"], r["relative_path"])
    return plan


def baseline_adapter():
    sys.path.insert(0, str(TRANSFER.parent))
    import run as baseline
    import baseline_jobs
    baseline.R, baseline.OUT = ROOT, OUT
    baseline.start_model = baseline_jobs.start_model
    return baseline


def pmram_adapter(plan):
    # Import the frozen PMRAM package in its own Python process.
    sys.path.insert(0, str(PMRAM.parents[1]))
    import pipeline
    from tools import train, prune, retrain
    from utils import checkpointing
    from utils.runtime import require_validated_runtime

    require_validated_runtime()
    checkpointing.PROJECT_ROOT = ROOT
    pipeline.ROOT = ROOT
    folder = OUT / "pmslk"
    original = plan["pmslk"]["training"]
    config = SimpleNamespace(**original, class_names=tuple(CLASSES.values()), split_seed=plan["split_seed"],
        PROJECT_ROOT=str(ROOT), dataset_name=DATASET, dataset_fingerprint=plan["inventory_sha256"],
        dataset_content_manifest=str(IMAGES / "inventory.csv"), output_root=str(folder),
        train_dir=str(IMAGES / "images/train"), val_dir=str(IMAGES / "images/validation"),
        test_dir=str(IMAGES / "images/test"), trained_model_dir=lambda _: str(folder / "trained"),
        pruned_model_dir=lambda _: str(folder / "pruned"), retrained_model_dir=lambda _: str(folder / "retrained"))
    train.config = prune.config = retrain.main_config = config
    retrain.config = SimpleNamespace(**{**vars(config), "learning_rate": plan["pmslk"]["retraining_learning_rate"]})
    return pipeline, train, prune, retrain, config


def pmslk_test(model, config, seed, state, checkpoint, plan):
    import torch
    from sklearn.metrics import confusion_matrix, f1_score
    from torchvision import datasets, transforms

    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    ds = datasets.ImageFolder(config.test_dir, transform=transform)
    expected = records(IMAGES / "test.csv")
    by_sample = {sample: i for i, sample in enumerate(ds.samples)}
    ordered = [(str(PROJECT / r["relative_path"]), int(r["label"])) for r in expected]
    require(len(ordered) == len(by_sample) == len(ds) and set(ordered) == set(by_sample), "Test membership")
    test_subset = torch.utils.data.Subset(ds, [by_sample[sample] for sample in ordered])
    loader = torch.utils.data.DataLoader(test_subset, batch_size=config.batch_size)
    model.cuda().eval()
    answers = []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.cuda())
            require(logits.dtype == torch.float32 and torch.isfinite(logits).all(), "Invalid test logits")
            require(logits.shape == (len(labels), len(CLASSES)), "Wrong output head")
            probabilities = logits.softmax(dim=1).cpu().tolist()
            for label, pred, probs in zip(labels.tolist(), logits.argmax(1).tolist(), probabilities, strict=True):
                answers.append(dict(relative_path=expected[len(answers)]["relative_path"], label=label,
                    prediction=pred, **{f"p{i}": p for i, p in enumerate(probs)}))
    out = OUT / "pmslk" / "evaluations" / state / f"seed_{seed}"
    write_csv(out / "predictions.csv", answers)
    y = [r["label"] for r in answers]
    pred = [r["prediction"] for r in answers]
    metrics = dict(model=NAME, seed=seed, state=state, n=len(y),
        accuracy=sum(a == b for a, b in zip(y, pred)) / len(y),
        macro_f1=f1_score(y, pred, average="macro", labels=range(len(CLASSES))),
        confusion_matrix=confusion_matrix(y, pred, labels=range(len(CLASSES))).tolist(),
        plan_sha256=sha(ROOT / "plan.json"), checkpoint_sha256=sha(checkpoint),
        test_sha256=plan["datasets"][DATASET]["test_sha256"], predictions_sha256=sha(out / "predictions.csv"))
    write_json(out / "metrics.json", metrics)


def pmslk_stage(plan, stage):
    import torch
    pipeline, train, prune, retrain, config = pmram_adapter(plan)
    require(torch.cuda.is_available(), "CUDA unavailable")
    reference = train.create_model(NAME, len(CLASSES))
    require(reference.architecture_variant == plan["pmslk_variant"] and
        sum(p.numel() for p in reference.parameters()) == plan["pmslk_parameters"], "Architecture mismatch")
    del reference
    if stage == "evaluate":
        require(read(OUT / "training_verified.json")["plan_sha256"] == sha(ROOT / "plan.json"), "Test gate")
    for seed in plan["seeds"]:
        tl, vl, selected = train.get_loaders(loader_seed=seed, return_metadata=True)
        for role, loader in (("train", tl), ("validation", vl)):
            expected = {(str(PROJECT / r["relative_path"]), int(r["label"])) for r in records(IMAGES / f"{role}.csv")}
            ds = loader.dataset
            require({ds.dataset.samples[int(i)] for i in ds.indices} == expected, role)
        parent_hash = None
        for state in STATES:
            checkpoint, metadata = pipeline.checkpoint_paths(NAME, seed, state, config)
            if stage == "fit" and not metadata.exists():
                if state == "trained":
                    train.run_training(NAME, seed, save_dir=config.trained_model_dir(NAME), run_label=DATASET)
                elif state == "pruned":
                    prune.prune_model(.5, .7, seed, NAME)
                else:
                    retrain.run_retrain(.5, .7, seed, NAME)
            checkpoint, record = pipeline.validate_checkpoint(NAME, seed, state, config, selected)
            model = train.create_model(NAME, len(CLASSES))
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            if state != "trained":
                key = "source_checkpoint_sha256" if state == "pruned" else "source_pruned_checkpoint_sha256"
                require(record[key] == parent_hash, metadata)
                from verify_masks import check_sparse
                check_sparse(model, seed, config)
            parent_hash = record["output_checkpoint_sha256"]
            if stage == "evaluate":
                pmslk_test(model, config, seed, state, checkpoint, plan)
            del model
            gc.collect()
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-sources", action="store_true")
    parser.add_argument("--check-pmslk", action="store_true")
    parser.add_argument("--pmslk", choices=["fit", "evaluate"])
    args = parser.parse_args()
    if args.check_sources:
        ready_plan()
        print("PMRAM references, data and training sources verified.")
        return
    plan = ready_plan()
    if args.check_pmslk:
        import torch
        _, train, prune, retrain, config = pmram_adapter(plan)
        assert config.num_classes == len(CLASSES)
        for model in [train.create_model(NAME, len(CLASSES)), prune.build_model(len(CLASSES)), retrain.build_model(len(CLASSES))]:
            assert model.architecture_variant == plan["pmslk_variant"] and sum(p.numel() for p in model.parameters()) == plan["pmslk_parameters"]
            model.cuda().eval()
            with torch.inference_mode():
                scores = model(torch.zeros(2,3,224,224,device="cuda"))
                assert scores.shape == (2,len(CLASSES)) and torch.isfinite(scores).all()
            model.cpu()
        train_loader, val_loader, _ = train.get_loaders(loader_seed=1,return_metadata=True)
        assert train_loader.dataset.dataset.classes == val_loader.dataset.dataset.classes == list(CLASSES)
        print("Canonical PMSLK-Net with five outputs passed preflight.")
        return
    if args.pmslk:
        pmslk_stage(plan, args.pmslk)
        return
    base = baseline_adapter()
    import torch
    require(torch.cuda.is_available(), "CUDA unavailable")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--pmslk"]
    with base.lock():
        require(base.chosen() == plan["names"], "BRISC top three or recipe mismatch")
        base.cnn.verify_optimizer_implementation()
        for job in plan["jobs"]:
            if not base.completed(plan, job):
                base.train_one(plan, job)
            gc.collect()
            torch.cuda.empty_cache()
        subprocess.run(command + ["fit"], check=True)
        for job in plan["jobs"]:
            require(base.completed(plan, job), job)
        write_json(OUT / "training_verified.json", {"plan_sha256": sha(ROOT / "plan.json"), "completed_fits": 25})
        from baseline_jobs import validate_test
        metrics = [validate_test(base, plan, job) for job in plan["jobs"]]
        subprocess.run(command + ["evaluate"], check=True)
        for s in STATES:
            for seed in plan["seeds"]:
                metrics.append(read(OUT / "pmslk/evaluations" / s / f"seed_{seed}/metrics.json"))
        summary = []
        groups = {}
        for result in metrics:
            groups.setdefault((result["model"], result.get("state", "trained")), []).append(result)
        for (model, state), group in groups.items():
            require(sorted(r["seed"] for r in group) == sorted(plan["seeds"]), model)
            row = dict(model=model, state=state, seeds=len(group))
            for metric in ("accuracy", "macro_f1"):
                values = [100 * r[metric] for r in group]
                row[metric + "_mean_percent"] = statistics.mean(values)
                row[metric + "_sd_percent"] = statistics.stdev(values)
            summary.append(row)
        write_csv(OUT / "summary.csv", summary)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    main()

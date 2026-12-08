"""Train and evaluate one of the three prespecified additional filter-pruning pairs."""
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

import torch
from sklearn.metrics import f1_score

from filters import WIDTHS, removal_counts, compact, rank_filters, verify_compaction

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from experiments.global_pruning_no_stem_20261031 import run as original
from snapshot.utils.amp import autocast_context, backward_and_step, make_grad_scaler
from utils.checkpointing import atomic_json_dump, atomic_torch_save

s = original.s
DEV = torch.device("cuda")
SEEDS = original.SEEDS


def configure(key):
    global KEY, PAIR, REMOVED, CONTROL, OUT
    plan = s.read(HERE / "plan.json")
    if key not in plan["new_pairs"]:
        raise ValueError(f"Unscheduled pair {key}")
    KEY = key
    PAIR = tuple(map(int, key.split("_")))
    REMOVED = removal_counts(PAIR)
    CONTROL = PROJECT / plan["unstructured_evaluations"][key]
    OUT = HERE / "outputs" / key


def write(path, value):
    assert path.resolve().is_relative_to(OUT)
    atomic_json_dump(value, path)


def pin(path, value):
    if path.exists():
        if s.read(path) != value:
            raise ValueError(f"Identity changed: {path}")
    else:
        write(path, value)


def parent_controls(source, contract):
    seed = source["seed"]
    root = Path(source["dense_checkpoint_path"]).parents[2]
    pruned = s.read(root / "pruned" / (KEY+"%") / f"pruned_model_seed{seed}.pt.metadata.json")
    retrained = root / "retrained" / (KEY+"%") / f"seed_{seed}" / "retraining_metadata.json"
    meta = s.read(retrained)
    assert pruned["source_checkpoint_sha256"] == source["dense_checkpoint_sha256"]
    assert meta["source_pruned_checkpoint_sha256"] == pruned["output_checkpoint_sha256"]
    assert meta["source_pruning_mask_sha256"] == pruned["pruning_mask_sha256"]
    assert meta["seed"] == pruned["seed"] == seed
    if "run_status" in meta:
        assert meta["run_status"] == "completed"
    else:
        assert meta["submission_import"]["checkpoint_tensors_modified"] is False
    assert meta["best_epoch"] > 0 and meta["successful_optimizer_steps"] > 0
    for record in (pruned, meta):
        assert record["dataset_fingerprint"] == contract["dataset_fingerprint"]
        assert record["runtime_fingerprint"] == source["runtime_fingerprint"]
        assert record["architecture_variant"] == original.ARCHITECTURE
        assert (record["ratio_9x9"], record["ratio_15x15"]) == tuple(v/100 for v in PAIR)
        assert record["excluded_pruning_prefixes"] == ["stem."]
    assert (meta["selected_train_samples"], meta["selected_validation_samples"],
            meta["loader_seed"], meta["learning_rate"], meta["weight_decay"],
            meta["batch_size"]) == (3969, 993, seed, 1e-4, 0, 64)
    for path, key in ((PROJECT / pruned["output_checkpoint"], pruned["output_checkpoint_sha256"]),
                      (Path(pruned["pruning_mask"]), pruned["pruning_mask_sha256"]),
                      (PROJECT / meta["output_checkpoint"], meta["output_checkpoint_sha256"])):
        assert path.resolve().is_relative_to(PROJECT) and s.sha(path) == key
    return dict(unstructured_retained=int(pruned["full_total"])-int(pruned["mask_pruned"]),
                retrained_checkpoint_sha256=meta["output_checkpoint_sha256"],
                retraining_metadata_sha256=s.sha(retrained), mask_sha256=pruned["pruning_mask_sha256"],
                pruned_checkpoint_sha256=pruned["output_checkpoint_sha256"])


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def fresh_compact(record):
    return compact(original.model(), record["channels"], REMOVED)


def prepare(source, samples, contract, experiment_sha):
    seed = source["seed"]
    directory = OUT / f"seed_{seed}"
    directory.mkdir(exist_ok=True)
    path = directory / "pruned.pt"
    info = directory / "pruning.json"
    parent = source["dense_checkpoint_sha256"]
    if info.exists():
        record = s.read(info)
        assert record["parent_sha256"] == parent and record["experiment_sha256"] == experiment_sha
        assert record["seed"] == seed and s.sha(path) == record["pruned_sha256"]
        return record
    s.set_seed(seed)
    dense = original.model()
    dense.load_state_dict(load_pt(source["dense_checkpoint_path"]))
    s.check_state(dense)
    channels = rank_filters(dense, REMOVED)
    model = compact(dense, channels, REMOVED)
    validation = [next(r for r in samples if r["role"] == "validation" and int(r["label"]) == k)
                  for k in range(4)]
    images, _ = next(iter(s.make_loader(validation, contract, 4, seed, False)))
    checks = verify_compaction(dense.to(DEV), model.to(DEV), channels, images.to(DEV))
    atomic_torch_save(model.cpu().state_dict(), path)
    record = dict(seed=seed, parent_sha256=parent, experiment_sha256=experiment_sha,
                  pruned_sha256=s.sha(path), channels=channels, checks=checks,
                  checked_validation_images=[r["relative_path"] for r in validation])
    write(info, record)
    print(f"Prepared seed {seed}: {checks}", flush=True)
    return record


def update(model, x, y, opt, scaler):
    opt.zero_grad(set_to_none=True)
    with autocast_context(DEV, True):
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
    s.require_finite(logits, "train logits")
    s.require_finite(loss, "train loss")
    step = backward_and_step(loss, opt, scaler)
    return step.succeeded, loss.item(), int((logits.detach().argmax(1) == y).sum())


def preflight(record, spec, training, validation, contract):
    evidence = OUT / "preflight.json"
    if evidence.exists():
        previous = s.read(evidence)
        assert previous["pruned_sha256"] == record["pruned_sha256"]
        assert previous["experiment_sha256"] == record["experiment_sha256"]
        assert previous["successful_batch_sizes"] == [64, 1]
        return
    seed = record["seed"]
    s.set_seed(seed)
    model = fresh_compact(record)
    model.load_state_dict(load_pt(OUT / f"seed_{seed}" / "pruned.pt"))
    model.to(DEV).train()
    opt = s.build_optimizer(model, spec, spec["lr"])
    scaler = make_grad_scaler(DEV, True, 128)
    batch = spec["batch_size"]
    partial = len(training) % batch
    assert partial == 1
    sizes = []
    torch.cuda.reset_peak_memory_stats()
    for rows in (training[:batch], training[-partial:]):
        x, y = next(iter(s.make_loader(rows, contract, len(rows), seed, False)))
        old = model.stem[0].weight.detach().clone()
        for _ in range(32):
            success, _, _ = update(model, x.to(DEV), y.to(DEV), opt, scaler)
            if success:
                break
        else:
            raise FloatingPointError("No preflight optimizer update")
        assert not torch.equal(model.stem[0].weight, old)
        s.check_state(model, opt)
        sizes.append(len(y))
    val = s.evaluate_loader(model, s.make_loader(validation[:batch], contract, batch, seed, False), DEV)
    write(evidence, dict(seed=seed, successful_batch_sizes=sizes, fp32_validation_loss=val["loss"],
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                         pruned_sha256=record["pruned_sha256"], experiment_sha256=record["experiment_sha256"]))


def train(record, spec, training, validation, contract, queue):
    seed = record["seed"]
    directory = OUT / f"seed_{seed}"
    completed = directory / "completed.json"
    if completed.exists():
        saved = s.read(completed)
        assert saved["seed"] == seed and saved["pruned_sha256"] == record["pruned_sha256"]
        assert saved["experiment_sha256"] == record["experiment_sha256"]
        assert s.sha(directory / saved["checkpoint"]) == saved["checkpoint_sha256"]
        assert s.sha(directory / saved["history"]) == saved["history_sha256"]
        return saved
    attempt = directory / f"fit_{time.time_ns()}"
    attempt.mkdir()
    s.set_seed(seed)
    model = fresh_compact(record)
    model.load_state_dict(load_pt(directory / "pruned.pt"))
    model.to(DEV)
    opt = s.build_optimizer(model, spec, spec["lr"])
    scaler = make_grad_scaler(DEV, True, 128)
    stopper = s.make_stopper(spec)
    batch = spec["batch_size"]
    loader = s.make_loader(training, contract, batch, seed, True)
    val_loader = s.make_loader(validation, contract, batch, seed, False)
    history = attempt / "history.csv"
    best_file = attempt / "best.pt"
    best_loss, best_epoch = math.inf, 0
    steps = skipped = 0
    queue.update(state="retraining", seed=seed, epoch_completed=0, optimizer_steps=0,
                 attempt=attempt.name, started_fit_unix=time.time())
    write(OUT / "status.json", queue)
    with history.open("x", newline="", encoding="utf-8") as stream:
        columns = ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
                   "optimizer_steps", "overflow_skips", "scaler", "elapsed_seconds"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        stream.flush()
        for epoch in range(1, spec["epochs"] + 1):
            start = time.monotonic()
            model.train()
            n = correct = 0
            total_loss = 0.
            previous_steps = steps
            for batch_index, (x, y) in enumerate(loader, 1):
                success, loss, hits = update(model, x.to(DEV), y.to(DEV), opt, scaler)
                steps += int(success)
                skipped += int(not success)
                n += len(y)
                total_loss += loss * len(y)
                correct += hits
                if (steps == 1 and success) or batch_index % 16 == 0:
                    queue.update(current_epoch=epoch, batch=batch_index, optimizer_steps=steps,
                                 overflow_skips=skipped, updated_unix=time.time())
                    write(OUT / "status.json", queue)
            if steps == previous_steps or n != len(training):
                raise RuntimeError("Incomplete training epoch")
            s.check_state(model, opt)
            val = s.evaluate_loader(model, val_loader, DEV)
            assert len(val["labels"]) == len(validation)
            row = dict(epoch=epoch, train_loss=total_loss/n, train_accuracy=correct/n,
                       val_loss=val["loss"], val_accuracy=val["accuracy"], optimizer_steps=steps,
                       overflow_skips=skipped, scaler=scaler.get_scale(), elapsed_seconds=time.monotonic()-start)
            if not all(math.isfinite(v) for v in row.values()):
                raise FloatingPointError("Nonfinite epoch metrics")
            if val["loss"] < best_loss:
                best_loss, best_epoch = val["loss"], epoch
                atomic_torch_save(model.state_dict(), best_file)
            writer.writerow(row)
            stream.flush()
            stopped = stopper.update(val)
            queue.update(epoch_completed=epoch, current_epoch=epoch, batch=len(loader), optimizer_steps=steps,
                         overflow_skips=skipped, best_epoch=best_epoch, best_val_loss=best_loss,
                         updated_unix=time.time(), last_epoch=row)
            write(OUT / "status.json", queue)
            print(f"seed {seed} epoch {epoch} val CE {val['loss']:.6f} updates {steps}", flush=True)
            if stopped:
                break
    saved = dict(seed=seed, pruned_sha256=record["pruned_sha256"], experiment_sha256=record["experiment_sha256"],
                 epochs=epoch, best_epoch=best_epoch, best_val_loss=best_loss, successful_optimizer_steps=steps,
                 stop_reason="early_stopping" if stopped else "max_epochs", checkpoint=str(best_file.relative_to(directory)),
                 checkpoint_sha256=s.sha(best_file), history=str(history.relative_to(directory)), history_sha256=s.sha(history))
    write(completed, saved)
    return saved


def verify_test_manifest(test):
    artifacts = s.read(CONTROL / "artifact_sha256.json")
    assert s.sha(CONTROL / "test_manifest.csv") == artifacts["test_manifest.csv"]
    with (CONTROL / "test_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        old_images = [(r["image"], int(r["target"]), r["sha256"]) for r in csv.DictReader(stream)]
    assert [(r["relative_path"].removeprefix("test/"), int(r["label"]), r["file_sha256"]) for r in test] == old_images


def control_result(seed, identity, contract):
    artifacts = s.read(CONTROL / "artifact_sha256.json")
    prefix = "" if KEY == "20_40" else "retrained_"
    name = f"predictions/{prefix}{KEY}_seed{seed}.metrics.json"
    assert s.sha(CONTROL / name) == artifacts[name]
    control = s.read(CONTROL / name)
    assert control["Seed"] == seed and control["Ratio"] == KEY.replace("_", "/")
    assert control["NumImages"] == contract["counts"]["test"]
    assert control["CheckpointSHA256"] == identity["retrained_checkpoint_sha256"]
    assert control["TrainingMetadataSHA256"] == identity["retraining_metadata_sha256"]
    if "DatasetFingerprint" in control:
        assert control["DatasetFingerprint"] == contract["dataset_fingerprint"]
        assert control["TestManifestSHA256"] == s.sha(CONTROL / "test_manifest.csv")
    assert s.sha(PROJECT / control["PredictionFile"]) == control["PredictionSHA256"]
    return control


def evaluate(records, fits, controls, contract):
    assert list(fits) == list(records) == SEEDS
    pin(OUT / "test_gate.json", {str(seed): fits[seed] for seed in SEEDS})
    test = s.rows("test.csv")
    verify_test_manifest(test)
    summary = []
    for seed in SEEDS:
        directory = OUT / f"seed_{seed}"
        control = control_result(seed, controls[str(seed)], contract)
        model = fresh_compact(records[seed]).to(DEV)
        scores = {}
        for stage, filename, digest in (("pruned", "pruned.pt", records[seed]["pruned_sha256"]),
                                        ("retrained", fits[seed]["checkpoint"], fits[seed]["checkpoint_sha256"])):
            assert s.sha(directory / filename) == digest
            model.load_state_dict(load_pt(directory / filename))
            test_result = s.evaluate_loader(model, s.make_loader(test, contract, 64, seed, False), DEV)
            assert test_result["labels"] == [int(r["label"]) for r in test]
            macro = float(f1_score(test_result["labels"], test_result["predictions"], labels=[0,1,2,3], average="macro"))
            scores[stage] = dict(accuracy=test_result["accuracy"], macro_f1=macro, cross_entropy=test_result["loss"])
            write(directory / f"test_{stage}.json", dict(seed=seed, stage=stage, checkpoint_sha256=digest,
                  test_manifest_sha256=s.sha(original.ROOT / "data/test.csv"), **test_result, macro_f1=macro))
        summary.append(dict(seed=seed, pruned=scores["pruned"], retrained=scores["retrained"],
                            unstructured_accuracy=control["Accuracy"], unstructured_macro_f1=control["MacroF1"],
                            accuracy_delta_pp=100*(scores["retrained"]["accuracy"]-control["Accuracy"]),
                            macro_f1_delta_pp=100*(scores["retrained"]["macro_f1"]-control["MacroF1"])))
    aggregated = {}
    for stage in ("pruned", "retrained"):
        aggregated[stage] = {}
        for metric in ("accuracy", "macro_f1"):
            values = [100*r[stage][metric] for r in summary]
            aggregated[stage][metric] = dict(mean_percent=statistics.mean(values), sample_sd_pp=statistics.stdev(values))
    write(OUT / "test_summary.json", dict(seeds=summary, aggregate=aggregated))


def run(queue):
    write(OUT / "status.json", queue)
    assert torch.cuda.is_available(), "CUDA is required for the matched retraining protocol"
    torch.set_num_threads(4)
    seal = original.ROOT / "provenance/seal.json"
    assert s.sha(seal) == "f689dce3a9ca713f48b24574200e7dab955b812043306bcb225dcb990997aa50"
    config, contract = original.verify_integrity(check_images=True, include_test=True)
    parents = original.control_record()["runs"]
    spec = dict(config["retraining"])
    spec.pop("adaptations")  # The historical prose describes a scalar mask. This model is physically narrower.
    controls = {str(r["seed"]): parent_controls(r, contract) for r in parents}
    experiment = dict(name=HERE.name, pair=KEY, seeds=SEEDS, dense_architecture=original.ARCHITECTURE,
                      plan_sha256=s.sha(HERE / "plan.json"), original_widths=list(WIDTHS),
                      actual_removal_percent={str(k):[100*n/w for n,w in zip(v,WIDTHS)] for k,v in REMOVED.items()},
                      device=torch.cuda.get_device_name(DEV), dataset=contract, retraining=spec,
                      amp_init_scale=128, fp32_evaluation=True, dense_parents=parents,
                      controls=controls, removed_filters={str(k): list(v) for k,v in REMOVED.items()},
                      ranking="Within each stage and kernel, sum absolute FP32 weights in FP64 per output filter; stable ascending original index for ties.",
                      surgery="Remove whole filters, corresponding BatchNorm channels and following fusion input columns; fixed compact dimensions during retraining.",
                      selection="First minimum raw validation CE per seed; evaluate pruned and retrained test results after all five fits.",
                      dependency_seal_sha256=s.sha(seal), runner_sha256=s.sha(__file__),
                      surgery_sha256=s.sha(HERE / "filters.py"), experiment_source=str(HERE.relative_to(PROJECT)),
                      tf32_cudnn=torch.backends.cudnn.allow_tf32, tf32_matmul=torch.backends.cuda.matmul.allow_tf32)
    pin(OUT / "experiment.json", experiment)
    identity = s.digest(experiment)
    dev_rows = s.rows("development.csv")
    training = [r for r in dev_rows if r["role"] == "train"]
    validation = [r for r in dev_rows if r["role"] == "validation"]
    records = {r["seed"]: prepare(r, dev_rows, contract, identity) for r in parents}
    preflight(records[SEEDS[0]], spec, training, validation, contract)
    fits = {}
    for seed in SEEDS:
        fits[seed] = train(records[seed], spec, training, validation, contract, queue)
        queue["completed_seeds"] = list(fits)
        write(OUT / "status.json", queue)
    queue.update(state="test_evaluation", updated_unix=time.time())
    write(OUT / "status.json", queue)
    evaluate(records, fits, controls, contract)
    queue.update(state="completed", finished_unix=time.time())
    write(OUT / "status.json", queue)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--execute":
        raise SystemExit("Pass --execute and a scheduled ratio key")
    configure(sys.argv[2])
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / "run.lock"
    with lock.open("x", encoding="utf-8") as owner:
        json.dump(dict(pid=os.getpid(), script=__file__, started_unix=time.time()), owner)
    queue = dict(state="preflight", pair=KEY, pid=os.getpid(), all_seeds=SEEDS, completed_seeds=[], started_unix=time.time())
    try:
        run(queue)
    except BaseException as exc:
        queue.update(state="failed", error=repr(exc), traceback=traceback.format_exc(), updated_unix=time.time())
        write(OUT / "status.json", queue)
        raise
    finally:
        if s.read(lock)["pid"] == os.getpid():
            lock.unlink()

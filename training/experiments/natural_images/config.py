import hashlib
import os
from pathlib import Path


EXPERIMENT_ROOT = os.path.dirname(os.path.abspath(__file__))
REPOSITORY_ROOT = os.path.dirname(os.path.dirname(EXPERIMENT_ROOT))
DATA_ROOT = os.path.join(REPOSITORY_ROOT, "data", "natural_images")
OUTPUT_ROOT = str(Path(os.environ.get(
    "MSLKNET_NATURAL_OUTPUT_ROOT",
    os.path.join(REPOSITORY_ROOT, "outputs", "natural_images"),
)).resolve())
if not Path(OUTPUT_ROOT).is_relative_to(Path(REPOSITORY_ROOT).resolve()):
    raise ValueError("Natural-image outputs must stay inside MSLKFINAL")
raw_imagenette_dir = os.path.join(DATA_ROOT, "raw", "imagenette2")
raw_imagewoof_dir = os.path.join(DATA_ROOT, "raw", "imagewoof2")
checkpoints_root = OUTPUT_ROOT
results_root = os.path.join(OUTPUT_ROOT, "results")

DATASET_CONFIGS = {
    "imagenette2_4class": {
        "display_name": "Imagenette2 4-class",
        "raw_dir": raw_imagenette_dir,
        "processed_dir": os.path.join(DATA_ROOT, "processed", "imagenette2_4class"),
        "seed": 42,
        "selected_classes": {
            "n01440764": "tench",
            "n03028079": "church",
            "n03417042": "garbagetruck",
            "n03445777": "golfball",
        },
        "display_names": {
            "tench": "tench",
            "church": "church",
            "garbagetruck": "garbage truck",
            "golfball": "golf ball",
        },
    },
    "imagewoof2_4class": {
        "display_name": "Imagewoof2 4-class",
        "raw_dir": raw_imagewoof_dir,
        "processed_dir": os.path.join(DATA_ROOT, "processed", "imagewoof2_4class"),
        "seed": 42,
        "selected_classes": {
            "n02088364": "beagle",
            "n02099601": "goldenretriever",
            "n02105641": "oldenglishsheepdog",
            "n02111889": "samoyed",
        },
        "display_names": {
            "beagle": "beagle",
            "goldenretriever": "golden retriever",
            "oldenglishsheepdog": "old English sheepdog",
            "samoyed": "Samoyed",
        },
    },
}

num_classes = 4
image_size = (224, 224)
batch_size = 64
epochs = 500
learning_rate = 1e-3
weight_decay = 0
use_amp = True
amp_init_scale = 128.0
# Recomputed from the processed image bytes by ``configure_dataset``.  This is
# deliberately not a path-only fingerprint: replacing an image without
# changing its filename must invalidate old checkpoints.
dataset_fingerprint = None
slak_update_frequency = 400
slak_decay_epochs = 100
active_dataset = "imagenette2_4class"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def compute_dataset_fingerprint(dataset_root):
    """Hash split, class, relative path, and bytes of every processed image."""
    root = Path(dataset_root)
    if not root.is_dir():
        return None
    files = sorted(
        path
        for split in ("train", "val", "test")
        for path in (root / split).rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not files:
        return None
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\n")
    return digest.hexdigest()


def configure_dataset(dataset_key):
    global active_dataset, raw_dataset_dir, processed_dataset_dir
    global train_dir, val_dir, test_dir, dataset_name, dataset_seed
    global selected_classes, display_names
    global imagenette_selected_classes, imagenette_display_names
    global imagewoof_selected_classes, imagewoof_display_names
    global checkpoint_root, proposed_model_root, baseline_root, ablation_root
    global results_dataset_root, main_results_root, ablation_results_root
    global test_outputs_root, test_results_file, test_summary_file
    global dataset_fingerprint, dataset_content_manifest

    aliases = {
        "imagenette": "imagenette2_4class",
        "imagenette2": "imagenette2_4class",
        "imagenette2_4class": "imagenette2_4class",
        "imagewoof": "imagewoof2_4class",
        "imagewoof2": "imagewoof2_4class",
        "imagewoof2_4class": "imagewoof2_4class",
    }
    key = aliases.get(str(dataset_key).strip().lower())
    if key is None:
        raise ValueError(f"Unknown dataset: {dataset_key}")
    active_dataset = key
    info = DATASET_CONFIGS[key]
    raw_dataset_dir = info["raw_dir"]
    processed_dataset_dir = info["processed_dir"]
    train_dir = os.path.join(processed_dataset_dir, "train")
    val_dir = os.path.join(processed_dataset_dir, "val")
    test_dir = os.path.join(processed_dataset_dir, "test")
    dataset_name = info["display_name"]
    dataset_seed = info["seed"]
    selected_classes = dict(info["selected_classes"])
    display_names = dict(info["display_names"])
    imagenette_selected_classes = dict(DATASET_CONFIGS["imagenette2_4class"]["selected_classes"])
    imagenette_display_names = dict(DATASET_CONFIGS["imagenette2_4class"]["display_names"])
    imagewoof_selected_classes = dict(DATASET_CONFIGS["imagewoof2_4class"]["selected_classes"])
    imagewoof_display_names = dict(DATASET_CONFIGS["imagewoof2_4class"]["display_names"])

    checkpoint_root = os.path.join(checkpoints_root, key)
    proposed_model_root = os.path.join(checkpoint_root, "proposed_model", "MSLKNet")
    baseline_root = os.path.join(checkpoint_root, "baselines")
    ablation_root = os.path.join(checkpoint_root, "ablations")
    results_dataset_root = os.path.join(results_root, key)
    main_results_root = results_dataset_root
    ablation_results_root = os.path.join(results_dataset_root, "ablations")
    test_outputs_root = os.path.join(results_dataset_root, "test_outputs")
    test_results_file = os.path.join(results_dataset_root, "test_results_all_models.csv")
    test_summary_file = os.path.join(results_dataset_root, "test_results_summary_all_models.csv")
    dataset_content_manifest = os.path.join(
        processed_dataset_dir,
        "dataset_manifest.json",
    )
    dataset_fingerprint = compute_dataset_fingerprint(processed_dataset_dir)
    return key


def trained_model_dir(model_name):
    if model_name == "MSLKNet":
        return os.path.join(proposed_model_root, "trained")
    return os.path.join(baseline_root, model_name, "trained")


def pruned_model_dir(model_name):
    return os.path.join(proposed_model_root, "pruned")


def retrained_model_dir(model_name):
    return os.path.join(proposed_model_root, "retrained")


def select_dataset_interactive(default="imagenette2_4class"):
    keys = list(DATASET_CONFIGS)
    print("\nNatural-image dataset:")
    for index, key in enumerate(keys, 1):
        print(f"  {index}. {DATASET_CONFIGS[key]['display_name']}")
    choice = input("Select dataset (Enter for Imagenette2): ").strip()
    if not choice:
        return configure_dataset(default)
    if choice.isdigit() and 1 <= int(choice) <= len(keys):
        return configure_dataset(keys[int(choice) - 1])
    return configure_dataset(choice)


configure_dataset(active_dataset)

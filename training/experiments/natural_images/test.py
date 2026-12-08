import argparse
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import config
from tools import test as shared_test
from tools.train import parse_seed_input
from utils.runtime import require_validated_runtime


def configure(dataset):
    config.configure_dataset(dataset)
    shared_test.config = config
    shared_test.TEST_OUTPUT_ROOT = config.test_outputs_root


def active_dataset_spec():
    loader, class_names = shared_test.get_original_test_loader()
    if loader is None:
        raise FileNotFoundError(f"Test dataset not found: {config.test_dir}")
    return {
        "key": config.active_dataset,
        "name": f"{config.active_dataset}_test",
        "display": f"{config.dataset_name} test",
        "path": config.test_dir,
        "loader_obj": loader,
        "class_names": list(class_names),
        "num_images": len(loader.dataset),
        "fingerprint": config.dataset_fingerprint,
        "manifest": None,
    }


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Test natural-image ablation checkpoints.")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--models", default="MSLKNet,inception_resnet_v2,xception,resnet18,densenet121")
    parser.add_argument("--types", default="trained,pruned,retrained")
    parser.add_argument("--seeds", default="1,10,11,100,110")
    parser.add_argument("--overwrite-results", action="store_true")
    return parser


def main():
    args = build_arg_parser().parse_args()
    dataset = args.dataset or config.select_dataset_interactive()
    configure(dataset)
    jobs = shared_test.discover_checkpoint_jobs()
    if args.models.lower() != "all":
        models = {name.strip() for name in args.models.split(",")}
        jobs = [job for job in jobs if job["model_name"] in models]
    types = {name.strip() for name in args.types.split(",")}
    seeds = set(parse_seed_input(args.seeds))
    jobs = [job for job in jobs if job["checkpoint_type"] in types and job["seed"] in seeds]
    shared_test.run_tests(
        jobs,
        [active_dataset_spec()],
        merge_existing=not args.overwrite_results,
    )


if __name__ == "__main__":
    require_validated_runtime()
    main()

import argparse
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import config
import retraining_config
from tools import retrain as shared_retrain
from utils.runtime import require_validated_runtime


def configure(dataset):
    config.configure_dataset(dataset)
    retraining_config.configure_dataset(dataset)
    shared_retrain.main_config = config
    shared_retrain.config = retraining_config


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dataset", default=None)
    dataset_args, remaining = parser.parse_known_args()
    if dataset_args.dataset or remaining:
        configure(dataset_args.dataset or config.active_dataset)
        run_parser = shared_retrain.build_arg_parser()
        run_parser.set_defaults(ratios="5070")
        args = run_parser.parse_args(remaining)
        if args.epochs is not None:
            retraining_config.epochs = args.epochs
        if args.batch_size is not None:
            retraining_config.batch_size = args.batch_size
        if args.lr is not None:
            retraining_config.learning_rate = args.lr
        ratios = shared_retrain.parse_ratio_input(args.ratios)
        shared_retrain.run_selected(
            "MSLKNet",
            ratios,
            shared_retrain.parse_seed_input(args.seeds),
            overwrite=args.overwrite,
        )
    else:
        configure(config.select_dataset_interactive())
        ratios = shared_retrain.parse_ratio_input(input("Ratios (default 5070): ").strip()) or [(0.5, 0.7)]
        seeds = shared_retrain.parse_seed_input(input("Seeds (Enter for 1,10,11,100,110): ").strip())
        shared_retrain.run_selected("MSLKNet", ratios, seeds)


if __name__ == "__main__":
    require_validated_runtime()
    main()

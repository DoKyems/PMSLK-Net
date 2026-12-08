import argparse
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import config
from tools import train as shared_train
from utils.runtime import require_validated_runtime


def configure(dataset):
    config.configure_dataset(dataset)
    shared_train.config = config
    names = ("MSLKNet", "inception_resnet_v2", "xception", "resnet18", "densenet121")
    shared_train.AVAILABLE_MODELS = {str(i + 1): name for i, name in enumerate(names)}
    shared_train.PAPER_BASELINE_MODELS = names[1:]


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--dataset", default=None)
    dataset_args, remaining = parser.parse_known_args()
    if dataset_args.dataset or remaining:
        configure(dataset_args.dataset or config.active_dataset)
        train_parser = shared_train.build_arg_parser()
        train_parser.description = "Train natural-image ablation models from scratch."
        args = train_parser.parse_args(remaining)
        shared_train.apply_cli_overrides(args)
        shared_train.run_selected(
            shared_train.parse_model_input(args.models),
            shared_train.parse_seed_input(args.seeds),
            overwrite=args.overwrite,
        )
    else:
        configure(config.select_dataset_interactive())
        shared_train.interactive_main()


if __name__ == "__main__":
    require_validated_runtime()
    main()

import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import brisc2025 as config
from tools.test import load_model_checkpoint


def extract_model_type_from_path(checkpoint_path):
    path = Path(checkpoint_path)
    match = re.fullmatch(r"best_model_(.+?)(?:_retrained)?\.pt", path.name)
    if match:
        return match.group(1)

    parts = path.parts
    if "proposed_model" in parts:
        return "MSLKNet"
    if "baselines" in parts:
        index = parts.index("baselines")
        return parts[index + 1]
    if "ablations" in parts:
        index = parts.index("ablations")
        return parts[index + 1]
    raise ValueError(f"Cannot infer model type from checkpoint path: {checkpoint_path}")


def load_trained_model_from_path(checkpoint_path, num_classes, device):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    model_type = extract_model_type_from_path(checkpoint_path)
    model = load_model_checkpoint(model_type, checkpoint_path, device)
    model.eval()
    return model


def get_all_test_images(num_samples_per_class=50, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    transform = transforms.Compose(
        [transforms.Resize(config.image_size), transforms.ToTensor()]
    )
    dataset = datasets.ImageFolder(config.test_dir, transform=transform)
    indices_by_class = {class_index: [] for class_index in range(len(dataset.classes))}
    for index, (_, label) in enumerate(dataset.samples):
        indices_by_class[label].append(index)

    images, labels, paths = [], [], []
    for class_index, indices in indices_by_class.items():
        shuffled = list(indices)
        random.Random(seed + class_index).shuffle(shuffled)
        for index in shuffled[:num_samples_per_class]:
            image, label = dataset[index]
            images.append(image)
            labels.append(label)
            paths.append(dataset.samples[index][0])
    return images, labels, paths, dataset.classes

"""Deterministic synthetic circle/triangle relation dataset."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

if __package__:
    from .config import DIFFICULTIES
else:
    from config import DIFFICULTIES


def make_circle_mask(size: int) -> np.ndarray:
    """Return a filled circle in an odd square canvas."""
    if size < 3 or size % 2 == 0:
        raise ValueError("shape_size must be an odd integer >= 3.")
    center = (size - 1) / 2.0
    yy, xx = np.ogrid[:size, :size]
    radius = size * 0.38
    return (
        (xx - center) ** 2 + (yy - center) ** 2 <= radius**2
    ).astype(np.float32)


def make_triangle_mask(size: int) -> np.ndarray:
    """Return a filled upward-pointing triangle in an odd square canvas."""
    if size < 3 or size % 2 == 0:
        raise ValueError("shape_size must be an odd integer >= 3.")
    mask = np.zeros((size, size), dtype=np.float32)
    center = (size - 1) / 2.0
    for y in range(size):
        half_width = (y / (size - 1)) * center
        left = int(math.ceil(center - half_width))
        right = int(math.floor(center + half_width))
        mask[y, left : right + 1] = 1.0
    return mask


@dataclass(frozen=True)
class PairMetadata:
    """Ground-truth geometry for design audits and sample figures."""

    label: int
    relation: str
    circle_center: Tuple[int, int]
    triangle_center: Tuple[int, int]

    @property
    def displacement(self) -> Tuple[int, int]:
        return (
            self.triangle_center[0] - self.circle_center[0],
            self.triangle_center[1] - self.circle_center[1],
        )


class HeterogeneousLesionPairDataset(Dataset):
    """Images containing exactly one circle and one triangle.

    Positive samples contain the target joint configuration: circle on the
    left, triangle on the right, at the requested center-to-center distance.
    Negative samples contain the same two shapes and differ only in their
    order, direction, or distance.

    ``pair_distance`` is center-to-center distance. With the default 5-pixel
    shapes, distance 4 is a touching/near control and distances > 4 are
    discontinuous. This intentionally supports the distance sweep discussed
    in the original experiment (4, 6, 8, 10).
    """

    NEGATIVE_RELATIONS = (
        "reverse",
        "vertical_down",
        "vertical_up",
        "diagonal_main",
        "diagonal_anti",
        "far",
    )

    def __init__(
        self,
        num_samples: int,
        image_size: int = 32,
        shape_size: int = 5,
        pair_distance: int = 8,
        difficulty: str = "weak",
        location_jitter: int = 1,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if num_samples < 2:
            raise ValueError("num_samples must be at least 2.")
        if image_size < 24:
            raise ValueError("image_size must be at least 24.")
        if shape_size < 3 or shape_size % 2 == 0:
            raise ValueError("shape_size must be an odd integer >= 3.")
        if pair_distance < 1:
            raise ValueError("pair_distance must be positive.")
        if location_jitter < 0:
            raise ValueError("location_jitter cannot be negative.")
        if difficulty not in DIFFICULTIES:
            raise ValueError(
                f"Unknown difficulty {difficulty!r}; choose from {list(DIFFICULTIES)}."
            )

        self.num_samples = num_samples
        self.image_size = image_size
        self.shape_size = shape_size
        self.pair_distance = pair_distance
        self.difficulty_name = difficulty
        self.difficulty = DIFFICULTIES[difficulty]
        self.location_jitter = location_jitter
        self.circle_mask = make_circle_mask(shape_size)
        self.triangle_mask = make_triangle_mask(shape_size)

        # "far" is outside a 15x15 joint template for the default geometry.
        self.far_distance = pair_distance + max(6, shape_size + 1)
        self._validate_geometry()

        rng = np.random.RandomState(seed)
        labels = np.arange(num_samples, dtype=np.int64) % 2
        rng.shuffle(labels)
        self.labels = labels
        self.sample_seeds = rng.randint(
            0,
            np.iinfo(np.int32).max,
            size=num_samples,
            dtype=np.int64,
        )

    def _validate_geometry(self) -> None:
        radius = self.shape_size // 2
        max_half_displacement = int(math.ceil(self.far_distance / 2))
        margin = radius + max_half_displacement + self.location_jitter + 1
        if 2 * margin + 1 > self.image_size:
            raise ValueError(
                "The requested image/shape/distance/jitter geometry does not fit. "
                f"Need image_size >= {2 * margin + 1}, got {self.image_size}."
            )
        self._common_margin = margin

    def __len__(self) -> int:
        return self.num_samples

    @staticmethod
    def _split_about_midpoint(
        midpoint: Tuple[int, int],
        displacement: Tuple[int, int],
    ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Place two integer centers around a common midpoint."""
        cy, cx = midpoint
        dy, dx = displacement
        first = (cy - dy // 2, cx - dx // 2)
        second = (first[0] + dy, first[1] + dx)
        return first, second

    def _relation_displacement(
        self,
        relation: str,
    ) -> Tuple[int, int]:
        d = self.pair_distance
        if relation == "positive":
            vector = (0, d)
        elif relation == "reverse":
            vector = (0, -d)
        elif relation == "vertical_down":
            vector = (d, 0)
        elif relation == "vertical_up":
            vector = (-d, 0)
        elif relation == "diagonal_main":
            vector = (d, d)
        elif relation == "diagonal_anti":
            vector = (-d, d)
        elif relation == "far":
            vector = (0, self.far_distance)
        else:
            raise ValueError(f"Unsupported relation: {relation}")
        return vector

    def _draw_shape(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        center: Tuple[int, int],
        contrast: float,
        rng: np.random.RandomState,
    ) -> None:
        radius = self.shape_size // 2
        y, x = center
        visible = mask.copy()
        dropout = self.difficulty.pixel_dropout
        if dropout > 0:
            visible *= (
                rng.rand(self.shape_size, self.shape_size) >= dropout
            ).astype(np.float32)
        patch = contrast * visible
        image[
            y - radius : y + radius + 1,
            x - radius : x + radius + 1,
        ] += patch

    def _draw_distractors(
        self,
        image: np.ndarray,
        rng: np.random.RandomState,
    ) -> None:
        strength = (
            self.difficulty.shape_contrast
            * self.difficulty.distractor_strength
        )
        for _ in range(self.difficulty.num_distractors):
            y = rng.randint(2, self.image_size - 2)
            x = rng.randint(2, self.image_size - 2)
            value = strength * rng.uniform(0.5, 1.0)
            distractor_type = int(rng.randint(0, 4))
            if distractor_type == 0:
                image[y, x - 1 : x + 2] += value
            elif distractor_type == 1:
                image[y - 1 : y + 2, x] += value
            elif distractor_type == 2:
                image[y - 1, x] += value
                image[y, x : x + 2] += value
            else:
                image[y - 1 : y + 2, x - 1 : x + 2] += (
                    value * np.eye(3, dtype=np.float32)
                )

    def _make_background(
        self,
        rng: np.random.RandomState,
    ) -> np.ndarray:
        yy, xx = np.mgrid[0 : self.image_size, 0 : self.image_size]
        phase_x = rng.uniform(0, 2 * np.pi)
        phase_y = rng.uniform(0, 2 * np.pi)
        low_frequency = (
            0.035
            * np.sin(2 * np.pi * xx / self.image_size + phase_x)
            + 0.035
            * np.cos(2 * np.pi * yy / self.image_size + phase_y)
        )
        return (
            self.difficulty.background_mean
            + low_frequency
            + rng.normal(
                0.0,
                self.difficulty.noise_std,
                size=(self.image_size, self.image_size),
            )
        ).astype(np.float32)

    def generate(
        self,
        index: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, PairMetadata]:
        """Generate one deterministic sample and expose its geometry."""
        rng = np.random.RandomState(int(self.sample_seeds[index]))
        label = int(self.labels[index])
        relation = (
            "positive"
            if label == 1
            else self.NEGATIVE_RELATIONS[
                rng.randint(0, len(self.NEGATIVE_RELATIONS))
            ]
        )

        margin = self._common_margin
        midpoint = (
            rng.randint(margin, self.image_size - margin),
            rng.randint(margin, self.image_size - margin),
        )
        displacement = self._relation_displacement(relation)
        circle_center, triangle_center = self._split_about_midpoint(
            midpoint,
            displacement,
        )
        if self.location_jitter:
            jitter = lambda: int(
                rng.randint(
                    -self.location_jitter,
                    self.location_jitter + 1,
                )
            )
            circle_center = (
                circle_center[0] + jitter(),
                circle_center[1] + jitter(),
            )
            triangle_center = (
                triangle_center[0] + jitter(),
                triangle_center[1] + jitter(),
            )

        image = self._make_background(rng)
        base_contrast = self.difficulty.shape_contrast
        self._draw_shape(
            image,
            self.circle_mask,
            circle_center,
            base_contrast * rng.uniform(0.85, 1.15),
            rng,
        )
        self._draw_shape(
            image,
            self.triangle_mask,
            triangle_center,
            base_contrast * rng.uniform(0.85, 1.15),
            rng,
        )
        self._draw_distractors(image, rng)
        image *= rng.uniform(0.90, 1.10)
        image += rng.uniform(-0.025, 0.025)
        image = np.clip(image, 0.0, 1.0).astype(np.float32)

        metadata = PairMetadata(
            label=label,
            relation=relation,
            circle_center=circle_center,
            triangle_center=triangle_center,
        )
        return (
            torch.from_numpy(image).unsqueeze(0),
            torch.tensor(label, dtype=torch.long),
            metadata,
        )

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image, label, _ = self.generate(index)
        return image, label

    def audit_summary(self) -> Dict[str, object]:
        """Return immutable design facts for experiment manifests."""
        radius = self.shape_size // 2
        return {
            "num_samples": self.num_samples,
            "image_size": self.image_size,
            "shape_size": self.shape_size,
            "pair_distance_center_to_center": self.pair_distance,
            "edge_gap_at_nominal_distance": self.pair_distance - 2 * radius - 1,
            "difficulty": self.difficulty_name,
            "class_0_count": int((self.labels == 0).sum()),
            "class_1_count": int((self.labels == 1).sum()),
            "shapes_per_image": {"circle": 1, "triangle": 1},
            "negative_relations": list(self.NEGATIVE_RELATIONS),
        }






class PreparedLesionPairDataset(Dataset):
    """Load a fixed, pre-generated split from a compressed NPZ file."""

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(
                f"Prepared dataset not found: {self.path}\n"
                "Run prepare_data.py with matching arguments first, or use "
                "--data-mode on_the_fly."
            )
        with np.load(self.path, allow_pickle=False) as archive:
            self.images = archive["images"].copy()
            self.labels = archive["labels"].astype(np.int64, copy=True)
            self.relations = archive["relations"].astype(str, copy=True)
            self.centers = archive["centers"].astype(np.int16, copy=True)
            self.image_size = int(archive["image_size"])
            self.shape_size = int(archive["shape_size"])
            self.pair_distance = int(archive["pair_distance"])
            self.difficulty_name = str(archive["difficulty"])

        expected_shape = (
            len(self.labels),
            self.image_size,
            self.image_size,
        )
        if self.images.dtype != np.uint8 or self.images.shape != expected_shape:
            raise ValueError(
                f"Invalid prepared image array in {self.path}: "
                f"dtype={self.images.dtype}, shape={self.images.shape}, "
                f"expected uint8 {expected_shape}."
            )
        if self.centers.shape != (len(self.labels), 4):
            raise ValueError(
                f"Invalid centers array in {self.path}: {self.centers.shape}."
            )

    def __len__(self) -> int:
        return len(self.labels)

    def generate(
        self,
        index: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, PairMetadata]:
        image = (
            torch.from_numpy(self.images[index].copy())
            .to(torch.float32)
            .div_(255.0)
            .unsqueeze(0)
        )
        label = int(self.labels[index])
        centers = self.centers[index]
        metadata = PairMetadata(
            label=label,
            relation=str(self.relations[index]),
            circle_center=(int(centers[0]), int(centers[1])),
            triangle_center=(int(centers[2]), int(centers[3])),
        )
        return image, torch.tensor(label, dtype=torch.long), metadata

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image, label, _ = self.generate(index)
        return image, label

    def audit_summary(self) -> Dict[str, object]:
        unique_relations, relation_counts = np.unique(
            self.relations,
            return_counts=True,
        )
        return {
            "source_file": str(self.path.resolve()),
            "storage_dtype": str(self.images.dtype),
            "pixel_decoding": "float32 = uint8 / 255",
            "num_samples": len(self),
            "image_size": self.image_size,
            "shape_size": self.shape_size,
            "pair_distance_center_to_center": self.pair_distance,
            "difficulty": self.difficulty_name,
            "class_0_count": int((self.labels == 0).sum()),
            "class_1_count": int((self.labels == 1).sum()),
            "shapes_per_image": {"circle": 1, "triangle": 1},
            "relation_counts": {
                str(relation): int(count)
                for relation, count in zip(
                    unique_relations,
                    relation_counts,
                )
            },
        }

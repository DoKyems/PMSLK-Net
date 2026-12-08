"""Dataset difficulty presets used by the synthetic experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict


@dataclass(frozen=True)
class DifficultyConfig:
    background_mean: float
    noise_std: float
    shape_contrast: float
    pixel_dropout: float
    num_distractors: int
    distractor_strength: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


DIFFICULTIES: Dict[str, DifficultyConfig] = {
    # The two constituent shapes are locally easy to preserve.
    "clear": DifficultyConfig(
        background_mean=0.12,
        noise_std=0.06,
        shape_contrast=0.90,
        pixel_dropout=0.00,
        num_distractors=2,
        distractor_strength=0.25,
    ),
    # Weak, damaged shapes test dependence on intermediate feature preservation.
    "weak": DifficultyConfig(
        background_mean=0.18,
        noise_std=0.16,
        shape_contrast=0.48,
        pixel_dropout=0.18,
        num_distractors=10,
        distractor_strength=0.35,
    ),
}

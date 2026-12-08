"""CNN families for the controlled spatial-relation task."""

from __future__ import annotations

from typing import Callable, Dict, Tuple, Union

import torch
import torch.nn as nn


StemConfig = Union[int, str]


def normalize_stem_config(stem_config: StemConfig) -> str:
    """Return the canonical CLI/result label for a stem configuration."""
    if isinstance(stem_config, int):
        _validate_stem_kernel(stem_config)
        return str(stem_config)
    normalized = str(stem_config).lower().replace("x", "").replace(" ", "")
    try:
        kernel_size = int(normalized)
    except ValueError as error:
        raise ValueError(
            "stem_config must be an odd integer."
        ) from error
    _validate_stem_kernel(kernel_size)
    return str(kernel_size)


def stem_config_tag(stem_config: StemConfig) -> str:
    """Return a filename-safe canonical stem label."""
    return normalize_stem_config(stem_config).replace("+", "plus")


def stem_config_display(stem_config: StemConfig) -> str:
    """Return a compact human-readable stem label."""
    normalized = normalize_stem_config(stem_config)
    if "+" in normalized:
        return " + ".join(
            f"{kernel}x{kernel}" for kernel in normalized.split("+")
        )
    return f"{normalized}x{normalized}"


def _validate_stem_kernel(kernel_size: int) -> None:
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("stem_kernel must be a positive odd integer.")






def _make_stem_conv(
    in_channels: int,
    out_channels: int,
    stem_config: StemConfig,
    bias: bool = True,
) -> nn.Module:
    normalized = normalize_stem_config(stem_config)
    kernel_size = int(normalized)
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        padding=kernel_size // 2,
        bias=bias,
    )


class StemModel(nn.Module):
    """Mixin-like base exposing first-layer feature maps for visualization."""

    stem_conv: nn.Module
    stem_activation: nn.Module

    def stem_features(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.stem_activation(self.stem_conv(inputs))


class ShallowPoolCNN(StemModel):
    def __init__(
        self,
        stem_config: StemConfig,
        pool: str,
        channels: int = 16,
    ) -> None:
        super().__init__()
        self.stem_conv = _make_stem_conv(1, channels, stem_config)
        self.stem_activation = nn.ReLU(inplace=False)
        if pool == "gap":
            self.pool = nn.AdaptiveAvgPool2d(1)
        elif pool == "gmp":
            self.pool = nn.AdaptiveMaxPool2d(1)
        else:
            raise ValueError("pool must be 'gap' or 'gmp'.")
        self.classifier = nn.Linear(channels, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.stem_features(inputs)
        return self.classifier(self.pool(features).flatten(1))


class ShallowFlattenCNN(StemModel):
    def __init__(
        self,
        stem_config: StemConfig,
        image_size: int,
        channels: int = 8,
        hidden_dim: int = 128,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.stem_conv = _make_stem_conv(1, channels, stem_config)
        self.stem_activation = nn.ReLU(inplace=False)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * image_size * image_size, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.stem_features(inputs))


class DeepPlainCNN(StemModel):
    """Seven Conv-BN-ReLU layers without residuals or spatial downsampling."""

    def __init__(
        self,
        stem_config: StemConfig,
        channels: int = 16,
    ) -> None:
        super().__init__()
        self.stem_conv = _make_stem_conv(1, channels, stem_config)
        self.stem_activation = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=False),
        )
        layers = []
        for _ in range(6):
            layers.append(
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=3,
                    padding=1,
                )
            )
            layers.append(nn.BatchNorm2d(channels))
            layers.append(nn.ReLU(inplace=True))
        self.body = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.body(self.stem_features(inputs))
        return self.classifier(self.pool(features).flatten(1))


class TinyVGGCNN(StemModel):
    """TinyVGG control with BN and three max-pooling stages."""

    def __init__(self, stem_config: StemConfig) -> None:
        super().__init__()
        self.stem_conv = _make_stem_conv(1, 16, stem_config)
        self.stem_activation = nn.Sequential(
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=False),
        )
        self.body = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.body(self.stem_features(inputs))
        return self.classifier(self.pool(features).flatten(1))
COMPACT_HEAD_MODES: Tuple[str, ...] = ("flatten", "gap", "gmp")


class CompactCCPCNN(StemModel):
    """Matched compact hierarchy whose only experimental factor is its head.

    The shared feature extractor is a normalized stem followed by two
    Conv-Conv-Pool blocks. For a 32x32 input it emits a 32x8x8 feature map.
    """

    def __init__(
        self,
        stem_config: StemConfig,
        head_mode: str,
        image_size: int = 32,
    ) -> None:
        super().__init__()
        if head_mode not in COMPACT_HEAD_MODES:
            raise ValueError(
                f"head_mode must be one of {COMPACT_HEAD_MODES}, got "
                f"{head_mode!r}."
            )
        if image_size % 4 != 0:
            raise ValueError("image_size must be divisible by four.")

        self.head_mode = head_mode
        self.image_size = image_size
        self.stem_conv = _make_stem_conv(
            1,
            16,
            stem_config,
            bias=False,
        )
        self.stem_activation = nn.Sequential(
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=False),
        )
        self.body = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        spatial_size = image_size // 4
        if head_mode == "flatten":
            self.pool = nn.Identity()
            classifier_inputs = 32 * spatial_size * spatial_size
        elif head_mode == "gap":
            self.pool = nn.AdaptiveAvgPool2d(1)
            classifier_inputs = 32
        else:
            self.pool = nn.AdaptiveMaxPool2d(1)
            classifier_inputs = 32
        self.classifier = nn.Linear(classifier_inputs, 2)

    def pre_head_features(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.body(self.stem_features(inputs))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.pre_head_features(inputs)
        return self.classifier(self.pool(features).flatten(1))


class ResidualBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.relu(self.bn1(self.conv1(inputs)))
        residual = self.bn2(self.conv2(residual))
        return self.relu(self.skip(inputs) + residual)


class TinyResNetCNN(StemModel):
    def __init__(self, stem_config: StemConfig) -> None:
        super().__init__()
        self.stem_conv = _make_stem_conv(
            1,
            16,
            stem_config,
            bias=False,
        )
        self.stem_activation = nn.Sequential(
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=False),
        )
        self.body = nn.Sequential(
            ResidualBlock(16, 16),
            ResidualBlock(16, 32, stride=2),
            ResidualBlock(32, 32),
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.body(self.stem_features(inputs))
        return self.classifier(self.pool(features).flatten(1))


MODEL_FAMILIES: Tuple[str, ...] = (
    "shallow_gap",
    "shallow_gmp",
    "shallow_flatten",
    "deep_plain",
    "tiny_vgg",
    "tiny_resnet",
)


def build_model(
    family: str,
    stem_config: StemConfig,
    image_size: int = 32,
) -> StemModel:
    builders: Dict[str, Callable[[], StemModel]] = {
        "shallow_gap": lambda: ShallowPoolCNN(stem_config, "gap"),
        "shallow_gmp": lambda: ShallowPoolCNN(stem_config, "gmp"),
        "shallow_flatten": lambda: ShallowFlattenCNN(
            stem_config,
            image_size,
        ),
        "deep_plain": lambda: DeepPlainCNN(stem_config),
        "tiny_vgg": lambda: TinyVGGCNN(stem_config),
        "tiny_resnet": lambda: TinyResNetCNN(stem_config),
    }
    if family not in builders:
        raise ValueError(
            f"Unknown family {family!r}; choose from {MODEL_FAMILIES}."
        )
    return builders[family]()


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

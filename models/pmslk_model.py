"""Canonical single-stem architecture copied without modification."""
import torch
import torch.nn as nn
MSLKNET_PROPOSED_ARCHITECTURE = 'rgb_single_3x3_stride2_stage1_v1'

class MSLKBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_skip=False, proj_stride=1):
        super(MSLKBlock, self).__init__()
        self.use_skip = use_skip
       
        assert out_channels % 3 == 0, f"out_channels ({out_channels}) must be divisible by 3"
        branch_channels = out_channels // 3
       
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.GELU()
        )
        self.branch9 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.GELU()
        )
        self.branch15 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=15, padding=7, bias=False),
            nn.BatchNorm2d(branch_channels),
            nn.GELU()
        )
       
        self.proj = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=proj_stride, bias=False),
            nn.BatchNorm2d(out_channels)
        )
       
        if self.use_skip:
            if in_channels != out_channels:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=proj_stride, bias=False),
                    nn.BatchNorm2d(out_channels)
                )
            else:
                self.shortcut = nn.Identity() if proj_stride == 1 else nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=proj_stride, bias=False),
                    nn.BatchNorm2d(out_channels)
                )
        else:
            self.shortcut = None
           
        self.final_act = nn.GELU()
       
    def forward(self, x):
        x_concat = torch.cat([self.branch3(x), self.branch9(x), self.branch15(x)], dim=1)
        x_proj = self.proj(x_concat)
       
        if self.use_skip:
            return self.final_act(x_proj + self.shortcut(x))
        return self.final_act(x_proj)


class MSLKNet(nn.Module):
    """Single 3x3 stride-2 stem followed by three multi-scale MSLK stages."""

    def __init__(
        self,
        num_classes=4,
        layers=None,
        use_skip=False,
        downsample_mode="proj_stride",
        head_mode="gap",
        input_size=(224, 224),
        stem_mode="single_scale",
    ):
        super(MSLKNet, self).__init__()
        if layers is None:
            layers = [1, 1, 1]
        if downsample_mode not in ("pool", "proj_stride"):
            raise ValueError("downsample_mode must be 'pool' or 'proj_stride'")
        if head_mode not in ("gap", "gmp", "flatten"):
            raise ValueError("head_mode must be 'gap', 'gmp', or 'flatten'")
        if stem_mode != "single_scale":
            raise ValueError(
                "Only stem_mode='single_scale' is supported by this project"
            )
        self.downsample_mode = downsample_mode
        self.head_mode = head_mode
        self.stem_mode = stem_mode
       
        full_dims = [96, 192, 384, 768]
        self.dims = full_dims[:len(layers)]
       
        self.stem = nn.Sequential(
            nn.Conv2d(
                3,
                self.dims[0],
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(self.dims[0]),
            nn.GELU(),
        )
       
        self.stages = nn.ModuleList()
        in_ch = self.dims[0]
       
        for i in range(len(layers)):
            stage_blocks = []
           
            if i > 0 and self.downsample_mode == "pool":
                stage_blocks.append(nn.MaxPool2d(kernel_size=2, stride=2))
           
            out_ch = self.dims[i]
            for block_idx in range(layers[i]):
                proj_stride = 2 if i > 0 and block_idx == 0 and self.downsample_mode == "proj_stride" else 1
                stage_blocks.append(MSLKBlock(in_ch, out_ch, use_skip=use_skip, proj_stride=proj_stride))
                in_ch = out_ch
           
            self.stages.append(nn.Sequential(*stage_blocks))
       
        if head_mode in ("gap", "gmp"):
            self.avgpool = (
                nn.AdaptiveAvgPool2d((1, 1))
                if head_mode == "gap"
                else nn.AdaptiveMaxPool2d((1, 1))
            )
            classifier_features = self.dims[-1]
        else:
            if isinstance(input_size, int):
                input_size = (input_size, input_size)
            if len(input_size) != 2:
                raise ValueError("input_size must be an int or (height, width)")
            downsample_factor = 2 ** len(layers)
            if any(size % downsample_factor != 0 for size in input_size):
                raise ValueError(
                    "Flatten head requires each input dimension to be "
                    f"divisible by {downsample_factor}."
                )
            self.avgpool = nn.Identity()
            final_height = input_size[0] // downsample_factor
            final_width = input_size[1] // downsample_factor
            classifier_features = (
                self.dims[-1] * final_height * final_width
            )
        self.fc = nn.Linear(classifier_features, num_classes)
       
        if head_mode == "flatten":
            model_type = "MSLKNet_flatten"
        elif head_mode == "gmp":
            model_type = "MSLKNet_GMP"
        elif use_skip:
            model_type = "MSLKNet-Skip"
        elif self.downsample_mode == "pool":
            model_type = "MSLKNet_maxpooling"
        else:
            model_type = "MSLKNet"
        self.model_name = model_type
        if (
            self.downsample_mode == "proj_stride"
            and self.head_mode == "gap"
        ):
            self.architecture_variant = MSLKNET_PROPOSED_ARCHITECTURE
        else:
            self.architecture_variant = (
                "rgb_single_3x3_stride2_stage1_"
                f"downsample_{self.downsample_mode}_head_{self.head_mode}_v1"
            )
        print(
            f"Build {model_type}: layers={layers}, dims={self.dims}, "
            f"head={head_mode}, stem={self.stem_mode}"
        )

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = self.avgpool(x).flatten(1)
        x = self.fc(x)
        return x


def get_mslknet(num_classes=4, layers=None):
    """Build the proposed single-stem MSLKNet (10,845,028 parameters)."""
    if layers is None: layers = [1, 1, 1]
    return MSLKNet(
        num_classes=num_classes,
        layers=layers,
        use_skip=False,
        downsample_mode="proj_stride",
        stem_mode="single_scale",
    )


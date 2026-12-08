import torch
import torch.nn as nn
import timm
import importlib.util
import math
import os
import sys
import warnings
from types import SimpleNamespace


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFFICIAL_MODELS_ROOT = os.path.join(PROJECT_ROOT, "third_party")


class AutocastFP32Conv2d(nn.Conv2d):
    """Conv2d precision island for operations that overflow under FP16 AMP."""

    def forward(self, inputs):
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            return super().forward(inputs.float())


def _slak_fp32_depthwise_input(_module, args):
    """Keep the official SLaK CUTLASS depthwise kernels in FP32."""

    return (args[0].float(),)


def _copy_conv_as_fp32_island(conv):
    # Conv2d construction initializes weights. Restore the RNG afterwards so
    # this precision-only replacement cannot change SLaK's later random stream.
    with torch.random.fork_rng(devices=[]):
        replacement = AutocastFP32Conv2d(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=conv.bias is not None,
            padding_mode=conv.padding_mode,
            device=conv.weight.device,
            dtype=conv.weight.dtype,
        )
    replacement.load_state_dict(conv.state_dict())
    replacement.train(conv.training)
    return replacement


def _configure_slak_amp_precision(model, official_module):
    """Install deepcopy-safe FP32 islands for numerically unsafe SLaK ops."""

    model.downsample_layers[0][0] = _copy_conv_as_fp32_island(
        model.downsample_layers[0][0]
    )
    depthwise_count = 0
    for module in model.modules():
        if isinstance(module, official_module.DepthWiseConv2dImplicitGEMM):
            module.register_forward_pre_hook(_slak_fp32_depthwise_input)
            depthwise_count += 1
    model.slak_amp_fp32_depthwise_modules = depthwise_count
    return model


def _prepend_path(path):
    if path not in sys.path:
        sys.path.insert(0, path)


def _load_official_module(module_name, file_path, extra_paths=None):
    if extra_paths:
        for path in reversed(extra_paths):
            _prepend_path(path)
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        # A failed import must not leave a partially initialized module behind.
        # Otherwise a later seed can receive an object with missing factories.
        if sys.modules.get(module_name) is module:
            sys.modules.pop(module_name, None)
        raise
    return module


def parse_mslknet_type(model_type: str, default_layers=None):
    if default_layers is None:
        default_layers = [1, 1, 1]

    mt = (model_type or "").lower()
    if mt in (
        "mslknet",
        "mslknet_maxpooling",
        "mslknet_flatten",
        "mslknet_gmp",
        "mslknet_single_scale_input",
    ):
        return False, [1, 1, 1]
   
    parts = mt.split("_")
    layers_str = None
    for part in reversed(parts):
        if part.isdigit():
            layers_str = part
            break
           
    if layers_str:
        layers = [int(c) for c in layers_str]
    else:
        layers = list(default_layers)

    return False, layers


MSLKNET_PROPOSED_ARCHITECTURE = "rgb_single_3x3_stride2_stage1_v1"
# Historical checkpoint metadata used this constant for the same architecture.
MSLKNET_SINGLE_SCALE_ARCHITECTURE = MSLKNET_PROPOSED_ARCHITECTURE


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


def get_mslknet_flatten(
    num_classes=4,
    layers=None,
    input_size=(224, 224),
):
    if layers is None:
        layers = [1, 1, 1]
    return MSLKNet(
        num_classes=num_classes,
        layers=layers,
        use_skip=False,
        downsample_mode="proj_stride",
        head_mode="flatten",
        input_size=input_size,
        stem_mode="single_scale",
    )


def get_mslknet_gmp(num_classes=4, layers=None):
    if layers is None:
        layers = [1, 1, 1]
    return MSLKNet(
        num_classes=num_classes,
        layers=layers,
        use_skip=False,
        downsample_mode="proj_stride",
        head_mode="gmp",
        stem_mode="single_scale",
    )


def get_mslknet_maxpooling(num_classes=4, layers=None):
    if layers is None: layers = [1, 1, 1]
    return MSLKNet(
        num_classes=num_classes,
        layers=layers,
        use_skip=False,
        downsample_mode="pool",
        stem_mode="single_scale",
    )


def get_mslknet_single_scale_input(num_classes=4, layers=None):
    """Deprecated checkpoint compatibility alias for :func:`get_mslknet`."""
    warnings.warn(
        "get_mslknet_single_scale_input is an alias for the proposed get_mslknet; "
        "it is no longer a separate ablation",
        DeprecationWarning,
        stacklevel=2,
    )
    return get_mslknet(num_classes=num_classes, layers=layers)












def get_swin_tiny(num_classes=4):
    return timm.create_model(
        'swin_tiny_patch4_window7_224',
        pretrained=False,
        num_classes=num_classes,
    )






def get_unireplknet_p(num_classes=4):
    root = os.path.join(OFFICIAL_MODELS_ROOT, "UniRepLKNet")
    mod = _load_official_module(
        "official_unireplknet",
        os.path.join(root, "unireplknet.py"),
        extra_paths=[root],
    )
    return mod.unireplknet_p(
        in_1k_pretrained=False,
        num_classes=num_classes,
        attempt_use_lk_impl=False,
        with_cp=False,
    )


def get_slak_t(num_classes=4, drop_path_rate=0.0):
    root = os.path.join(OFFICIAL_MODELS_ROOT, "SLaK")
    cutlass_ext = os.path.join(root, "cutlass", "examples", "19_large_depthwise_conv2d_torch_extension")
    try:
        mod = _load_official_module(
            "official_slak_model",
            os.path.join(root, "models", "SLaK.py"),
            extra_paths=[cutlass_ext, root, os.path.join(root, "models")],
        )
    except ModuleNotFoundError as exc:
        if exc.name != "_depthwise_conv2d_implicit_gemm_C":
            raise
        raise RuntimeError(
            "Official SLaK requires the CUTLASS "
            "depthwise_conv2d_implicit_gemm CUDA extension. Build it from "
            "third_party/SLaK/cutlass/examples/"
            "19_large_depthwise_conv2d_torch_extension. No fallback is "
            "permitted for paper comparisons."
        ) from exc
    model = mod.SLaK_tiny(
        pretrained=False,
        num_classes=num_classes,
        kernel_size=[51, 49, 47, 13, 5],
        width_factor=1.3,
        Decom=True,
        drop_path_rate=drop_path_rate,
    )
    model = _configure_slak_amp_precision(model, mod)
    model.slak_depthwise_backend = "cutlass_implicit_gemm"
    return model


class ClampedCosineDecay:
    """Cosine decay that stays at ``eta_min`` after the configured horizon."""

    def __init__(self, initial_rate, total_steps, eta_min=0.005):
        if total_steps < 1:
            raise ValueError("total_steps must be positive")
        self.initial_rate = float(initial_rate)
        self.total_steps = int(total_steps)
        self.eta_min = float(eta_min)
        self.current_step = 0

    def step(self):
        self.current_step = min(self.current_step + 1, self.total_steps)

    def get_dr(self, _prune_rate):
        progress = self.current_step / self.total_steps
        return self.eta_min + 0.5 * (self.initial_rate - self.eta_min) * (
            1.0 + math.cos(math.pi * progress)
        )


def create_slak_mask(
    model,
    optimizer,
    train_loader,
    device,
    epochs,
    update_frequency=400,
    decay_epochs=None,
    prune_rate=0.5,
    sparsity=0.4,
    min_prune_rate=0.005,
):
    if update_frequency < 1:
        raise ValueError("SLaK update_frequency must be positive")
    if not (0.0 <= sparsity < 1.0):
        raise ValueError("SLaK sparsity must satisfy 0 <= sparsity < 1")
    if not (0.0 <= min_prune_rate <= prune_rate):
        raise ValueError(
            "SLaK prune rates must satisfy 0 <= min_prune_rate <= prune_rate"
        )
    root = os.path.join(OFFICIAL_MODELS_ROOT, "SLaK")
    mod = _load_official_module(
        "official_slak_sparse_core",
        os.path.join(root, "sparse_core.py"),
        extra_paths=[root],
    )
    args = SimpleNamespace(
        device=str(device),
        distributed=False,
        fix=False,
        update_frequency=update_frequency,
        sparse_init="snip",
        sparsity=sparsity,
        only_L=False,
    )
    decay_horizon_epochs = epochs if decay_epochs is None else decay_epochs
    if decay_horizon_epochs < 1:
        raise ValueError("SLaK decay horizon must be positive")
    decay = ClampedCosineDecay(
        prune_rate,
        int(len(train_loader) * decay_horizon_epochs),
        eta_min=min_prune_rate,
    )
    mask = mod.Masking(
        optimizer,
        train_loader=train_loader,
        prune_rate=prune_rate,
        prune_mode="magnitude",
        prune_rate_decay=decay,
        growth_mode="random",
        redistribution_mode="none",
        args=args,
    )
    mask.add_module(model)
    return mask


def advance_slak_mask_after_optimizer_step(mask):
    """Run SLaK's post-update logic without stepping the optimizer again.

    The upstream ``Masking.step`` owns both ``optimizer.step`` and the dynamic
    sparsity update.  CUDA GradScaler must own the optimizer step so that it can
    skip overflows; calling both methods would update parameters twice.  This
    function is the exact remainder of upstream ``Masking.step`` and must only
    be called after a successful GradScaler optimizer update.
    """

    mask.apply_mask()
    mask.prune_rate_decay.step()
    mask.prune_rate = mask.prune_rate_decay.get_dr(mask.prune_rate)
    mask.steps += 1

    update_frequency = getattr(mask.args, "update_frequency", None)
    if update_frequency is not None and mask.steps % update_frequency == 0:
        print("*********************************Dynamic Sparsity********************************")
        mask.truncate_weights()
        mask.print_nonzero_counts()

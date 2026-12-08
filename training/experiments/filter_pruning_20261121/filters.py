"""Physically compact the regional branches of an existing canonical PMSLK-Net."""
from copy import deepcopy

import torch
from torch import nn


REMOVED = {9: (16, 32, 64), 15: (22, 45, 90)}
PARAMETERS = 4_063_146


def rank_filters(model):
    channels = []
    for i, stage in enumerate(model.stages):
        kept = {}
        for kernel, removed in REMOVED.items():
            conv = getattr(stage[0], f"branch{kernel}")[0]
            assert conv.out_channels == (32, 64, 128)[i]
            scores = conv.weight.detach().cpu().double().abs().sum(dim=(1, 2, 3))
            order = torch.argsort(scores, stable=True)
            kept[str(kernel)] = sorted(order[removed[i]:].tolist())
        channels.append(kept)
    return channels


@torch.no_grad()
def compact(dense, channels):
    # Copy all unaffected tensors, including the stem, local path, head and fusion BN.
    model = deepcopy(dense)
    for i, stage in enumerate(model.stages):
        block = stage[0]
        width = block.branch3[0].out_channels
        columns = list(range(width))
        for branch_index, kernel in enumerate(REMOVED, 1):
            branch = getattr(block, f"branch{kernel}")
            conv, bn = branch[:2]
            keep = channels[i][str(kernel)]
            assert keep == sorted(set(keep)) and 0 <= keep[0] <= keep[-1] < width
            assert len(keep) == width - REMOVED[kernel][i]
            narrowed = nn.Conv2d(conv.in_channels, len(keep), conv.kernel_size,
                                 stride=conv.stride, padding=conv.padding, bias=False)
            narrowed.weight.copy_(conv.weight[keep])
            norm = nn.BatchNorm2d(len(keep), eps=bn.eps, momentum=bn.momentum)
            norm.load_state_dict({k: v[keep] if v.ndim else v for k, v in bn.state_dict().items()})
            branch[0], branch[1] = narrowed, norm
            columns.extend(branch_index * width + index for index in keep)
        fusion = block.proj[0]
        narrowed = nn.Conv2d(len(columns), fusion.out_channels, 1, stride=fusion.stride, bias=False)
        narrowed.weight.copy_(fusion.weight[:, columns])
        block.proj[0] = narrowed
    assert sum(p.numel() for p in model.parameters()) == PARAMETERS
    return model


@torch.no_grad()
def verify_compaction(dense, model, channels, images):
    """An independent reference zeros discarded outputs *after* BN and GELU."""
    masks = []
    for i, stage in enumerate(dense.stages):
        for kernel in REMOVED:
            branch = getattr(stage[0], f"branch{kernel}")
            mask = images.new_zeros(1, branch[0].out_channels, 1, 1)
            mask[:, channels[i][str(kernel)]] = 1
            masks.append(branch.register_forward_hook(lambda mod, args, y, mask=mask: y * mask))

    def profile(net):
        counts = []
        def count(mod, args, out):
            per_output = mod.weight[0].numel()
            counts.append(out[0].numel() * per_output)
        hooks = [m.register_forward_hook(count) for m in net.modules()
                 if isinstance(m, (nn.Conv2d, nn.Linear))]
        try:
            return net.eval()(images), sum(counts)
        finally:
            for hook in hooks:
                hook.remove()

    tf32 = torch.backends.cudnn.allow_tf32
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        reference, original_macs = profile(dense)
        actual, compact_macs = profile(model)
        torch.testing.assert_close(actual, reference, rtol=1e-4, atol=2e-5)
        assert 0 < compact_macs < original_macs
        return dict(fp32_max_abs_logit_error=float((reference - actual).abs().max()),
                    samples=len(images), dense_macs=original_macs, compact_macs=compact_macs,
                    compact_parameters=PARAMETERS)
    finally:
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        for hook in masks:
            hook.remove()

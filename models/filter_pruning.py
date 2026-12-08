"""Physically compact the regional branches of an existing canonical PMSLK-Net."""
from copy import deepcopy

import torch
from torch import nn


WIDTHS = (32, 64, 128)


def removal_counts(percentages):
    percentages = tuple(percentages)
    if len(percentages) != 2 or any(type(p) is not int or not 0 < p < 100 for p in percentages):
        raise ValueError("Pass integer percentages for the 9x9 and 15x15 branches")
    counts = {k: tuple((w*p+50)//100 for w in WIDTHS) for k,p in zip((9,15), percentages)}
    if not all(0 < n < w for group in counts.values() for n,w in zip(group, WIDTHS)):
        raise ValueError("Each tested regional branch must retain at least one filter")
    return counts


def parameter_count(removed, total=10_845_028):
    for i, (inputs, output) in enumerate(zip((96, 96, 192), (96, 192, 384))):
        for kernel, counts in removed.items():
            total -= counts[i] * (inputs * kernel**2 + 2 + output)
    return total


def rank_filters(model, removed_counts):
    channels = []
    for i, stage in enumerate(model.stages):
        kept = {}
        for kernel, removed in removed_counts.items():
            conv = getattr(stage[0], f"branch{kernel}")[0]
            assert conv.out_channels == (32, 64, 128)[i]
            scores = conv.weight.detach().cpu().double().abs().sum(dim=(1, 2, 3))
            order = torch.argsort(scores, stable=True)
            kept[str(kernel)] = sorted(order[removed[i]:].tolist())
        channels.append(kept)
    return channels


@torch.no_grad()
def compact(dense, channels, removed_counts):
    # Copy all unaffected tensors, including the stem, local path, head and fusion BN.
    model = deepcopy(dense)
    for i, stage in enumerate(model.stages):
        block = stage[0]
        width = block.branch3[0].out_channels
        columns = list(range(width))
        for branch_index, kernel in enumerate((9, 15), 1):
            branch = getattr(block, f"branch{kernel}")
            conv, bn = branch[:2]
            keep = channels[i][str(kernel)]
            assert keep == sorted(set(keep)) and 0 <= keep[0] <= keep[-1] < width
            assert len(keep) == width - removed_counts[kernel][i]
            narrowed = nn.Conv2d(conv.in_channels, len(keep), conv.kernel_size,
                                 stride=conv.stride, padding=conv.padding, bias=False,
                                 device=conv.weight.device, dtype=conv.weight.dtype)
            narrowed.weight.copy_(conv.weight[keep])
            narrowed.weight.requires_grad_(conv.weight.requires_grad)
            narrowed.train(conv.training)
            norm = nn.BatchNorm2d(len(keep), eps=bn.eps, momentum=bn.momentum,
                                  device=bn.weight.device, dtype=bn.weight.dtype)
            norm.load_state_dict({k: v[keep] if v.ndim else v for k, v in bn.state_dict().items()})
            norm.weight.requires_grad_(bn.weight.requires_grad)
            norm.bias.requires_grad_(bn.bias.requires_grad)
            norm.train(bn.training)
            branch[0], branch[1] = narrowed, norm
            columns.extend(branch_index * width + index for index in keep)
        fusion = block.proj[0]
        narrowed = nn.Conv2d(len(columns), fusion.out_channels, 1, stride=fusion.stride, bias=False,
                             device=fusion.weight.device, dtype=fusion.weight.dtype)
        narrowed.weight.copy_(fusion.weight[:, columns])
        narrowed.weight.requires_grad_(fusion.weight.requires_grad)
        narrowed.train(fusion.training)
        block.proj[0] = narrowed
    original_count = sum(p.numel() for p in dense.parameters())
    assert sum(p.numel() for p in model.parameters()) == parameter_count(removed_counts, original_count)
    return model


@torch.no_grad()
def verify_compaction(dense, model, channels, images):
    """An independent reference zeros discarded outputs *after* BN and GELU."""
    modes = [(module, module.training) for net in (dense, model) for module in net.modules()]
    masks = []
    for i, stage in enumerate(dense.stages):
        for kernel in (9, 15):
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
                    compact_parameters=sum(p.numel() for p in model.parameters()))
    finally:
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        for hook in masks:
            hook.remove()
        for module, training in modes:
            module.training = training

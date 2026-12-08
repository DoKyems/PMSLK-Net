"""Selective 50/70 magnitude pruning and fixed-mask retraining helpers."""

def target_masks(m):
    import torch
    return {f'{name}.weight': layer for name, layer in m.named_modules()
            if name.startswith('stages.') and isinstance(layer, torch.nn.Conv2d)
            and layer.kernel_size in ((9, 9), (15, 15))}

def prune_5070(m):
    import torch.nn.utils.prune as prune
    masks = {}
    targets = target_masks(m)
    if len(targets) != 6:
        raise ValueError('Expected six stage large-kernel tensors')
    for name, layer in targets.items():
        prune.l1_unstructured(layer, 'weight', amount={9: 0.5, 15: 0.7}[layer.kernel_size[0]])
        masks[name] = layer.weight_mask.detach().bool().clone()
        prune.remove(layer, 'weight')
    validate_masks(m, masks)
    return masks

def validate_masks(m, masks):
    import torch
    targets = target_masks(m)
    if set(targets) != set(masks) or len(masks) != 6:
        raise ValueError('Mask key set differs from canonical six large-kernel tensors')
    for name, layer in targets.items():
        keep = masks[name]
        amount = {9: 0.5, 15: 0.7}[layer.kernel_size[0]]
        if (keep.dtype != torch.bool or keep.shape != layer.weight.shape
                or keep.numel() - int(keep.count_nonzero()) != round(amount * keep.numel())):
            raise ValueError(f'Wrong 50/70 mask count or shape: {name}')
        if bool(layer.weight.detach()[~keep.to(layer.weight.device)].count_nonzero()):
            raise ValueError(f'Masked coordinates regrew: {name}')

class FixedMasks:
    def __init__(self, m, masks):
        self.model = m
        params = dict(m.named_parameters())
        self.masks = {name: keep.to(params[name].device).bool().clone() for name, keep in masks.items()}
        validate_masks(m, self.masks)
        self.hooks = [params[name].register_hook(lambda grad, mask=keep: grad * mask)
                      for name, keep in self.masks.items()]

    def apply(self):
        import torch
        params = dict(self.model.named_parameters())
        with torch.no_grad():
            for name, keep in self.masks.items():
                params[name].mul_(keep)

    def close(self):
        for hook in self.hooks:
            hook.remove()

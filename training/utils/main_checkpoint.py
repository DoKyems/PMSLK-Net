"""Checkpoint and fixed-mask validation for manuscript experiments."""
from pathlib import Path
import hashlib
import json
import pickle
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import torch
from models import get_mslknet
from utils.checkpointing import (
    load_pruning_masks,
    pruning_mask_path,
    resolve_project_path,
    validate_checkpoint_metadata,
)
from utils.runtime import require_validated_runtime

PROTOCOL=json.loads((ROOT/'configs/submission_protocol.json').read_text(encoding='utf-8'))
BASE=ROOT/'outputs/brisc2025/checkpoints'
CHECKPOINT_ISSUES = {}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def validate_main_masks(checkpoint, network, *, seed, ratio_label):
    """Validate the exact source masks against pruned or retrained weights."""
    masks = load_pruning_masks(
        checkpoint, network, expected_model_name='MSLKNet', expected_seed=seed,
        expected_dataset_name=PROTOCOL['dataset_name'],
        expected_dataset_fingerprint=PROTOCOL['dataset_fingerprint'],
        expected_ratio_label=ratio_label,
        expected_architecture_variant=PROTOCOL['architecture_variant'],
    )
    targets = {
        name+'.weight': module for name, module in network.named_modules()
        if isinstance(module, torch.nn.Conv2d)
        and module.kernel_size in ((9, 9), (15, 15))
    }
    if len(targets) != 6 or not all(name.startswith('stages.') for name in targets):
        raise ValueError('Main architecture must have exactly six stage pruning targets')
    if set(masks) != set(targets):
        raise ValueError('Main pruning masks must cover exactly the six stage 9x9/15x15 tensors')
    ratio9, ratio15 = (int(value) / 100 for value in ratio_label.rstrip('%').split('_'))
    for name, mask in masks.items():
        if not bool(((mask == 0) | (mask == 1)).all()):
            raise ValueError(f'Pruning mask is not binary: {name}')
        ratio = ratio9 if targets[name].kernel_size == (9, 9) else ratio15
        if int((mask == 0).sum()) != round(mask.numel() * ratio):
            raise ValueError(f'Pruning-mask ratio mismatch: {name}')


def checkpoint_status(path, metadata, model, seed, *, stage='trained', ratio_label=None):
    """Classify reuse with the pipeline's full metadata and main-mask contract."""
    path, metadata = Path(path), Path(metadata)
    CHECKPOINT_ISSUES.pop(str(path), None)
    required = [path, metadata]
    if stage in ('trained', 'retrained'):
        required.append(path.parent / 'train_val_metrics.pt')
    elif stage == 'pruned':
        required.append(Path(pruning_mask_path(path)))
    else:
        raise ValueError(f'Unknown checkpoint stage: {stage}')
    if not any(item.exists() for item in required):
        return 'missing'
    missing = [str(item) for item in required if not item.is_file()]
    if missing:
        CHECKPOINT_ISSUES[str(path)] = 'Missing required artifacts: '+', '.join(missing)
        return 'incomplete'
    try:
        if stage != 'trained' and ratio_label is None:
            raise ValueError('Sparse artifact reuse requires an explicit expected ratio')
        expected = dict(
            expected_model_name=model, expected_seed=seed,
            expected_dataset_name=PROTOCOL['dataset_name'],
            expected_dataset_fingerprint=PROTOCOL['dataset_fingerprint'],
            expected_ratio_label=ratio_label,
            expected_architecture_variant=PROTOCOL['architecture_variant'] if model == 'MSLKNet' else None,
        )
        record = validate_checkpoint_metadata(path, metadata, **expected)
        if stage in ('trained', 'retrained') and record.get('run_status') not in (None, 'completed'):
            raise ValueError(f"Checkpoint run is not completed: {record.get('run_status')}")
        if model == 'MSLKNet':
            network = get_mslknet().eval()
            state = torch.load(path, map_location='cpu', weights_only=True)
            if any(not bool(torch.isfinite(value).all()) for value in state.values()
                   if isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex())):
                raise ValueError('Main checkpoint contains non-finite state tensors')
            network.load_state_dict(state, strict=True)
            if stage == 'pruned':
                if not record.get('source_checkpoint') or not record.get('pruning_mask_sha256'):
                    raise ValueError('Pruned main checkpoint requires dense-source and mask provenance')
                dense = resolve_project_path(record['source_checkpoint'])
                validate_checkpoint_metadata(
                    dense, dense.parent/'training_metadata.json',
                    **{**expected, 'expected_ratio_label': None},
                )
                validate_main_masks(path, network, seed=seed, ratio_label=ratio_label)
            elif stage == 'retrained':
                if not record.get('source_pruned_checkpoint') or not record.get('source_pruning_mask'):
                    raise ValueError('Retrained main checkpoint requires source-checkpoint and mask provenance')
                pruned = resolve_project_path(record['source_pruned_checkpoint'])
                if resolve_project_path(record['source_pruning_mask']) != Path(pruning_mask_path(pruned)).resolve():
                    raise ValueError('Retraining must use the source pruned checkpoint mask')
                source_status = checkpoint_status(
                    pruned, Path(str(pruned)+'.metadata.json'), model, seed,
                    stage='pruned', ratio_label=ratio_label,
                )
                if source_status != 'reusable':
                    raise ValueError(f'Source pruned checkpoint is {source_status}: {pruned}')
                validate_main_masks(pruned, network, seed=seed, ratio_label=ratio_label)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        CHECKPOINT_ISSUES[str(path)] = f'{type(exc).__name__}: {exc}'
        return 'invalid'
    return 'reusable'


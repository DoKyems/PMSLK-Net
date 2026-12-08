"""Fail-closed contract for the fixed, full-data main-model submission queue.

This supplements checkpoint byte/runtime/mask verification; it does not replace it.
No training, output writes, or historical-source imports occur here.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT_AUDIT = 'audit/source_reviews/desktop_cleaned_copied_data_audit.json'
SPLIT_MEMBERSHIP = 'audit/source_reviews/desktop_cleaned_reconstructed_split.csv'
CANONICAL_SEEDS = [1, 10, 11, 100, 110]
CANONICAL_RATIOS = [[20, 40], [30, 50], [40, 60], [50, 70], [50, 80], [60, 80], [60, 90], [70, 90],
                    [80, 90], [89, 96], [95, 98], [97, 99]]


def _require(condition, message):
    if not condition:
        raise ValueError('Main submission contract: ' + message)


def _equal(record, expected, context):
    for name, value in expected.items():
        _require(record.get(name) == value,
                 f'{context}.{name}: expected {value!r}, found {record.get(name)!r}')


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def validate_config_values(protocol, dense, retrain):
    """Validate dictionaries, so protocol drift can be tested without data/GPU."""
    _equal(protocol, {
        'main_model': 'MSLKNet', 'training_seeds': CANONICAL_SEEDS,
        'pruning_ratios_percent': CANONICAL_RATIOS,
        'architecture_variant': 'rgb_single_3x3_stride2_stage1_v1',
        'total_parameters': 10845028, 'split_seed': 42,
        'checkpoint_selection': 'lowest raw validation loss',
        'early_stopping': 'five-epoch moving average validation loss, patience 10',
        'precision': 'AMP FP16 training with FP32 master parameters; FP32 validation/test',
    }, 'protocol')
    _equal(protocol['dense_training'], {
        'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0,
        'batch_size': 64, 'max_epochs': 500,
    }, 'protocol.dense_training')
    _equal(protocol['retraining'], {
        'optimizer': 'new AdamW', 'learning_rate': 0.0001,
        'weight_decay': 0, 'fixed_masks': True,
    }, 'protocol.retraining')
    common = {
        'dataset_name': protocol['dataset_name'],
        'dataset_fingerprint': protocol['dataset_fingerprint'],
        'split_seed': protocol['split_seed'], 'batch_size': 64, 'epochs': 500,
        'weight_decay': 0, 'use_amp': True, 'amp_init_scale': 128.0,
        'num_classes': 4,
    }
    for label, values, learning_rate in [('dense', dense, 0.001), ('retrain', retrain, 0.0001)]:
        _equal(values, {**common, 'learning_rate': learning_rate}, label)
        _require(tuple(values.get('image_size', ())) == (224, 224), f'{label}.image_size')
        _require(tuple(values.get('class_names', ())) == ('glioma', 'meningioma', 'no_tumor', 'pituitary'),
                 f'{label}.class_names')
        _require(not values.get('val_dir'), f'{label}: unexpected predefined validation directory')
        for field in ('train_fraction', 'val_fraction'):
            _require(values.get(field, 1.0) == 1.0, f'{label}.{field} must be full data')
        _require(values.get('subset_seed', 42) == 42, f'{label}.subset_seed')


def validate_loader_values(record, protocol, current_fingerprint):
    _equal(record, {
        'dataset_name': protocol['dataset_name'],
        'dataset_fingerprint': protocol['dataset_fingerprint'],
        'split_seed': 42, 'subset_seed': 42, 'train_fraction': 1.0, 'val_fraction': 1.0,
        'split_source': 'stratified_train_split',
        'full_train_samples': protocol['train_images'],
        'selected_train_samples': protocol['train_images'],
        'full_validation_samples': protocol['validation_images'],
        'selected_validation_samples': protocol['validation_images'],
        'split_fingerprint': current_fingerprint,
        'selected_split_fingerprint': current_fingerprint,
        'class_to_idx': {'glioma': 0, 'meningioma': 1, 'no_tumor': 2, 'pituitary': 3},
    }, 'loader')


def validate_record_values(record, protocol, loader, allowed_split_hashes, *, seed, stage):
    """Validate historical/current metadata against actual current membership."""
    _require(stage in ('trained', 'retrained'), f'Unsupported stage {stage}')
    _equal(record, {
        'model_name': 'MSLKNet', 'architecture_variant': protocol['architecture_variant'],
        'dataset_name': protocol['dataset_name'], 'dataset_fingerprint': protocol['dataset_fingerprint'],
        'seed': seed, 'loader_seed': seed, 'split_seed': 42, 'subset_seed': 42,
        'train_fraction': 1.0, 'val_fraction': 1.0,
        'split_source': 'stratified_train_split', 'batch_size': 64, 'epochs': 500,
        'learning_rate': 0.001 if stage == 'trained' else 0.0001, 'weight_decay': 0,
        'amp_requested': True, 'amp_enabled': True, 'training_autocast_dtype': 'float16',
        'master_parameter_dtype': 'float32', 'validation_test_dtype': 'float32',
        'grad_scaler_initial_scale': 128.0,
    }, f'{stage}.seed_{seed}')
    for field in ('split_fingerprint', 'selected_split_fingerprint'):
        _require(record.get(field) in allowed_split_hashes, f'{stage} {field} is not a verified membership')
    for field in ('class_to_idx', 'selected_train_samples', 'selected_validation_samples',
                  'full_train_samples', 'full_validation_samples', 'selected_train_class_counts',
                  'selected_validation_class_counts'):
        _equal(record, {field: loader[field]}, f'{stage}.seed_{seed}')
    if stage == 'trained':
        _equal(record, {'initialization_policy': 'architecture_native_from_scratch',
                        'pretrained_weights': False}, 'dense initialization')
    if 'optimizer' in record:
        _require(record['optimizer'] == 'AdamW', f'{stage} optimizer is not AdamW')
    for status_field in ('run_status', 'status', 'training_status'):
        if status_field in record:
            _require(record[status_field] == 'completed', f'{stage} is not completed: {status_field}')
    _require(record.get('successful_optimizer_steps', 0) > 0, f'{stage} has no successful updates')
    for field in ('best_validation_loss', 'best_validation_accuracy'):
        _require(math.isfinite(float(record.get(field, float('nan')))), f'{stage} nonfinite {field}')


def validate_history_values(history, record):
    values = {}
    for name in ('train_loss', 'val_loss', 'train_acc', 'val_acc'):
        raw = history.get(name)
        _require(isinstance(raw, (list, tuple)) and bool(raw), f'Missing/empty {name} history')
        values[name] = [float(value) for value in raw]
        _require(all(math.isfinite(value) for value in values[name]), f'Nonfinite {name} history')
        _require(all(value >= 0 for value in values[name]), f'Negative {name} history')
        if name.endswith('_acc'):
            _require(all(value <= 1 for value in values[name]), f'Out-of-range {name} history')
    length = len(values['val_loss'])
    _require(all(len(items) == length for items in values.values()), 'History lengths differ')
    _require(length == record.get('epochs_completed') and 0 < length <= record['epochs'], 'Epoch history mismatch')
    best = min(range(length), key=values['val_loss'].__getitem__)
    _require(record.get('best_epoch') == best + 1, 'Checkpoint-selection epoch differs from raw validation minimum')
    for key, value in [('best_validation_loss', values['val_loss'][best]),
                       ('best_validation_accuracy', values['val_acc'][best])]:
        _require(math.isclose(float(record[key]), value, rel_tol=0, abs_tol=1e-12), f'History disagrees with {key}')


def _optimizer_source_contract(path):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    optimizer_assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                             and any(isinstance(target, ast.Name) and target.id == 'optimizer' for target in node.targets)]
    calls = [node.value for node in optimizer_assignments]
    _require(len(calls) == 1, f'{path.name}: expected one fresh optimizer constructor')
    call = calls[0]
    _require(isinstance(call, ast.Call) and ast.unparse(call.func) == 'optim.AdamW', f'{path.name}: expected fresh AdamW')
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}
    _require(keywords == {'lr': 'config.learning_rate', 'weight_decay': 'config.weight_decay'},
             f'{path.name}: optimizer options changed')


def _verify_split_membership(train_loader, val_loader, audit):
    expected = {}
    with (ROOT / SPLIT_MEMBERSHIP).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            identity = (row['role'], row['relative_path'], int(row['class_idx']))
            _require(identity not in expected, 'Duplicate entry in audited split membership')
            expected[identity] = row['file_sha256']
    observed = {}
    for role, loader in [('train', train_loader), ('validation', val_loader)]:
        subset = loader.dataset
        dataset = subset.dataset
        for index in subset.indices:
            path, target = dataset.samples[int(index)]
            relative = Path(path).resolve().relative_to(Path(dataset.root).resolve()).as_posix()
            observed[(role, relative, int(target))] = _sha(path)
    _require(observed == expected, 'Actual split membership/file contents differ from independent audited split CSV')
    _require(audit['fingerprint_matches'] is True, 'Split migration audit did not verify dataset fingerprint')


def validate_main_submission_contract(check_existing=True):
    """Return a JSON-serializable success report or raise before any experiment.

    The planner must additionally run its byte/runtime/mask verifier. Historical
    absent optimizer/early-stopping metadata are disclosed, not fabricated.
    """
    from configs import brisc2025 as dense_config, retraining as retrain_config
    from models import get_mslknet
    from tools import train, retrain
    import numpy as np
    import torch

    protocol = _read(ROOT / 'configs/submission_protocol.json')
    validate_config_values(protocol, vars(dense_config), vars(retrain_config))
    _require(Path(dense_config.output_root).resolve() == ROOT / 'outputs/brisc2025', 'Output-root override is incompatible with fixed queue')
    for config in (dense_config, retrain_config):
        _require(Path(config.train_dir).resolve() == ROOT / 'data/brisc2025/cleaned_test_dedup_v2/classification_task/train', 'Wrong copied train root')
        _require(Path(config.test_dir).resolve() == ROOT / 'data/brisc2025/cleaned_test_dedup_v2/classification_task/test', 'Wrong copied test root')
    for name in ('train.py', 'retrain.py'):
        _optimizer_source_contract(ROOT / 'tools' / name)
    _require(retrain.EARLY_STOPPING_PATIENCE == 10 and retrain.EARLY_STOPPING_WINDOW == 5, 'Retraining early-stopping changed')
    model = get_mslknet()
    _require(model.architecture_variant == protocol['architecture_variant'], 'Wrong active main architecture')
    _require(sum(parameter.numel() for parameter in model.parameters()) == protocol['total_parameters'], 'Main parameter count changed')
    _require(tuple(model.stem[0].kernel_size) == (3, 3) and tuple(model.stem[0].stride) == (2, 2), 'Main stem changed')
    audit = _read(ROOT / SPLIT_AUDIT)
    _equal(audit, {'computed_dataset_fingerprint': protocol['dataset_fingerprint'],
                   'recorded_dataset_fingerprint': protocol['dataset_fingerprint']}, 'independent split audit')
    current = audit['fingerprint_candidates']['relative']
    legacy = audit['fingerprint_candidates']['relative_no_bytes']
    train_loader, val_loader, loader = train.get_loaders(loader_seed=1, return_metadata=True, dataset_config=retrain_config)
    validate_loader_values(loader, protocol, current)
    _verify_split_membership(train_loader, val_loader, audit)
    checked = []
    if check_existing:
        main = ROOT / 'outputs/brisc2025/checkpoints/proposed_model/MSLKNet'
        for seed in protocol['training_seeds']:
            dense_path = main / f'trained/seed_{seed}/training_metadata.json'
            _require(dense_path.is_file(), f'Existing dense source missing: seed {seed}; queue must not train replacement dense models')
            paths = [(dense_path, 'trained')]
            for ratio9, ratio15 in protocol['pruning_ratios_percent']:
                path = main / f'retrained/{ratio9}_{ratio15}%/seed_{seed}/retraining_metadata.json'
                if path.is_file():
                    paths.append((path, 'retrained'))
            for path, stage in paths:
                record = _read(path)
                validate_record_values(record, protocol, loader, {legacy, current}, seed=seed, stage=stage)
                if stage == 'retrained':
                    _require(record['ratio_label'] == path.parent.parent.name, 'Retraining ratio/path mismatch')
                    pair = [round(record['ratio_9x9'] * 100), round(record['ratio_15x15'] * 100)]
                    _require(pair in protocol['pruning_ratios_percent'], 'Off-protocol retraining ratio')
                    _require(record['ratio_label'] == f'{pair[0]}_{pair[1]}%', 'Retraining ratio fields mismatch')
                with torch.serialization.safe_globals([
                    np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType,
                    np.dtypes.Float32DType, np.dtypes.Int64DType,
                ]):
                    history = torch.load(path.parent / 'train_val_metrics.pt', map_location='cpu', weights_only=True)
                validate_history_values(history, record)
                checked.append({'metadata': path.relative_to(ROOT).as_posix(), 'metadata_sha256': _sha(path),
                                'history_sha256': _sha(path.parent / 'train_val_metrics.pt'), 'stage': stage, 'seed': seed})
    return {
        'status': 'passed', 'scope': 'canonical full-data MSLKNet only; no baseline training',
        'training_started': False, 'protocol_sha256': _sha(ROOT / 'configs/submission_protocol.json'),
        'current_split_fingerprint': current, 'verified_legacy_split_fingerprint': legacy,
        'split_migration_evidence': SPLIT_AUDIT, 'membership_evidence': SPLIT_MEMBERSHIP,
        'existing_histories_checked': len(checked), 'existing': checked,
        'optimizer_contract': 'Active dense/retrain fresh AdamW constructor and config verified; historical metadata lacks optimizer identity',
        'historical_source_limit': 'Compatible historical weights/settings are reused; exact historical training source and absent termination metadata are not reconstructed as facts.',
    }

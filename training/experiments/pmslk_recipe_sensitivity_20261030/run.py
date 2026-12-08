"""Sealed PMSLK-Net recipe sensitivity: scratch dense -> fixed 50/70 -> retraining."""
from __future__ import annotations
import argparse
import csv
import gc
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
sys.path.insert(0, str(ROOT))
import support as s
from snapshot.model import get_mslknet

EXPERIMENT = 'pmslk_recipe_sensitivity_20261030'
NAMES = ['pmslk__adamw_lr1e4', 'pmslk__sgd_lr1e1', 'pmslk__sgd_lr1e2']
SEEDS = [1, 10, 11, 100, 110]
ARCHITECTURE = 'rgb_single_3x3_stride2_stage1_v1'
PARAMETERS = 10845028
STOP = {'enabled': True, 'monitor': 'val_loss', 'mode': 'min',
        'patience': 10, 'min_delta': 0.0, 'window': 5}
SELECT = {'monitor': 'val_loss', 'mode': 'min', 'min_delta': 0.0}

def validate_config(c):
    if (c['experiment_id'] != EXPERIMENT or list(c['models']) != NAMES
            or c['priority_order'] != NAMES or c['common']['seeds'] != SEEDS
            or c['total_pipelines'] != 15 or c['new_training_stages'] != 30
            or c['pruning'] != {'9': 0.5, '15': 0.7}):
        raise ValueError('Unexpected experiment scope or pruning ratios')
    expected = {'num_workers': 0, 'drop_last': False, 'input_size': 224,
                'pretrained': False, 'amp_init_scale': 128.0,
                'validation_precision': 'float32', 'criterion': 'cross_entropy',
                'label_smoothing': 0.0, 'ema': False, 'automatic_retry': False}
    if any(c['common'].get(k) != v for k, v in expected.items()):
        raise ValueError('Unsupported common protocol')
    for name, spec in [*c['models'].items(), ('retrained', c['retraining'])]:
        expected = {'factory': 'pmslk_net', 'epochs': 500, 'training_precision': 'float16',
                    'drop_path_rate': None, 'clip_grad_norm': None, 'decay_policy': 'all_parameters',
                    'early_stopping': STOP, 'checkpoint_selection': SELECT}
        if any(spec.get(k) != v for k, v in expected.items()):
            raise ValueError(f'Unsupported stage protocol: {name}')
        if spec['batch_size'] not in (32, 64):
            raise ValueError('Only explicit hardware-verified physical batch32 or64 is supported')
        if name in ('pmslk__adamw_lr1e4', 'retrained'):
            if (spec['optimizer'] != 'adamw' or spec['lr'] != 1e-4 or spec['weight_decay'] != 0
                    or spec['betas'] != [0.9, 0.999] or spec['eps'] != 1e-8
                    or spec['schedule']['kind'] != 'constant'):
                raise ValueError('AdamW setting differs from the frozen design')
        else:
            lr = 0.1 if name == 'pmslk__sgd_lr1e1' else 0.01
            if (spec['optimizer'] != 'sgd' or spec['lr'] != lr or spec['momentum'] != 0.9
                    or spec['nesterov'] is not True or spec.get('dampening', 0) != 0
                    or spec['weight_decay'] != 1e-4):
                raise ValueError('SGD setting differs from the frozen design')
            schedule = spec['schedule']
            if any(schedule.get(k) != v for k, v in {
                'kind': 'plateau', 'monitor': 'val_loss', 'mode': 'min', 'factor': 0.1,
                'patience': 3, 'threshold': 0.0, 'threshold_mode': 'abs',
                'min_lr': 1e-6}.items()):
                raise ValueError('Plateau policy changed')
        if spec['schedule']['warmup_epochs'] != 0:
            raise ValueError('This design has no warmup')

def verify_integrity(check_images=False, include_test=False):
    for relative, expected in s.read(ROOT / 'provenance/seal.json').items():
        if s.sha(s.inside(ROOT / relative)) != expected:
            raise ValueError(f'Frozen experiment bytes changed: {relative}')
    for package, version in s.read(ROOT / 'provenance/runtime.json').items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f'Runtime changed: {package}')
    config = s.read(ROOT / 'experiment.json')
    validate_config(config)
    contract = s.read(ROOT / 'data/contract.json')
    s.validate_manifest_rows(s.rows('development.csv'), s.rows('test.csv'), contract)
    if check_images:
        for row in s.rows('development.csv') + (s.rows('test.csv') if include_test else []):
            if s.sha(s.data_path(row, contract)) != row['file_sha256']:
                raise ValueError(f'Image changed: {row["relative_path"]}')
    return config, contract

def model():
    m = get_mslknet(num_classes=4, layers=[1, 1, 1])
    if sum(p.numel() for p in m.parameters()) != PARAMETERS or m.architecture_variant != ARCHITECTURE:
        raise ValueError('Canonical architecture mismatch')
    return m

def identity(c, name, seed, stage):
    if name not in NAMES or seed not in SEEDS or stage not in ('dense', 'pruned', 'retrained'):
        raise ValueError('Unknown recipe, seed, or pipeline stage')
    return {'experiment': EXPERIMENT, 'recipe': name, 'seed': seed, 'stage': stage,
            'recipe_sha256': s.digest({'dense': c['models'][name], 'retraining': c['retraining'],
                                       'common': c['common'], 'pruning': c['pruning']}),
            'seal_sha256': s.sha(ROOT / 'provenance/seal.json'),
            'development_manifest_sha256': s.sha(ROOT / 'data/development.csv'),
            'architecture_variant': ARCHITECTURE}

def folder(name, seed, stage):
    if name not in NAMES or seed not in SEEDS or stage not in ('dense', 'pruned', 'retrained'):
        raise ValueError('Unsafe pipeline path')
    return s.inside(ROOT / 'outputs/training' / name / f'seed_{seed}' / stage)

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

def payload(m, ident, epoch, validation, masks=None, source=None):
    return {**ident, 'epoch': epoch, 'validation': {k: float(validation[k]) for k in ('loss', 'accuracy')},
            'state_dict': {k: v.detach().cpu().clone() for k, v in m.state_dict().items()},
            'masks': {k: v.detach().cpu().clone() for k, v in masks.items()} if masks is not None else None,
            'source': source,
            'purpose': 'Selected weights; no optimizer/RNG resume, no stage relabeling'}

def complete(c, name, seed, stage):
    import torch
    path = folder(name, seed, stage)
    if not path.exists():
        return None
    status = s.read(path / 'status.json')
    expected = identity(c, name, seed, stage)
    if any(status.get(k) != v for k, v in expected.items()) or status.get('state') != 'completed':
        raise RuntimeError(f'Incomplete/failed or mismatched stage requires explicit recovery: {path}')
    if s.sha(path / 'best.pt') != status['checkpoint_sha256']:
        raise ValueError('Completed checkpoint bytes changed')
    saved = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
    if any(saved.get(k) != v for k, v in expected.items()):
        raise ValueError('Checkpoint identity differs from stage metadata')
    if stage == 'dense':
        if saved.get('masks') is not None or saved.get('source') is not None:
            raise ValueError('Dense stage must start from scratch without masks')
    else:
        parent = 'dense' if stage == 'pruned' else 'pruned'
        parent_path = folder(name, seed, parent)
        source = {'stage': parent, 'checkpoint_sha256': s.sha(parent_path / 'best.pt'),
                  'status_sha256': s.sha(parent_path / 'status.json')}
        if saved.get('source') != source or status.get('source') != source:
            raise ValueError('Pipeline source artifact chain changed')
        if saved.get('masks') is None:
            raise ValueError('Missing immutable pruning masks')
        if stage == 'retrained':
            original = torch.load(parent_path / 'best.pt', map_location='cpu', weights_only=True)['masks']
            if set(original) != set(saved['masks']) or any(not torch.equal(v, saved['masks'][k]) for k, v in original.items()):
                raise ValueError('Retraining mask changed')
    if stage != 'pruned':
        if s.sha(path / 'history.csv') != status['history_sha256']:
            raise ValueError('History bytes changed')
        with (path / 'history.csv').open(encoding='utf-8', newline='') as f:
            history = list(csv.DictReader(f))
        if not history or [int(r['epoch']) for r in history] != list(range(1, status['epoch'] + 1)):
            raise ValueError('Incomplete epoch history')
        if any(not math.isfinite(float(r['val_loss'])) for r in history):
            raise ValueError('Non-finite history')
        best = min(history, key=lambda r: float(r['val_loss']))
        if (int(best['epoch']) != status['best_epoch'] or float(best['val_loss']) != status['best_val_loss']
                or saved['epoch'] != status['best_epoch'] or saved['validation']['loss'] != status['best_val_loss']):
            raise ValueError('Checkpoint is not earliest minimum raw validation loss')
    return status

def require_device(wait=False):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; no precision or device fallback')
    while torch.cuda.mem_get_info()[0] < 12 * 1024**3:
        if not wait:
            raise RuntimeError('PMSLK-Net requires 12GiB free GPU headroom before allocation')
        s.atomic_json(ROOT / 'outputs/queue_status.json', {'state': 'waiting_for_gpu', 'pid': os.getpid(), 'checked_unix': time.time()})
        time.sleep(30)
    return torch.device('cuda')

def preflight(c, contract, name, device, attempt='attempt_1'):
    import torch
    from snapshot.utils.amp import autocast_context, make_grad_scaler, backward_and_step
    if not attempt or any(ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for ch in attempt):
        raise ValueError('Unsafe preflight attempt name')
    path = s.inside(ROOT / 'outputs/preflight' / attempt / name)
    s.require_fresh_run(path)
    path.mkdir(parents=True)
    status = {'recipe': name, 'seal_sha256': s.sha(ROOT / 'provenance/seal.json'),
              'state': 'running', 'checks': [], 'purpose': 'Disposable hardware/numerical check, no trained checkpoint'}
    s.atomic_json(path / 'status.json', status)
    m = fixed = opt = None
    try:
        s.set_seed(1)
        m = model().to(device)
        training = [r for r in s.rows('development.csv') if r['role'] == 'train']
        validation = [r for r in s.rows('development.csv') if r['role'] == 'validation']
        for stage, spec in [('dense', c['models'][name]), ('retrained', c['retraining'])]:
            if stage == 'retrained':
                fixed = FixedMasks(m, prune_5070(m))
            opt = s.build_optimizer(m, spec, spec['lr'])
            scaler = make_grad_scaler(device, True, 128.0)
            torch.cuda.reset_peak_memory_stats(device)
            partial = len(training) % spec['batch_size']
            for kind, samples in [('full', training[:spec['batch_size']]), ('partial', training[-partial:])]:
                if not partial:
                    raise ValueError('Expected final partial batch')
                x, y = next(iter(s.make_loader(samples, contract, len(samples), 1, False)))
                x, y = x.to(device), y.to(device)
                m.train()
                for skipped in range(32):
                    opt.zero_grad(set_to_none=True)
                    with autocast_context(device, True):
                        logits = m(x)
                        loss = torch.nn.functional.cross_entropy(logits, y)
                    s.require_finite(logits, 'preflight logits'); s.require_finite(loss, 'preflight loss')
                    step = backward_and_step(loss, opt, scaler)
                    if step.succeeded:
                        if fixed:
                            fixed.apply()
                        break
                else:
                    raise FloatingPointError('No successful preflight update')
                s.check_state(m, opt)
                if fixed:
                    validate_masks(m, fixed.masks)
                status['checks'].append({'stage': stage, 'kind': kind, 'batch_size': len(y),
                    'successful_optimizer_updates': 1, 'amp_skips': skipped,
                    'peak_allocated_bytes': torch.cuda.max_memory_allocated(device)})
                s.atomic_json(path / 'status.json', status)
                del x, y, logits, loss
            metrics = s.evaluate_loader(m, s.make_loader(validation[:spec['batch_size']], contract, spec['batch_size'], 1, False), device)
            status[stage + '_fp32_validation_loss'] = metrics['loss']
        status.update(state='completed', fp32_validation_passed=True, finished_unix=time.time())
        s.atomic_json(path / 'status.json', status)
    except BaseException as exc:
        status.update(state='failed', error_type=type(exc).__name__, error=str(exc))
        s.atomic_json(path / 'status.json', status)
        raise
    finally:
        if fixed:
            fixed.close()
        del m, fixed, opt
        gc.collect(); torch.cuda.empty_cache()

def require_preflight(name):
    config = s.read(ROOT / 'experiment.json')
    sizes = {'dense': config['models'][name]['batch_size'], 'retrained': config['retraining']['batch_size']}
    for path in sorted((ROOT / 'outputs/preflight').glob(f'*/{name}/status.json'), reverse=True):
        status = s.read(path)
        if (status.get('state') == 'completed' and status.get('seal_sha256') == s.sha(ROOT / 'provenance/seal.json')
                and status.get('fp32_validation_passed') is True
                and [(x['stage'], x['kind'], x['successful_optimizer_updates']) for x in status['checks']]
                    == [('dense', 'full', 1), ('dense', 'partial', 1), ('retrained', 'full', 1), ('retrained', 'partial', 1)]
                and all(x['batch_size'] == (sizes[x['stage']] if x['kind'] == 'full' else 3969 % sizes[x['stage']])
                        for x in status['checks'])):
            return {'path': str(path.relative_to(ROOT)), 'sha256': s.sha(path)}
    raise RuntimeError(f'Current sealed dense/retrained full/partial preflight required: {name}')

def prune_stage(c, name, seed, device):
    import torch
    if complete(c, name, seed, 'pruned'):
        return
    if not complete(c, name, seed, 'dense'):
        raise RuntimeError('Dense stage must complete first')
    parent = folder(name, seed, 'dense')
    source = {'stage': 'dense', 'checkpoint_sha256': s.sha(parent / 'best.pt'), 'status_sha256': s.sha(parent / 'status.json')}
    path = folder(name, seed, 'pruned')
    s.require_fresh_run(path); path.mkdir(parents=True)
    ident = identity(c, name, seed, 'pruned')
    status = {**ident, 'source': source, 'state': 'running'}
    s.atomic_json(path / 'status.json', status)
    m = None
    try:
        saved = torch.load(parent / 'best.pt', map_location='cpu', weights_only=True)
        m = model().to(device)
        m.load_state_dict(saved['state_dict'], strict=True)
        masks = prune_5070(m)
        # Pruning is an untrained transform of the selected dense checkpoint; no metric is relabeled.
        pruned = payload(m, ident, 0, {'loss': 0., 'accuracy': 0.}, masks, source)
        pruned['validation'] = None
        pruned['purpose'] = 'Magnitude mask transform; no post-pruning validation or test score'
        s.atomic_checkpoint(path / 'best.pt', pruned)
        status.update(state='completed', checkpoint_sha256=s.sha(path / 'best.pt'),
                      mask_counts={k: {'total': v.numel(), 'retained': int(v.count_nonzero())} for k, v in masks.items()},
                      parameters=PARAMETERS, retained_parameter_positions=PARAMETERS-sum(v.numel()-int(v.count_nonzero()) for v in masks.values()),
                      finished_unix=time.time())
        s.atomic_json(path / 'status.json', status)
    except BaseException as exc:
        status.update(state='failed', error_type=type(exc).__name__, error=str(exc))
        s.atomic_json(path / 'status.json', status); raise
    finally:
        del m
        gc.collect(); torch.cuda.empty_cache()

def train_stage(c, contract, name, seed, stage, device):
    import torch
    from snapshot.utils.amp import autocast_context, make_grad_scaler, backward_and_step, amp_metadata
    if stage not in ('dense', 'retrained'):
        raise ValueError('Only dense and retrained stages optimize weights')
    if complete(c, name, seed, stage):
        return
    preflight_record = require_preflight(name)
    source = None
    if stage == 'retrained':
        if not complete(c, name, seed, 'pruned'):
            raise RuntimeError('Pruning must complete before retraining')
        parent = folder(name, seed, 'pruned')
        source = {'stage': 'pruned', 'checkpoint_sha256': s.sha(parent / 'best.pt'), 'status_sha256': s.sha(parent / 'status.json')}
    spec = c['models'][name] if stage == 'dense' else c['retraining']
    ident = identity(c, name, seed, stage)
    path = folder(name, seed, stage)
    s.require_fresh_run(path); path.mkdir(parents=True)
    status = {**ident, 'source': source, 'state': 'running', 'started_unix': time.time(),
              'spec': spec, 'epoch': 0, 'successful_optimizer_steps': 0, 'overflow_skipped_steps': 0,
              'preflight': preflight_record, 'gpu': torch.cuda.get_device_name(device),
              'initialization': 'native random scratch' if stage == 'dense' else 'selected dense checkpoint with fixed50/70 masks',
              'optimizer_initialization': 'fresh optimizer state', 'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
              'tf32_cudnn': torch.backends.cudnn.allow_tf32}
    s.atomic_json(path / 'status.json', status)
    m = opt = fixed = None
    try:
        s.set_seed(seed)
        m = model().to(device)
        if stage == 'retrained':
            saved = torch.load(parent / 'best.pt', map_location='cpu', weights_only=True)
            m.load_state_dict(saved['state_dict'], strict=True)
            fixed = FixedMasks(m, saved['masks'])
        opt = s.build_optimizer(m, spec, spec['lr'])
        scaler = make_grad_scaler(device, True, c['common']['amp_init_scale'])
        samples = s.rows('development.csv')
        train_loader = s.make_loader([r for r in samples if r['role'] == 'train'], contract, spec['batch_size'], seed, True)
        val_loader = s.make_loader([r for r in samples if r['role'] == 'validation'], contract, spec['batch_size'], seed, False)
        trajectory = s.learning_rate_schedule(spec, len(train_loader))
        scheduler = s.build_epoch_scheduler(opt, spec)
        stopper = s.make_stopper(spec)
        best, stopped = math.inf, False
        with (path / 'history.csv').open('x', encoding='utf-8', newline='') as f:
            fields = ['epoch', 'lr', 'lr_end', 'train_loss', 'train_accuracy', 'val_loss', 'val_accuracy',
                      'elapsed_seconds', 'successful_optimizer_steps', 'overflow_skipped_steps', 'grad_scaler_scale']
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            for epoch in range(spec['epochs']):
                start = time.monotonic(); total = correct = 0; running_loss = 0.
                before = status['successful_optimizer_steps']
                lr = s.apply_learning_rate(opt, spec, trajectory, epoch, 0, len(train_loader))
                m.train()
                for batch_index, (x, y) in enumerate(train_loader):
                    s.apply_learning_rate(opt, spec, trajectory, epoch, batch_index, len(train_loader))
                    x, y = x.to(device), y.to(device)
                    opt.zero_grad(set_to_none=True)
                    with autocast_context(device, True):
                        logits = m(x); loss = torch.nn.functional.cross_entropy(logits, y)
                    s.require_finite(logits, 'training logits'); s.require_finite(loss, 'training loss')
                    step = backward_and_step(loss, opt, scaler)
                    if step.succeeded:
                        status['successful_optimizer_steps'] += 1
                        if fixed:
                            fixed.apply()
                    else:
                        status['overflow_skipped_steps'] += 1
                    total += len(y); running_loss += loss.item() * len(y)
                    correct += int((logits.argmax(1) == y).sum())
                if status['successful_optimizer_steps'] == before:
                    raise FloatingPointError('No successful optimizer update in epoch')
                s.check_state(m, opt)
                if fixed:
                    validate_masks(m, fixed.masks)
                val = s.evaluate_loader(m, val_loader, device)
                row = dict(epoch=epoch+1, lr=lr, lr_end=opt.param_groups[0]['lr'],
                    train_loss=running_loss/total, train_accuracy=correct/total,
                    val_loss=val['loss'], val_accuracy=val['accuracy'], elapsed_seconds=time.monotonic()-start,
                    successful_optimizer_steps=status['successful_optimizer_steps'],
                    overflow_skipped_steps=status['overflow_skipped_steps'], grad_scaler_scale=float(scaler.get_scale()))
                if not all(math.isfinite(v) for v in row.values()):
                    raise FloatingPointError('Non-finite epoch metrics')
                writer.writerow(row); f.flush()
                if val['loss'] < best:
                    best = val['loss']
                    s.atomic_checkpoint(path / 'best.pt', payload(m, ident, epoch+1, val, fixed.masks if fixed else None, source))
                    status.update(best_epoch=epoch+1, best_val_loss=best, best_val_accuracy=val['accuracy'],
                                  checkpoint_sha256=s.sha(path / 'best.pt'))
                s.step_epoch_scheduler(scheduler, spec, epoch, val)
                stopped = stopper.update(val)
                status.update(epoch=epoch+1, last_metrics=row, stopping_counter=stopper.bad,
                    stopping_moving_average=stopper.last_monitored_value,
                    precision_policy=amp_metadata(device, True, scaler, c['common']['amp_init_scale']))
                s.atomic_json(path / 'status.json', status)
                print(f'{name} seed={seed} {stage} ep={epoch+1} valCE={val["loss"]:.6f} valAcc={val["accuracy"]:.4f}', flush=True)
                if stopped:
                    break
        status.update(state='completed', finished_unix=time.time(), history_sha256=s.sha(path / 'history.csv'),
                      stop_reason='early_stopping' if stopped else 'max_epochs')
        s.atomic_json(path / 'status.json', status)
    except BaseException as exc:
        status.update(state='failed', error_type=type(exc).__name__, error=str(exc), failed_unix=time.time())
        s.atomic_json(path / 'status.json', status); raise
    finally:
        if fixed:
            fixed.close()
        del m, opt, fixed
        gc.collect(); torch.cuda.empty_cache()

def control_record():
    path = ROOT / 'provenance/original_control.json'
    record = s.read(path)
    if (record['id'] != 'original_adamw_lr1e3_50_70' or [r['seed'] for r in record['runs']] != SEEDS
            or record['development_manifest_sha256'] != s.sha(ROOT / 'data/development.csv')):
        raise ValueError('Original control identity or development membership changed')
    for run in record['runs']:
        if not math.isfinite(run['best_val_loss']) or run['best_val_loss'] < 0:
            raise ValueError('Invalid control validation loss')
        for kind in (key[:-5] for key in run if key.endswith('_path')):
            artifact = Path(run[kind + '_path']).resolve()
            if not artifact.is_relative_to(PROJECT.resolve()) or s.sha(artifact) != run[kind + '_sha256']:
                raise ValueError('Original control artifact bytes changed')
    if not math.isclose(sum(r['best_val_loss'] for r in record['runs'])/5, record['mean_val_loss'], abs_tol=1e-12, rel_tol=0):
        raise ValueError('Original mean validation loss mismatch')
    return record

def selection_payload(c):
    control = control_record()
    candidates = [{'id': control['id'], 'kind': 'preserved_original', 'mean_val_loss': control['mean_val_loss'], 'runs': control['runs']}]
    for name in NAMES:
        runs = []
        for seed in SEEDS:
            for stage in ('dense', 'pruned', 'retrained'):
                status = complete(c, name, seed, stage)
                if not status:
                    raise RuntimeError('All15 complete pipelines are required before selection/test')
            path = folder(name, seed, 'retrained')
            runs.append({'seed': seed, 'best_epoch': status['best_epoch'], 'best_val_loss': status['best_val_loss'],
                         'checkpoint_path': str(path / 'best.pt'), 'checkpoint_sha256': status['checkpoint_sha256'],
                         'history_sha256': status['history_sha256'], 'status_sha256': s.sha(path / 'status.json')})
        candidates.append({'id': name, 'kind': 'fresh_pipeline', 'mean_val_loss': sum(r['best_val_loss'] for r in runs)/5, 'runs': runs})
    selected = min(candidates, key=lambda r: r['mean_val_loss'])
    return {'experiment': EXPERIMENT, 'seal_sha256': s.sha(ROOT / 'provenance/seal.json'),
            'selection_metric': 'mean of five retrained minimum raw validation CE values',
            'tie_policy': 'original first then fixed recipe order', 'selected_id': selected['id'],
            'candidates': candidates, 'completed_new_pipelines': 15, 'completed_training_stages': 30}

def select(c):
    payload = selection_payload(c)
    path = ROOT / 'outputs/selection.json'
    if path.exists():
        if s.read(path) != payload:
            raise ValueError('Frozen validation-only selection differs')
        return payload
    s.atomic_json(path, payload)
    return payload

def evaluate(c, contract, device):
    import torch
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    path = ROOT / 'outputs/selection.json'
    expected = selection_payload(c)
    if not path.exists() or s.read(path) != expected:
        raise RuntimeError('Freeze validated recipe selection before new test predictions')
    test = s.rows('test.csv')
    for candidate in expected['candidates']:
        for record in candidate['runs']:
            out = s.inside(ROOT / 'outputs/test' / candidate['id'] / f'seed_{record["seed"]}')
            if out.exists():
                done = s.read(out / 'result.json')
                if (done.get('state') != 'completed' or done['selection_sha256'] != s.sha(path)
                        or done['checkpoint_sha256'] != record['checkpoint_sha256']
                        or done['predictions_sha256'] != s.sha(out / 'predictions.csv')):
                    raise RuntimeError('Existing test output is incomplete or changed')
                continue
            out.mkdir(parents=True)
            m = model().to(device)
            saved = torch.load(record['checkpoint_path'], map_location='cpu', weights_only=True)
            state = saved['state_dict'] if candidate['kind'] == 'fresh_pipeline' else saved
            m.load_state_dict(state, strict=True); s.check_state(m)
            observed = s.evaluate_loader(m, s.make_loader(test, contract, c['retraining']['batch_size'], record['seed'], False), device)
            with (out / 'predictions.csv').open('x', encoding='utf-8', newline='') as f:
                writer = csv.writer(f); writer.writerow(['relative_path', 'label', 'prediction', 'p0', 'p1', 'p2', 'p3'])
                for row, label, pred, probs in zip(test, observed['labels'], observed['predictions'], observed['probabilities']):
                    writer.writerow([row['relative_path'], label, pred, *probs])
            s.atomic_json(out / 'result.json', {'state': 'completed', 'experiment': EXPERIMENT,
                'recipe': candidate['id'], 'seed': record['seed'], 'selected_by_validation': candidate['id'] == expected['selected_id'],
                'checkpoint_sha256': record['checkpoint_sha256'], 'selection_sha256': s.sha(path),
                'test_manifest_sha256': s.sha(ROOT / 'data/test.csv'), 'samples': len(test),
                'loss': observed['loss'], 'accuracy': accuracy_score(observed['labels'], observed['predictions']),
                'macro_f1': f1_score(observed['labels'], observed['predictions'], labels=[0,1,2,3], average='macro', zero_division=0),
                'confusion_matrix': confusion_matrix(observed['labels'], observed['predictions'], labels=[0,1,2,3]).tolist(),
                'predictions_sha256': s.sha(out / 'predictions.csv')})
            del m, saved, state
            gc.collect(); torch.cuda.empty_cache()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['verify', 'preflight', 'fit', 'select', 'evaluate'])
    p.add_argument('--models', nargs='+', choices=NAMES, default=NAMES)
    p.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--wait-for-gpu', action='store_true')
    p.add_argument('--attempt', default='attempt_1')
    args = p.parse_args()
    c, contract = verify_integrity(check_images=args.command in ('verify', 'fit', 'evaluate'), include_test=args.command in ('verify', 'evaluate'))
    if args.command == 'verify':
        control_record(); print('Sealed protocol, runtime, image bytes and control artifacts verified'); return
    if not args.execute:
        raise RuntimeError('Execution requires explicit --execute')
    with s.exclusive_lock():
        if args.command == 'select':
            print(json.dumps(select(c), indent=2)); return
        device = require_device(args.wait_for_gpu)
        if args.command == 'preflight':
            for name in args.models:
                preflight(c, contract, name, device, args.attempt)
        elif args.command == 'fit':
            for name in args.models:
                for seed in args.seeds:
                    s.atomic_json(ROOT / 'outputs/queue_status.json', {'state': 'running', 'recipe': name, 'seed': seed, 'pid': os.getpid()})
                    train_stage(c, contract, name, seed, 'dense', device)
                    prune_stage(c, name, seed, device)
                    train_stage(c, contract, name, seed, 'retrained', device)
        elif args.command == 'evaluate':
            evaluate(c, contract, device)
        s.atomic_json(ROOT / 'outputs/queue_status.json', {'state': args.command + '_completed', 'pid': os.getpid(), 'finished_unix': time.time()})

if __name__ == '__main__':
    main()

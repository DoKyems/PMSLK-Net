"""Fresh eight-model scratch experiment with sealed inputs and model-specific recipes."""
from __future__ import annotations
import argparse
import contextlib
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import uuid

sys.dont_write_bytecode = True
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
NAMES = ['swin_tiny', 'convnext_pico', 'unireplknet_p', 'deit_tiny_patch16_224',
         'tiny_vit_5m_224', 'mobilevitv2_100', 'inception_next_tiny', 'slak_t']

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def inside(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f'Output escapes experiment directory: {path}')
    return path

def atomic_json(path, value):
    path = inside(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)

def atomic_checkpoint(path, value):
    import torch
    path = inside(path)
    temp = path.with_name(path.name + '.tmp')
    torch.save(value, temp)
    os.replace(temp, path)

def rows(name):
    with (ROOT / 'data' / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def data_path(row, contract):
    base = Path(contract['dataset_root']).resolve()
    path = (base / row['relative_path']).resolve()
    if not path.is_relative_to(base):
        raise ValueError('Input manifest path traversal')
    return path

def validate_manifest_rows(development, test, contract):
    expected = {'train': 3969, 'validation': 993, 'test': 894}
    if (contract['counts'] != expected or contract['augmentation'] is not False
            or contract['channel_normalization'] is not None
            or contract['seeds'] != [1, 10, 11, 100, 110]
            or contract['class_to_idx'] != {'glioma': 0, 'meningioma': 1, 'no_tumor': 2, 'pituitary': 3}):
        raise ValueError('Dataset contract differs from the fixed BRISC experiment')
    counts = {role: 0 for role in expected}
    paths = set()
    for group, samples in [('development', development), ('test', test)]:
        for row in samples:
            role = row['role']
            if role not in (('train', 'validation') if group == 'development' else ('test',)):
                raise ValueError('Unexpected manifest role')
            if row['relative_path'] in paths or int(row['label']) not in range(4):
                raise ValueError('Duplicate image membership or invalid class label')
            if len(row['file_sha256']) != 64:
                raise ValueError('Missing image hash')
            data_path(row, contract)
            paths.add(row['relative_path'])
            counts[role] += 1
    if counts != expected:
        raise ValueError(f'Split membership counts changed: {counts}')
    return counts

def verify_integrity(check_images=False, include_test=False):
    seal = read(ROOT / 'provenance/seal.json')
    for rel, expected in seal.items():
        path = inside(ROOT / rel)
        if sha(path) != expected:
            raise ValueError(f'Frozen experiment file changed: {rel}')
    expected_versions = read(ROOT / 'provenance/runtime.json')
    for name, value in expected_versions.items():
        if importlib.metadata.version(name) != value:
            raise ValueError(f'Runtime version changed: {name}')
    contract = read(ROOT / 'data/contract.json')
    validate_manifest_rows(rows('development.csv'), rows('test.csv'), contract)
    if check_images:
        samples = rows('development.csv') + (rows('test.csv') if include_test else [])
        for row in samples:
            if sha(data_path(row, contract)) != row['file_sha256']:
                raise ValueError(f'Image bytes changed: {row["relative_path"]}')
    return contract

def recipe(config, model):
    return {'common': config['common'], 'model': model, 'spec': config['models'][model]}

def validate_config(config):
    c = config['common']
    implemented = {'num_workers': 0, 'drop_last': False, 'input_size': 224,
                   'pretrained': False, 'precision': 'model_specific', 'amp_init_scale': 128.0,
                   'validation_precision': 'float32', 'criterion': 'cross_entropy',
                   'label_smoothing': 0.0, 'ema': False, 'automatic_retry': False,
                   'disabled_grad_scaler_history_value': 1.0}
    if any(c[k] != value for k, value in implemented.items()):
        raise ValueError('Configuration requests an unsupported runtime policy')
    if c['seeds'] != [1, 10, 11, 100, 110]:
        raise ValueError('The five fixed seed identities must be preserved')
    if (config['experiment_id'] != 'brisc_eight_adapted_recipes_20261028'
            or list(config['models']) != NAMES or config['priority_order'] != NAMES
            or config['execution_models'] != NAMES or config['total_fits'] != 40
            or config['planned_new_fits'] != 40 or config['planned_reused_fits'] != 0):
        raise ValueError('Exactly eight models and forty fresh fits are required')
    if any(k in c for k in ('tuning_seed', 'candidate_selection', 'reuse_selected_tuning_seed')):
        raise ValueError('Tuning and historical reuse are not implemented')
    core = {
        'swin_tiny': ('adamw', 1e-4, 1e-4, 32, None, 'exclude_1d_bias_and_model_exclusions'),
        'convnext_pico': ('adamw', 6.25e-5, .05, 64, .0, 'exclude_1d_bias_and_model_exclusions'),
        'unireplknet_p': ('adamw', 6.25e-5, .05, 64, .0, 'exclude_1d_bias_and_model_exclusions'),
        'deit_tiny_patch16_224': ('adam', 1e-4, 0., 32, None, 'all_parameters'),
        'tiny_vit_5m_224': ('sgd', 1e-4, .001, 100, None, 'all_parameters'),
        'mobilevitv2_100': ('adamw', .00046875, .013, 64, None, 'exclude_1d_bias_and_model_exclusions'),
        'inception_next_tiny': ('sgd', .004, .0005, 16, None, 'all_parameters'),
        'slak_t': ('adamw', 6.25e-5, .05, 64, .0, 'exclude_1d_bias_and_model_exclusions'),
    }
    stop = {'enabled': True, 'monitor': 'val_loss', 'mode': 'min', 'patience': 10,
            'min_delta': 0.0, 'window': 5}
    selection = {'monitor': 'val_loss', 'mode': 'min', 'min_delta': 0.0}
    for name, spec in config['models'].items():
        exact = dict(zip(('optimizer', 'lr', 'weight_decay', 'batch_size', 'drop_path_rate', 'decay_policy'), core[name]))
        exact.update(epochs=500, clip_grad_norm=None,
                     factory='swin_tiny_patch4_window7_224' if name == 'swin_tiny' else name)
        if spec['optimizer'] == 'sgd':
            exact.update(momentum=.9, nesterov=False)
        else:
            exact.update(betas=[.9, .999], eps=1e-8)
        if any(spec[k] != v for k, v in exact.items()):
            raise ValueError(f'Unexpected frozen optimizer/model policy: {name}')
        if spec['early_stopping'] != stop or spec['checkpoint_selection'] != selection:
            raise ValueError(f'Unexpected validation stopping or checkpoint policy: {name}')
        expected_precision = 'float16'
        if spec['training_precision'] != expected_precision:
            raise ValueError(f'Unexpected training precision: {name}')
        schedule = {'warmup_epochs': 5, 'warmup_start_value': 0.0}
        if name == 'swin_tiny':
            schedule.update(kind='plateau', monitor='val_loss', mode='min', factor=.5,
                            patience=7, min_lr=1e-7, threshold=0., threshold_mode='abs')
        elif name == 'deit_tiny_patch16_224':
            schedule.update(kind='constant')
        elif name == 'tiny_vit_5m_224':
            schedule.update(kind='single_step', decay_after_epoch=30, gamma=.9)
        else:
            floor = {'mobilevitv2_100': 4.6875e-5, 'inception_next_tiny': 4e-5}.get(name, 1e-6)
            schedule.update(kind='cosine_steps', min_lr=floor, horizon_epochs=100,
                            after_horizon='hold_min_lr')
        if spec['schedule'] != schedule:
            raise ValueError(f'Unexpected fixed LR schedule: {name}')
        if 'candidates' in spec or not isinstance(spec.get('lr'), (int, float)) or not math.isfinite(spec['lr']) or spec['lr'] <= 0:
            raise ValueError('Exactly one positive, finite learning rate is required')
        if spec.get('update_freq', 1) != 1 or spec.get('effective_batch_size', spec['batch_size']) != spec['batch_size']:
            raise ValueError('Gradient accumulation is not enabled')
        sparse = spec.get('sparsity')
        if name == 'slak_t':
            expected_sparse = {'enabled': True, 'initialization': 'snip', 'sparsity': .4,
                               'update_frequency': 400, 'decay_epochs': 100, 'prune_rate': .5,
                               'min_prune_rate': .005, 'prune_mode': 'magnitude',
                               'growth_mode': 'random', 'only_L': False, 'ema': False}
            if sparse != expected_sparse:
                raise ValueError('Unexpected SLaK dynamic sparse policy')
        elif sparse:
            raise ValueError('Dynamic sparse masking is limited to SLaK')

def identity(config, model, seed):
    return {'experiment': config['experiment_id'], 'model': model,
            'seed': seed, 'recipe_sha256': digest(recipe(config, model)),
            'seal_sha256': sha(ROOT / 'provenance/seal.json'),
            'development_manifest_sha256': sha(ROOT / 'data/development.csv')}

def run_dir(model, seed):
    return inside(ROOT / 'outputs/training' / model / f'seed_{seed}')

def complete(path, expected):
    status_path = path / 'status.json'
    if not status_path.exists():
        if path.exists():
            raise RuntimeError(f'Incomplete/unclaimed output exists: {path}')
        return None
    status = read(status_path)
    if any(status.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Run provenance mismatch: {path}')
    if status['state'] != 'completed':
        raise RuntimeError(f'Preserved unfinished/failed run requires explicit recovery: {path}')
    if sha(path / 'best.pt') != status['checkpoint_sha256']:
        raise ValueError(f'Checkpoint changed: {path}')
    if sha(path / 'history.csv') != status['history_sha256']:
        raise ValueError(f'Training history changed: {path}')
    with (path / 'history.csv').open(encoding='utf-8', newline='') as f:
        epoch_count = sum(1 for _ in csv.DictReader(f))
    if epoch_count != status['epoch']:
        raise ValueError(f'Training history epoch count changed: {path}')
    return status

@contextlib.contextmanager
def exclusive_lock():
    path = ROOT / 'outputs/run.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    token = str(uuid.uuid4())
    try:
        with path.open('x', encoding='utf-8') as f:
            json.dump({'pid': os.getpid(), 'started_unix': time.time(), 'owner_token': token}, f)
    except FileExistsError:
        raise RuntimeError('Experiment lock exists; no automatic stale-lock removal.') from None
    try:
        yield
    finally:
        if path.exists() and read(path).get('owner_token') == token:
            path.unlink()

def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def build_model(name, drop_path_rate=None):
    import timm
    if name in ('swin_tiny', 'deit_tiny_patch16_224', 'tiny_vit_5m_224', 'mobilevitv2_100', 'inception_next_tiny'):
        factory = 'swin_tiny_patch4_window7_224' if name == 'swin_tiny' else name
        kwargs = {} if drop_path_rate is None else {'drop_path_rate': drop_path_rate}
        return timm.create_model(factory, pretrained=False, num_classes=4, **kwargs)
    if name == 'convnext_pico':
        return timm.create_model(name, pretrained=False, num_classes=4,
                                 drop_path_rate=0.0 if drop_path_rate is None else drop_path_rate)
    if name == 'unireplknet_p':
        import importlib.util
        module_name = 'scratch_official_unireplknet'
        module = sys.modules.get(module_name)
        if module is None:
            source = ROOT / 'snapshot/third_party/UniRepLKNet/unireplknet.py'
            module_spec = importlib.util.spec_from_file_location(module_name, source)
            module = importlib.util.module_from_spec(module_spec)
            sys.modules[module_name] = module
            module_spec.loader.exec_module(module)
        return module.unireplknet_p(in_1k_pretrained=False, num_classes=4,
                                   drop_path_rate=0.0 if drop_path_rate is None else drop_path_rate,
                                   attempt_use_lk_impl=False, with_cp=False)
    if name == 'slak_t':
        from snapshot.models.model_zoo import get_slak_t
        return get_slak_t(num_classes=4, drop_path_rate=0.0 if drop_path_rate is None else drop_path_rate)
    raise ValueError(name)

def parameter_groups(model, spec):
    if spec['decay_policy'] == 'all_parameters':
        return [{'params': list(model.parameters()), 'weight_decay': spec['weight_decay']}]
    exclusions = set(model.no_weight_decay()) if hasattr(model, 'no_weight_decay') else set()
    keywords = set(model.no_weight_decay_keywords()) if hasattr(model, 'no_weight_decay_keywords') else set()
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        skip = p.ndim <= 1 or name.endswith('.bias') or name in exclusions or any(k in name for k in keywords)
        (no_decay if skip else decay).append(p)
    return [{'params': decay, 'weight_decay': spec['weight_decay']},
            {'params': no_decay, 'weight_decay': 0.0}]

def build_optimizer(model, spec, lr):
    import torch
    groups = parameter_groups(model, spec)
    if spec['optimizer'] == 'sgd':
        return torch.optim.SGD(groups, lr=lr, momentum=spec['momentum'], nesterov=spec['nesterov'])
    cls = torch.optim.AdamW if spec['optimizer'] == 'adamw' else torch.optim.Adam
    return cls(groups, lr=lr, betas=tuple(spec['betas']), eps=spec['eps'])

def learning_rate_schedule(spec, steps_per_epoch):
    """Return all minibatch LRs; Plateau consumes this array only during warmup."""
    import numpy as np
    if not isinstance(steps_per_epoch, int) or steps_per_epoch <= 0:
        raise ValueError('A positive number of minibatches per epoch is required')
    policy = spec['schedule']
    warm_steps = policy['warmup_epochs'] * steps_per_epoch
    total_steps = spec['epochs'] * steps_per_epoch
    if not 1 < warm_steps < total_steps:
        raise ValueError('Warmup must contain at least two steps and end before training')
    result = np.full(total_steps, spec['lr'], dtype=np.float64)
    result[:warm_steps] = np.linspace(policy['warmup_start_value'], spec['lr'], warm_steps)
    if policy['kind'] == 'cosine_steps':
        horizon = policy['horizon_epochs'] * steps_per_epoch
        if not warm_steps < horizon <= total_steps or policy['after_horizon'] != 'hold_min_lr':
            raise ValueError('Invalid cosine horizon or post-horizon policy')
        count = horizon - warm_steps
        result[warm_steps:horizon] = policy['min_lr'] + .5 * (spec['lr'] - policy['min_lr']) * (
            1 + np.cos(np.pi * np.arange(count) / count))
        result[horizon:] = policy['min_lr']
    elif policy['kind'] == 'single_step':
        boundary = policy['decay_after_epoch'] * steps_per_epoch
        if not warm_steps < boundary < total_steps:
            raise ValueError('The single reduction must follow warmup')
        result[boundary:] = spec['lr'] * policy['gamma']
    elif policy['kind'] not in ('constant', 'plateau'):
        raise ValueError('Unsupported schedule')
    if len(result) != total_steps or not np.isfinite(result).all() or (result < 0).any():
        raise ValueError('Invalid learning-rate schedule')
    return result


def build_epoch_scheduler(optimizer, spec):
    import torch
    policy = spec['schedule']
    if policy['kind'] == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=policy['mode'], factor=policy['factor'], patience=policy['patience'],
            threshold=policy['threshold'], threshold_mode=policy['threshold_mode'], min_lr=policy['min_lr'])
    if policy['kind'] not in ('single_step', 'constant', 'cosine_steps'):
        raise ValueError('Unsupported scheduler')
    return None


def step_epoch_scheduler(scheduler, spec, epoch_zero_based, validation):
    """First Plateau observation is epoch6; warmup cannot reduce its LR."""
    if scheduler is None:
        return
    if spec['schedule']['kind'] != 'plateau':
        raise ValueError('Only Plateau has an epoch-end scheduler')
    if epoch_zero_based >= spec['schedule']['warmup_epochs']:
        scheduler.step(monitored_value(validation, spec['schedule']))


def apply_learning_rate(optimizer, spec, trajectory, epoch, batch_index, steps_per_epoch):
    if spec['schedule']['kind'] != 'plateau' or epoch < spec['schedule']['warmup_epochs']:
        value = float(trajectory[epoch * steps_per_epoch + batch_index])
        for group in optimizer.param_groups:
            group['lr'] = value
    return optimizer.param_groups[0]['lr']

def monitored_value(validation, policy):
    key = {'val_accuracy': 'accuracy', 'val_loss': 'loss'}[policy['monitor']]
    value = float(validation[key])
    if not math.isfinite(value):
        raise FloatingPointError(f'Non-finite monitored {key}')
    return value

def is_improvement(value, best, policy):
    if policy['mode'] == 'max':
        return value > best + policy.get('min_delta', 0.0)
    if policy['mode'] == 'min':
        return value < best - policy.get('min_delta', 0.0)
    raise ValueError('Unknown metric direction')

class EarlyStopper:
    """Original five-epoch loss moving average, strict improvement and patience10."""
    def __init__(self, policy):
        if not policy['enabled']:
            raise ValueError('Do not create a stopper for a fixed-duration recipe')
        self.policy = policy
        self.best = -math.inf if policy['mode'] == 'max' else math.inf
        self.bad = 0
        self.values = []
        self.last_monitored_value = None

    def update(self, validation):
        import pandas as pd
        self.values.append(monitored_value(validation, self.policy))
        window = self.policy['window']
        if len(self.values) < window:
            return False
        # Match tools/train.py exactly, including pandas' rolling-mean arithmetic.
        value = float(pd.Series(self.values).rolling(window=window).mean().iloc[-1])
        if not math.isfinite(value):
            raise FloatingPointError('Non-finite validation loss moving average')
        self.last_monitored_value = value
        if is_improvement(value, self.best, self.policy):
            self.best, self.bad = value, 0
        else:
            self.bad += 1
        return self.bad >= self.policy['patience']

def make_stopper(spec):
    return EarlyStopper(spec['early_stopping']) if spec['early_stopping']['enabled'] else None

def use_amp(spec):
    if spec['training_precision'] not in ('float16', 'float32'):
        raise ValueError('Unsupported training precision')
    return spec['training_precision'] == 'float16'

def make_loader(sample_rows, contract, batch_size, seed, training):
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    transform = transforms.Compose([transforms.Resize((224, 224), antialias=True), transforms.ToTensor()])
    class ManifestDataset(Dataset):
        def __len__(self):
            return len(sample_rows)

        def __getitem__(self, index):
            row = sample_rows[index]
            with Image.open(data_path(row, contract)) as image:
                x = transform(image.convert('RGB'))
            return x, int(row['label'])
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(ManifestDataset(), batch_size=batch_size, shuffle=training,
                      generator=generator if training else None, num_workers=0, drop_last=False)

def build_snip_loader(train_loader, seed):
    """A private sampler keeps SNIP initialization from consuming training order."""
    import torch
    from torch.utils.data import DataLoader
    return DataLoader(train_loader.dataset, batch_size=train_loader.batch_size, shuffle=True,
                      generator=torch.Generator().manual_seed(seed), num_workers=train_loader.num_workers,
                      collate_fn=train_loader.collate_fn, pin_memory=train_loader.pin_memory,
                      drop_last=train_loader.drop_last)

def create_sparse_mask(model, optimizer, train_loader, device, spec, seed):
    if not spec.get('sparsity', {}).get('enabled', False):
        return None
    from snapshot.models.model_zoo import create_slak_mask
    policy = spec['sparsity']
    private_loader = build_snip_loader(train_loader, seed)
    return create_slak_mask(model, optimizer, private_loader, device,
                            epochs=spec['epochs'], update_frequency=policy['update_frequency'],
                            decay_epochs=policy['decay_epochs'], prune_rate=policy['prune_rate'],
                            sparsity=policy['sparsity'], min_prune_rate=policy['min_prune_rate'])

def post_optimizer_update(name, mask, result):
    if mask is not None:
        if name != 'slak_t':
            raise ValueError('Sparse masks are supported only for SLaK')
        if result.succeeded:
            from snapshot.models.model_zoo import advance_slak_mask_after_optimizer_step
            advance_slak_mask_after_optimizer_step(mask)
    return result

def optimizer_step(loss, optimizer, scaler, mask=None):
    from snapshot.utils.amp import backward_and_step
    result = backward_and_step(loss, optimizer, scaler)
    return post_optimizer_update('slak_t' if mask is not None else None, mask, result)

def sparse_state(mask):
    if mask is None:
        return None
    import torch
    decay = mask.prune_rate_decay
    return {'masks': {name: value.detach().to(device='cpu', dtype=torch.uint8).clone()
                      for name, value in mask.masks.items()},
            'successful_optimizer_steps': int(mask.steps), 'prune_rate': float(mask.prune_rate),
            'update_frequency': int(mask.args.update_frequency),
            'decay_step': int(decay.current_step), 'decay_total_steps': int(decay.total_steps)}

def checkpoint_payload(model, mask, ident, epoch, validation):
    return {**ident, 'epoch': epoch,
            'validation': {key: float(validation[key]) for key in ('accuracy', 'loss')},
            'state_dict': {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()},
            'sparse_state': sparse_state(mask),
            'purpose': 'Selected inference weights and mask evidence; optimizer/RNG not stored; resume unsupported'}

def require_fresh_run(folder):
    if folder.exists():
        raise RuntimeError(f'Fresh-only training refuses existing output, including completed runs: {folder}')

def require_finite(value, context):
    import torch
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f'Non-finite {context}')

def check_state(model, optimizer=None):
    import torch
    for name, p in model.state_dict().items():
        if p.is_floating_point():
            require_finite(p, name)
    if optimizer is not None:
        for state in optimizer.state.values():
            for name, value in state.items():
                if torch.is_tensor(value) and value.is_floating_point():
                    require_finite(value, 'optimizer.' + name)

def evaluate_loader(model, loader, device):
    import torch
    model.eval()
    total_loss, labels, probabilities, pred = 0., [], [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))  # deliberately no autocast
            require_finite(logits, 'evaluation logits')
            batch_loss = torch.nn.functional.cross_entropy(logits, y.to(device))
            require_finite(batch_loss, 'evaluation cross entropy')
            total_loss += batch_loss.item() * len(y)
            if not math.isfinite(total_loss):
                raise FloatingPointError('Non-finite accumulated evaluation loss')
            labels.extend(y.tolist())
            pred.extend(logits.argmax(1).cpu().tolist())
            probabilities.extend(logits.softmax(1).cpu().tolist())
    if not labels:
        raise ValueError('Empty evaluation split')
    return {'loss': total_loss / len(labels), 'accuracy': sum(a == b for a, b in zip(labels, pred)) / len(labels),
            'labels': labels, 'predictions': pred, 'probabilities': probabilities}

def require_device(wait=False, queue_state=None):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Prepared training requires CUDA and each frozen model precision; no silent fallback.')
    # Desktop graphics also occupy VRAM. Reserve model-specific headroom instead
    # of treating every display allocation as a competing training process.
    headroom_gib = {'swin_tiny': 4, 'convnext_pico': 5, 'unireplknet_p': 7,
                    'deit_tiny_patch16_224': 3, 'tiny_vit_5m_224': 6,
                    'mobilevitv2_100': 6, 'inception_next_tiny': 4, 'slak_t': 14}
    requested = (queue_state or {}).get('models', NAMES)
    required = max(headroom_gib[name] for name in requested) * 1024**3
    while True:
        free, total = torch.cuda.mem_get_info()
        if free >= required:
            break
        if not wait:
            raise RuntimeError('Insufficient free GPU memory for the requested models; wait for other work to finish.')
        atomic_json(ROOT / 'outputs/queue_status.json', {
            **(queue_state or {}),
            'state': 'waiting_for_gpu', 'pid': os.getpid(), 'checked_unix': time.time(),
            'free_bytes': free, 'total_bytes': total, 'required_free_bytes': required,
            'reason': 'Preserve model-specific GPU headroom; no existing process is interrupted'})
        time.sleep(30)
    return torch.device('cuda')

def require_preflight(config, name):
    expected = identity(config, name, config['common']['seeds'][0])
    base = ROOT / 'outputs/preflight'
    for path in sorted(base.glob(f'*/{name}/status.json'), reverse=True):
        status = read(path)
        if status.get('state') == 'completed' and all(status.get(k) == v for k, v in expected.items()):
            checks = status.get('batches', [])
            if (len(checks) == 2 and [x.get('kind') for x in checks] == ['full', 'partial']
                    and all(x.get('successful_optimizer_updates') == 1 for x in checks)
                    and status.get('fp32_validation_passed') is True):
                return {'path': str(path.relative_to(ROOT)), 'sha256': sha(path)}
    raise RuntimeError(f'A passed full/partial-batch preflight for the current sealed recipe is required: {name}')

def preflight(config, contract, name, device, attempt='attempt_1'):
    """Finite full and final-partial batch updates on disposable scratch weights."""
    import torch
    from snapshot.utils.amp import autocast_context, make_grad_scaler, amp_metadata
    if not attempt or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in attempt):
        raise ValueError('Preflight attempt must be a simple explicit directory name')
    seed = config['common']['seeds'][0]
    spec, common = config['models'][name], config['common']
    folder = inside(ROOT / 'outputs/preflight' / attempt / name)
    require_fresh_run(folder)
    folder.mkdir(parents=True, exist_ok=False)
    status = {**identity(config, name, seed), 'state': 'running', 'started_unix': time.time(),
              'attempt': attempt, 'batches': [], 'fp32_validation_passed': False,
              'purpose': 'Disposable numerical and memory preflight; no scientific results or trained checkpoint',
              'gpu': torch.cuda.get_device_name(device)}
    atomic_json(folder / 'status.json', status)
    model = optimizer = mask = None
    try:
        set_seed(seed)
        torch.cuda.reset_peak_memory_stats(device)
        model = build_model(name, spec['drop_path_rate']).to(device)
        optimizer = build_optimizer(model, spec, spec['lr'])
        scaler = make_grad_scaler(device, use_amp(spec), common['amp_init_scale'])
        samples = rows('development.csv')
        training = [r for r in samples if r['role'] == 'train']
        loader = make_loader(training, contract, spec['batch_size'], seed, True)
        mask = create_sparse_mask(model, optimizer, loader, device, spec, seed)
        partial = len(training) % spec['batch_size']
        if partial < 1:
            raise ValueError('Expected a real final partial batch for this fixed split')
        for kind, batch_rows in [('full', training[:spec['batch_size']]), ('partial', training[-partial:])]:
            batch_loader = make_loader(batch_rows, contract, len(batch_rows), seed, False)
            x, y = next(iter(batch_loader))
            x, y = x.to(device), y.to(device)
            model.train()
            skipped = 0
            # Permit the original GradScaler to find a finite scale, including below1.
            for attempt_index in range(32):
                optimizer.zero_grad(set_to_none=True)
                with autocast_context(device, use_amp(spec)):
                    logits = model(x)
                    loss = torch.nn.functional.cross_entropy(logits, y)
                require_finite(logits, 'preflight logits')
                require_finite(loss, 'preflight loss')
                step_result = optimizer_step(loss, optimizer, scaler, mask)
                if step_result.succeeded:
                    break
                skipped += 1
            else:
                raise FloatingPointError('Preflight found no successful optimizer update after GradScaler backoffs')
            check_state(model, optimizer)
            status['batches'].append({'kind': kind, 'batch_size': len(y), 'loss': float(loss.detach()),
                                      'successful_optimizer_updates': 1, 'overflow_skipped_steps': skipped,
                                      'grad_scaler_scale': float(scaler.get_scale()),
                                      'peak_allocated_bytes': torch.cuda.max_memory_allocated(device)})
            atomic_json(folder / 'status.json', status)
            del logits, loss, x, y, batch_loader
        validation = [r for r in samples if r['role'] == 'validation'][:spec['batch_size']]
        observed = evaluate_loader(model, make_loader(validation, contract, spec['batch_size'], seed, False), device)
        status.update(state='completed', fp32_validation_passed=True, finished_unix=time.time(),
                      validation_loss=observed['loss'], validation_accuracy=observed['accuracy'],
                      precision_policy=amp_metadata(device, use_amp(spec), scaler, common['amp_init_scale']),
                      parameters=sum(p.numel() for p in model.parameters()),
                      sparse_successful_steps=int(mask.steps) if mask is not None else None,
                      sparse_mask_count=len(mask.masks) if mask is not None else 0)
        atomic_json(folder / 'status.json', status)
        print(f'Preflight passed: {name}, full={spec["batch_size"]}, partial={partial}', flush=True)
    except BaseException as exc:
        status.update(state='failed', failed_unix=time.time(), error_type=type(exc).__name__, error=str(exc))
        atomic_json(folder / 'status.json', status)
        raise
    finally:
        del model, optimizer, mask
        gc.collect()
        torch.cuda.empty_cache()

def train_one(config, contract, name, seed, device):
    import torch
    from snapshot.utils.amp import autocast_context, make_grad_scaler, amp_metadata
    spec, common = config['models'][name], config['common']
    amp_requested = use_amp(spec)
    ident = identity(config, name, seed)
    folder = run_dir(name, seed)
    require_fresh_run(folder)
    checked_preflight = require_preflight(config, name)
    folder.mkdir(parents=True, exist_ok=False)
    status = {**ident, 'state': 'running', 'phase': 'training', 'started_unix': time.time(),
              'recipe': recipe(config, name), 'epoch': 0,
              'initialization': 'native random initialization; no weights loaded',
              'gpu': torch.cuda.get_device_name(device), 'stop_reason': None,
              'batch_size': spec['batch_size'],
              'checkpoint_selection': spec['checkpoint_selection'],
              'early_stopping_policy': spec['early_stopping'],
              'lr_scheduler_policy': spec['schedule'],
              'successful_optimizer_steps': 0, 'overflow_skipped_steps': 0,
              'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
              'tf32_cudnn': torch.backends.cudnn.allow_tf32,
              'preflight': checked_preflight}
    atomic_json(folder / 'status.json', status)
    model = optimizer = mask = None
    try:
        set_seed(seed)
        model = build_model(name, spec['drop_path_rate']).to(device)
        optimizer = build_optimizer(model, spec, spec['lr'])
        scaler = make_grad_scaler(device, amp_requested, common['amp_init_scale'])
        status['precision_policy'] = amp_metadata(device, amp_requested, scaler, common['amp_init_scale'])
        status['parameters'] = sum(p.numel() for p in model.parameters())
        status['optimizer_groups'] = [{'parameter_count': sum(p.numel() for p in g['params']),
                                       'weight_decay': g['weight_decay']} for g in optimizer.param_groups]
        samples = rows('development.csv')
        train_loader = make_loader([r for r in samples if r['role'] == 'train'], contract, spec['batch_size'], seed, True)
        val_loader = make_loader([r for r in samples if r['role'] == 'validation'], contract, spec['batch_size'], seed, False)
        mask = create_sparse_mask(model, optimizer, train_loader, device, spec, seed)
        lr_schedule = learning_rate_schedule(spec, len(train_loader))
        epoch_scheduler = build_epoch_scheduler(optimizer, spec)
        stopper = make_stopper(spec)
        selection = spec['checkpoint_selection']
        best = -math.inf if selection['mode'] == 'max' else math.inf
        stop = False
        check_state(model)
        with (folder / 'history.csv').open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['epoch', 'lr', 'lr_end', 'train_loss', 'train_accuracy', 'val_loss', 'val_accuracy', 'elapsed_seconds', 'successful_optimizer_steps', 'overflow_skipped_steps', 'grad_scaler_scale'])
            writer.writeheader()
            for epoch in range(spec['epochs']):
                start = time.monotonic()
                lr = apply_learning_rate(optimizer, spec, lr_schedule, epoch, 0, len(train_loader))
                model.train()
                running_loss, correct, total = 0., 0, 0
                for batch_index, (x, y) in enumerate(train_loader):
                    apply_learning_rate(optimizer, spec, lr_schedule, epoch, batch_index, len(train_loader))
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    with autocast_context(device, amp_requested):
                        logits = model(x)
                        loss = torch.nn.functional.cross_entropy(logits, y)
                    require_finite(logits, 'training logits')
                    require_finite(loss, 'training loss')
                    step_result = optimizer_step(loss, optimizer, scaler, mask)
                    key = 'successful_optimizer_steps' if step_result.succeeded else 'overflow_skipped_steps'
                    status[key] += 1
                    total += len(y)
                    running_loss += loss.item() * len(y)
                    correct += (logits.argmax(1) == y).sum().item()
                check_state(model, optimizer)
                val = evaluate_loader(model, val_loader, device)
                row = dict(epoch=epoch + 1, lr=lr, lr_end=optimizer.param_groups[0]['lr'], train_loss=running_loss / total, train_accuracy=correct / total,
                           val_loss=val['loss'], val_accuracy=val['accuracy'], elapsed_seconds=time.monotonic() - start,
                           successful_optimizer_steps=status['successful_optimizer_steps'],
                           overflow_skipped_steps=status['overflow_skipped_steps'],
                           grad_scaler_scale=float(scaler.get_scale()) if amp_requested else common['disabled_grad_scaler_history_value'])
                if not all(math.isfinite(value) for value in row.values()):
                    raise FloatingPointError('Non-finite epoch metric; no invalid metrics committed')
                writer.writerow(row)
                f.flush()
                selected_value = monitored_value(val, selection)
                if is_improvement(selected_value, best, selection):
                    best = selected_value
                    atomic_checkpoint(folder / 'best.pt', checkpoint_payload(model, mask, ident, epoch + 1, val))
                    status.update(best_epoch=epoch + 1, best_metric_value=best,
                                  best_val_loss=val['loss'], best_val_accuracy=val['accuracy'],
                                  checkpoint_sha256=sha(folder / 'best.pt'))
                step_epoch_scheduler(epoch_scheduler, spec, epoch, val)
                stop = stopper.update(val) if stopper is not None else False
                status.update(epoch=epoch + 1, last_metrics=row,
                              stopping_counter=stopper.bad if stopper is not None else None,
                              stopping_moving_average=stopper.last_monitored_value if stopper is not None else None,
                              best_stopping_moving_average=(stopper.best if stopper is not None and math.isfinite(stopper.best) else None),
                              early_stopping=spec['early_stopping']['enabled'])
                status['precision_policy'] = amp_metadata(device, amp_requested, scaler, common['amp_init_scale'])
                if mask is not None:
                    if int(mask.steps) != status['successful_optimizer_steps']:
                        raise RuntimeError('SLaK mask update count differs from successful optimizer steps')
                    status['dynamic_sparsity'] = {'successful_optimizer_steps': int(mask.steps),
                        'mask_updates': int(mask.steps) // spec['sparsity']['update_frequency'],
                        'prune_rate': float(mask.prune_rate), 'decay_step': int(mask.prune_rate_decay.current_step),
                        'decay_total_steps': int(mask.prune_rate_decay.total_steps),
                        'mask_entries': sum(t.numel() for t in mask.masks.values()),
                        'active_mask_entries': sum(int(t.count_nonzero()) for t in mask.masks.values())}
                atomic_json(folder / 'status.json', status)
                print(f'{name} seed={seed} ep={epoch+1}: train={correct/total:.4f}, val={val["accuracy"]:.4f}, CE={val["loss"]:.5f}', flush=True)
                if stop:
                    break
        if status['successful_optimizer_steps'] == 0:
            raise FloatingPointError('No successful optimizer steps; run is invalid')
        status.update(state='completed', finished_unix=time.time(), history_sha256=sha(folder / 'history.csv'),
                      stop_reason='early_stopping' if stop else 'max_epochs')
        atomic_json(folder / 'status.json', status)
    except BaseException as exc:
        status.update(state='failed', failed_unix=time.time(), error_type=type(exc).__name__, error=str(exc))
        atomic_json(folder / 'status.json', status)
        raise
    finally:
        del model, optimizer, mask
        gc.collect()
        torch.cuda.empty_cache()

def evaluate(config, contract, names, device):
    import numpy as np
    import torch
    from sklearn.metrics import f1_score
    # The test set is unavailable until all forty fits have completed.
    for all_name in config['priority_order']:
        for all_seed in config['common']['seeds']:
            if complete(run_dir(all_name, all_seed), identity(config, all_name, all_seed)) is None:
                raise RuntimeError('All forty fits must complete before any test evaluation')
    jobs = []
    for name in names:
        for seed in config['common']['seeds']:
            folder = run_dir(name, seed)
            status = complete(folder, identity(config, name, seed))
            if status is None:
                raise RuntimeError('Five-seed training is incomplete')
            jobs.append((name, seed, folder, status))
    samples = rows('test.csv')
    for r in samples:
        if sha(data_path(r, contract)) != r['file_sha256']:
            raise ValueError('Test dataset bytes changed')
    summary = []
    for name, seed, folder, status in jobs:
        output = inside(ROOT / 'outputs/evaluation' / name / f'seed_{seed}')
        if output.exists():
            record = read(output / 'metrics.json')
            expected = identity(config, name, seed)
            if any(record.get(k) != v for k, v in expected.items()) or record['checkpoint_sha256'] != status['checkpoint_sha256']:
                raise ValueError('Evaluation provenance mismatch')
            if sha(output / 'predictions.csv') != record['predictions_sha256']:
                raise ValueError('Predictions changed')
            if record['test_manifest_sha256'] != sha(ROOT / 'data/test.csv'):
                raise ValueError('Evaluation test membership changed')
        else:
            set_seed(seed)
            model = build_model(name, config['models'][name]['drop_path_rate']).to(device)
            checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
            if any(checkpoint.get(k) != v for k, v in identity(config, name, seed).items()):
                raise ValueError('Selected checkpoint provenance differs from the completed run')
            if (checkpoint['epoch'] != status['best_epoch']
                    or checkpoint['validation']['accuracy'] != status['best_val_accuracy']
                    or checkpoint['validation']['loss'] != status['best_val_loss']):
                raise ValueError('Selected checkpoint epoch or validation metrics changed')
            if name == 'slak_t':
                saved_mask = checkpoint['sparse_state']
                if not saved_mask or not saved_mask['masks']:
                    raise ValueError('Missing selected SLaK mask evidence')
                for key, mask in saved_mask['masks'].items():
                    weight = checkpoint['state_dict'][key]
                    if weight.shape != mask.shape or torch.count_nonzero(weight[mask == 0]).item():
                        raise ValueError('Masked checkpoint contains a nonzero inactive connection')
            elif checkpoint['sparse_state'] is not None:
                raise ValueError('Unexpected sparse mask in dense model checkpoint')
            model.load_state_dict(checkpoint['state_dict'], strict=True)
            del checkpoint
            check_state(model)
            metric = evaluate_loader(model, make_loader(samples, contract, config['models'][name]['batch_size'], seed, False), device)
            output.mkdir(parents=True, exist_ok=False)
            with (output / 'predictions.csv').open('x', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(['relative_path', 'label', 'prediction', 'p_glioma', 'p_meningioma', 'p_no_tumor', 'p_pituitary'])
                for r, y, p, probs in zip(samples, metric['labels'], metric['predictions'], metric['probabilities']):
                    w.writerow([r['relative_path'], y, p, *probs])
            record = {**identity(config, name, seed), 'accuracy': metric['accuracy'],
                      'macro_f1': f1_score(metric['labels'], metric['predictions'], labels=[0,1,2,3], average='macro', zero_division=0),
                      'cross_entropy': metric['loss'], 'checkpoint_sha256': status['checkpoint_sha256'],
                      'predictions_sha256': sha(output / 'predictions.csv'), 'test_manifest_sha256': sha(ROOT / 'data/test.csv')}
            atomic_json(output / 'metrics.json', record)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        summary.append(record)
    aggregates = []
    for name in names:
        group = [r for r in summary if r['model'] == name]
        aggregates.append({'model': name, 'n': len(group), 'seeds': [r['seed'] for r in group],
                           **{f'{m}_{stat}': float(getattr(np, stat)([r[m] for r in group], **({'ddof': 1} if stat == 'std' else {})))
                              for m in ['accuracy', 'macro_f1'] for stat in ['mean', 'std']}})
    # Model-set-specific filename avoids erasing a previous partial evaluation.
    key = hashlib.sha256(','.join(sorted(names)).encode()).hexdigest()[:12]
    atomic_json(ROOT / 'outputs/evaluation' / f'summary_{key}.json', {'runs': summary, 'aggregates': aggregates})

def execution_names(config, requested=None):
    names = list(config['execution_models'] if requested is None else requested)
    if (not names or len(set(names)) != len(names)
            or any(name not in config['execution_models'] for name in names)):
        raise ValueError('Request a nonempty, unique subset of the eight fixed models')
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', nargs='?', default='plan', choices=['plan', 'preflight', 'fit', 'evaluate', 'all'])
    ap.add_argument('--models', nargs='+')
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--wait-for-gpu', action='store_true')
    ap.add_argument('--preflight-attempt', default='attempt_1')
    args = ap.parse_args()
    config = read(ROOT / 'experiment.json')
    validate_config(config)
    try:
        names = execution_names(config, args.models)
    except ValueError as exc:
        ap.error(str(exc))
    if args.stage == 'plan':
        for name in names:
            spec = config['models'][name]
            print(f'{name}: {spec["optimizer"]}, LR={spec["lr"]}, WD={spec["weight_decay"]}, batch={spec["batch_size"]}, '
                  f'{spec["schedule"]["kind"]}, max={spec["epochs"]}, early_stop={spec["early_stopping"]}, '
                  f'checkpoint={spec["checkpoint_selection"]["monitor"]}, precision={spec["training_precision"]}')
        print(f'{len(config["common"]["seeds"])*len(names)} new fits requested '
              f'({config["planned_new_fits"]} planned in total); '
              'All fits start from random initialization. No old checkpoint imports. '
              'No LR search; no training/test launched.')
        return
    if not args.execute:
        ap.error('This stage changes experiment outputs. Add --execute explicitly.')
    contract = verify_integrity(check_images=True)
    with exclusive_lock():
        queue = {'pid': os.getpid(), 'models': names, 'total_fits': len(names)*len(config['common']['seeds']),
                 'planned_new_fits': config['planned_new_fits'],
                 'completed_fits': 0, 'stage': args.stage, 'started_unix': time.time()}
        try:
            if args.stage in ('fit', 'all'):
                # Reject the entire requested set before GPU allocation or partial execution.
                for name in names:
                    require_preflight(config, name)
                    for seed in config['common']['seeds']:
                        require_fresh_run(run_dir(name, seed))
            device = require_device(wait=args.wait_for_gpu, queue_state=queue)
            # Recheck frozen files after any resource wait, before the first run.
            contract = verify_integrity(check_images=True)
            if args.stage == 'preflight':
                for name in names:
                    queue.update(state='preflight', model=name, updated_unix=time.time())
                    atomic_json(ROOT / 'outputs/queue_status.json', queue)
                    preflight(config, contract, name, device, args.preflight_attempt)
            if args.stage in ('fit', 'all'):
                for name in names:
                    for seed in config['common']['seeds']:
                        queue.update(state='running', model=name, seed=seed, updated_unix=time.time())
                        atomic_json(ROOT / 'outputs/queue_status.json', queue)
                        train_one(config, contract, name, seed, device)
                        queue['completed_fits'] += 1
            if args.stage in ('evaluate', 'all'):
                evaluate(config, contract, names, device)
            queue.update(state='completed', finished_unix=time.time())
            atomic_json(ROOT / 'outputs/queue_status.json', queue)
        except BaseException as exc:
            queue.update(state='failed', error_type=type(exc).__name__, error=str(exc), finished_unix=time.time())
            atomic_json(ROOT / 'outputs/queue_status.json', queue)
            raise

if __name__ == '__main__':
    main()

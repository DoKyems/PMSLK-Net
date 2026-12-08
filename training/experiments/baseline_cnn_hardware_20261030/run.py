"""Isolated hardware-adapted five-CNN sensitivity experiment with sealed inputs and validation-only selection."""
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
FACTORIES = ('xception', 'inception_resnet_v2', 'resnet18', 'efficientnetb0', 'mobilenetv2')
PARAMETERS = {'xception': 20815148, 'inception_resnet_v2': 54312612,
              'resnet18': 11178564, 'efficientnetb0': 4012672, 'mobilenetv2': 2228996}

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
    verify_optimizer_implementation()
    contract = read(ROOT / 'data/contract.json')
    validate_manifest_rows(rows('development.csv'), rows('test.csv'), contract)
    verify_reuse(read(ROOT / 'experiment.json'))
    if check_images:
        samples = rows('development.csv') + (rows('test.csv') if include_test else [])
        for row in samples:
            if sha(data_path(row, contract)) != row['file_sha256']:
                raise ValueError(f'Image bytes changed: {row["relative_path"]}')
    return contract


def verify_optimizer_implementation():
    """Reject a changed installed optimizer even when the package version is unchanged."""
    import inspect
    from timm.optim import RMSpropTF
    record = read(ROOT / 'provenance/optimizer_implementation.json')
    installed = Path(inspect.getfile(RMSpropTF)).resolve()
    if (record['runtime_module'] != 'timm.optim.RMSpropTF'
            or installed.name != Path(record['reference_copy']).name
            or sha(installed) != record['sha256']):
        raise ValueError('Installed RMSpropTF implementation differs from the frozen source')
    reference = inside(ROOT / record['reference_copy'])
    if sha(reference) != record['sha256']:
        raise ValueError('Frozen optimizer reference bytes changed')

def recipe(config, model):
    return {'common': config['common'], 'model': model, 'spec': config['models'][model]}

def validate_config(config):
    c = config['common']
    implemented = {'num_workers': 0, 'drop_last': False, 'input_size': 224,
                   'pretrained': False, 'precision': 'model_specific', 'amp_init_scale': 128.0,
                   'validation_precision': 'float32', 'criterion': 'cross_entropy',
                   'label_smoothing': 0.0, 'ema': False, 'automatic_retry': False,
                   'disabled_grad_scaler_history_value': 1.0}
    if any(c.get(k) != value for k, value in implemented.items()):
        raise ValueError('Configuration requests an unsupported runtime policy')
    if c['seeds'] != [1, 10, 11, 100, 110]:
        raise ValueError('The five fixed seed identities must be preserved')
    names = list(config['models'])
    if (config['experiment_id'] != 'brisc_baseline_cnn_hardware_20261030'
            or len(names) != 15 or config['priority_order'] != names
            or config['execution_models'] != names or config['total_fits'] != 75
            or config['planned_new_fits'] != 70 or config['planned_reused_fits'] != 30
            or config['reused_completed_fits'] != 5 or config['historical_control_fits'] != 25
            or config['reused_recipe_ids'] != ['xception__adam_lr1e3_b32_medical']):
        raise ValueError('Exactly fifteen fixed recipes, seventy fresh fits and five validated reused fits are required')
    if any(k in c for k in ('tuning_seed', 'candidate_selection', 'reuse_selected_tuning_seed')):
        raise ValueError('Seed-specific tuning and historical fit reuse are not implemented')
    stop = {'enabled': True, 'monitor': 'val_loss', 'mode': 'min', 'patience': 10,
            'min_delta': 0.0, 'window': 5}
    selection = {'monitor': 'val_loss', 'mode': 'min', 'min_delta': 0.0}
    groups = {factory: [] for factory in FACTORIES}
    for name, spec in config['models'].items():
        factory = spec['factory']
        if factory not in groups or not name.startswith(factory + '__') or not name[len(factory)+2:]:
            raise ValueError(f'Unknown factory or malformed recipe identifier: {name}')
        if any(ch not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for ch in name):
            raise ValueError('Recipe identifiers must be safe lowercase path components')
        groups[factory].append(name)
        fixed = {'drop_path_rate': None, 'decay_policy': 'all_parameters',
                 'epochs': 500, 'clip_grad_norm': None, 'training_precision': 'float16'}
        if any(spec.get(k) != v for k, v in fixed.items()):
            raise ValueError(f'Unexpected frozen model/training policy: {name}')
        if not isinstance(spec['batch_size'], int) or not 2 <= spec['batch_size'] <= 128:
            raise ValueError('A physical batch size between2 and128 is required; no accumulation')
        if spec['early_stopping'] != stop or spec['checkpoint_selection'] != selection:
            raise ValueError(f'Unexpected validation stopping or checkpoint policy: {name}')
        if not math.isfinite(spec['lr']) or spec['lr'] <= 0 or not math.isfinite(spec['weight_decay']) or spec['weight_decay'] < 0:
            raise ValueError('Invalid optimizer rate/decay')
        opt = spec['optimizer']
        if opt in ('adam', 'adamw'):
            if len(spec['betas']) != 2 or any(not 0 <= beta < 1 for beta in spec['betas']) or spec['eps'] <= 0:
                raise ValueError('Invalid Adam options')
        elif opt == 'sgd':
            if spec['momentum'] < 0 or not isinstance(spec['nesterov'], bool) or spec.get('dampening', 0.) < 0:
                raise ValueError('Invalid SGD options')
            if spec['nesterov'] and (spec['momentum'] <= 0 or spec.get('dampening', 0.) != 0):
                raise ValueError('Nesterov requires momentum and zero dampening')
        elif opt in ('rmsprop', 'rmsprop_tf'):
            if not 0 <= spec['alpha'] < 1 or spec['eps'] <= 0 or spec['momentum'] < 0 or not isinstance(spec['centered'], bool):
                raise ValueError('Invalid RMSprop options')
            if opt == 'rmsprop_tf':
                options = {'decoupled_decay': False, 'corrected_weight_decay': False,
                           'lr_in_momentum': True, 'caution': False}
                if any(spec.get(key, default) != default for key, default in options.items()):
                    raise ValueError('RMSpropTF requires standard TensorFlow-style momentum and coupled decay')
        else:
            raise ValueError('Unknown optimizer')
        policy = spec['schedule']
        if policy['kind'] not in ('constant', 'plateau'):
            raise ValueError('Only constant or validation-loss Plateau scheduling is implemented')
        if not isinstance(policy['warmup_epochs'], int) or not 0 <= policy['warmup_epochs'] < spec['epochs']:
            raise ValueError('Warmup must end before the maximum training horizon')
        if not 0 <= policy['warmup_start_value'] <= spec['lr']:
            raise ValueError('Invalid warmup starting rate')
        if policy['kind'] == 'plateau':
            exact = {'monitor': 'val_loss', 'mode': 'min', 'factor': .1, 'patience': 3,
                     'threshold': 0., 'threshold_mode': 'abs', 'min_lr': 1e-6}
            if any(policy.get(k) != v for k, v in exact.items()):
                raise ValueError('Plateau must use fixed validation-loss settings')
        if 'candidates' in spec or spec.get('update_freq', 1) != 1:
            raise ValueError('Within-recipe search and gradient accumulation are disabled')
        if spec.get('effective_batch_size', spec['batch_size']) != spec['batch_size']:
            raise ValueError('Effective batch size changed')
        if spec.get('sparsity'):
            raise ValueError('All five CNN baselines remain dense')
    if any(len(group) != 3 for group in groups.values()):
        raise ValueError('Each model requires exactly three fresh sensitivity recipes')
    policy = config['selection_policy']
    expected_ties = {factory: ['original_adamw_lr1e3', *group] for factory, group in groups.items()}
    if (policy.get('metric') != 'mean_min_raw_validation_loss_over_five_fixed_seeds'
            or policy.get('mode') != 'min' or policy.get('tie_order_by_factory') != expected_ties):
        raise ValueError('Declared validation selection/tie order differs from actual execution')
    adjusted = config['models'].get('inception_resnet_v2__adam_lr1e4_b64_medical')
    if adjusted is None or adjusted['batch_size'] != 64 or adjusted['lr'] != 1e-4 or adjusted['optimizer'] != 'adam':
        raise ValueError('Hardware revision fixes IR medical to batch64 at unchanged Adam LR1e-4')

def verify_reuse(config):
    registry = read(ROOT / 'provenance/completed_reuse.json')
    parent = Path(registry['parent_experiment']).resolve()
    if not parent.is_relative_to(PROJECT.resolve()) or parent == ROOT.resolve():
        raise ValueError('Reused experiment must be a separate preserved project folder')
    if sha(parent / 'provenance/seal.json') != registry['parent_seal_sha256']:
        raise ValueError('Reused experiment seal changed')
    for relative, expected in read(parent / 'provenance/seal.json').items():
        path = (parent / relative).resolve()
        if not path.is_relative_to(parent) or sha(path) != expected:
            raise ValueError(f'Parent sealed input changed: {relative}')
    old_config = read(parent / 'experiment.json')
    old_common = old_config['common']
    descriptive = {'recipe_policy', 'test_policy'}
    if {k:v for k,v in config['common'].items() if k not in descriptive} != {k:v for k,v in old_common.items() if k not in descriptive}:
        raise ValueError('Hardware revision changes a common numerical/data policy')
    expected_keys = {f'{name}/seed_{seed}' for name in config['reused_recipe_ids'] for seed in config['common']['seeds']}
    if set(registry['fits']) != expected_keys:
        raise ValueError('Exactly five previously completed Xception fits must be reused')
    for name in config['reused_recipe_ids']:
        if config['models'][name] != old_config['models'][name]:
            raise ValueError('Reused recipe changed')
        for seed in config['common']['seeds']:
            reused_training(config, name, seed, registry)
    changed = [name for name in config['priority_order'] if name not in registry['preflights']]
    if changed != ['inception_resnet_v2__adam_lr1e4_b64_medical']:
        raise ValueError('Only IR medical batch64 requires a fresh preflight')
    for name, record in registry['preflights'].items():
        if config['models'][name] != old_config['models'][name] or record['source_spec'] != config['models'][name]:
            raise ValueError('A reused preflight recipe changed')
        path = Path(record['source_status']).resolve()
        if not path.is_relative_to(parent) or sha(path) != record['status_sha256']:
            raise ValueError('Reused preflight bytes changed')
    return registry


def reused_training(config, name, seed, registry=None):
    registry = registry or read(ROOT / 'provenance/completed_reuse.json')
    record = registry['fits'][f'{name}/seed_{seed}']
    folder = Path(record['source_folder']).resolve()
    parent = Path(registry['parent_experiment']).resolve()
    if not folder.is_relative_to(parent) or not parent.is_relative_to(PROJECT.resolve()):
        raise ValueError('Reused training path escapes the preserved parent')
    if record['recipe_id'] != name or record['seed'] != seed or record['source_spec'] != config['models'][name]:
        raise ValueError('Reused training recipe/seed differs from the fixed condition')
    old_config = read(parent / 'experiment.json')
    expected_identity = {'experiment': old_config['experiment_id'], 'model': name, 'seed': seed,
                         'recipe_sha256': digest(recipe(old_config, name)),
                         'seal_sha256': registry['parent_seal_sha256'],
                         'development_manifest_sha256': sha(parent / 'data/development.csv')}
    if record['identity'] != expected_identity:
        raise ValueError('Reused identity does not belong to the original recipe/seed/seal')
    if sha(folder / 'status.json') != record['status_sha256']:
        raise ValueError('Reused run status bytes changed')
    status = complete(folder, record['identity'])
    if (status is None or status['recipe']['spec'] != config['models'][name]
            or status['checkpoint_sha256'] != record['checkpoint_sha256']
            or status['history_sha256'] != record['history_sha256']
            or status['development_manifest_sha256'] != sha(ROOT / 'data/development.csv')):
        raise ValueError('Reused run evidence no longer matches')
    return folder, status, record['identity'], 'preserved_completed_fit'


def training_evidence(config, name, seed):
    if name in config['reused_recipe_ids']:
        return reused_training(config, name, seed)
    folder = run_dir(name, seed)
    expected = identity(config, name, seed)
    return folder, complete(folder, expected), expected, 'fresh_hardware_revision_fit'


def fresh_names(config, names=None):
    return [name for name in (names or config['priority_order']) if name not in config['reused_recipe_ids']]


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
    factory = name.split('__', 1)[0]
    if factory not in FACTORIES or drop_path_rate is not None:
        raise ValueError('Only the five unchanged native baseline architectures are permitted')
    if factory in ('resnet18', 'efficientnetb0', 'mobilenetv2'):
        from torchvision import models
        factories = {'resnet18': models.resnet18, 'efficientnetb0': models.efficientnet_b0,
                     'mobilenetv2': models.mobilenet_v2}
        model = factories[factory](weights=None, num_classes=4)
    else:
        import timm
        registry = {'xception': 'legacy_xception', 'inception_resnet_v2': 'inception_resnet_v2'}
        model = timm.create_model(registry[factory], pretrained=False, num_classes=4)
    if sum(p.numel() for p in model.parameters()) != PARAMETERS[factory]:
        raise ValueError(f'Unexpected native four-class parameter count: {factory}')
    return model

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
        return torch.optim.SGD(groups, lr=lr, momentum=spec['momentum'],
                               nesterov=spec['nesterov'], dampening=spec.get('dampening', 0.))
    if spec['optimizer'] == 'rmsprop':
        return torch.optim.RMSprop(groups, lr=lr, alpha=spec['alpha'], eps=spec['eps'],
                                   momentum=spec['momentum'], centered=spec['centered'])
    if spec['optimizer'] == 'rmsprop_tf':
        from timm.optim import RMSpropTF
        return RMSpropTF(groups, lr=lr, alpha=spec['alpha'], eps=spec['eps'],
                         momentum=spec['momentum'], centered=spec['centered'],
                         decoupled_decay=False, corrected_weight_decay=False,
                         lr_in_momentum=True, caution=False)
    if spec['optimizer'] not in ('adam', 'adamw'):
        raise ValueError('Unknown optimizer')
    cls = torch.optim.AdamW if spec['optimizer'] == 'adamw' else torch.optim.Adam
    return cls(groups, lr=lr, betas=tuple(spec['betas']), eps=spec['eps'])


def learning_rate_schedule(spec, steps_per_epoch):
    """Linear warmup if specified, followed by constant or validation-owned Plateau LR."""
    import numpy as np
    if not isinstance(steps_per_epoch, int) or steps_per_epoch <= 0:
        raise ValueError('A positive number of minibatches per epoch is required')
    policy = spec['schedule']
    if policy['kind'] not in ('constant', 'plateau'):
        raise ValueError('Unsupported schedule')
    total_steps = spec['epochs'] * steps_per_epoch
    warm_steps = policy['warmup_epochs'] * steps_per_epoch
    if warm_steps < 0 or warm_steps >= total_steps or warm_steps == 1:
        raise ValueError('Warmup must have zero or at least two steps and end before training')
    result = np.full(total_steps, spec['lr'], dtype=np.float64)
    if warm_steps:
        result[:warm_steps] = np.linspace(policy['warmup_start_value'], spec['lr'], warm_steps)
    if not np.isfinite(result).all() or (result < 0).any():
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
    """Plateau observes raw validation loss after each post-warmup epoch."""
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


def create_sparse_mask(model, optimizer, train_loader, device, spec, seed):
    if spec.get('sparsity'):
        raise ValueError('CNN sensitivity training does not use sparse masks')
    return None


def optimizer_step(loss, optimizer, scaler, mask=None):
    from snapshot.utils.amp import backward_and_step
    if mask is not None:
        raise ValueError('Unexpected sparse mask')
    return backward_and_step(loss, optimizer, scaler)

def sparse_state(mask):
    if mask is not None:
        raise ValueError('Unexpected sparse mask')
    return None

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
    config = read(ROOT / 'experiment.json')
    requested = (queue_state or {}).get('models', config['priority_order'])
    headroom_gib = {'xception': 10, 'inception_resnet_v2': 12, 'resnet18': 4,
                    'efficientnetb0': 7, 'mobilenetv2': 6}
    required = max(headroom_gib[config['models'][name]['factory']] for name in requested) * 1024**3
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
    registry = read(ROOT / 'provenance/completed_reuse.json')
    if name in registry['preflights']:
        record = registry['preflights'][name]
        path = Path(record['source_status']).resolve()
        if not path.is_relative_to(Path(registry['parent_experiment']).resolve()) or sha(path) != record['status_sha256']:
            raise ValueError('Reused preflight provenance changed')
        status = read(path)
        checks = status.get('batches', [])
        expected_sizes = [config['models'][name]['batch_size'], 3969 % config['models'][name]['batch_size']]
        if (record['source_spec'] != config['models'][name] or status.get('state') != 'completed'
                or any(status.get(k) != v for k,v in record['identity'].items())
                or [r.get('kind') for r in checks] != ['full', 'partial']
                or [r.get('batch_size') for r in checks] != expected_sizes
                or any(r.get('successful_optimizer_updates') != 1 for r in checks)
                or status.get('fp32_validation_passed') is not True):
            raise ValueError('Reused preflight is not the same successful physical-batch condition')
        return {'path': str(path), 'sha256': record['status_sha256'], 'kind': 'preserved_parent_preflight'}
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
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            batch_started = time.monotonic()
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
            torch.cuda.synchronize(device)
            status['batches'].append({'kind': kind, 'batch_size': len(y), 'loss': float(loss.detach()),
                                      'successful_optimizer_updates': 1, 'overflow_skipped_steps': skipped,
                                      'grad_scaler_scale': float(scaler.get_scale()),
                                      'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                                      'peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
                                      'batch_elapsed_seconds': time.monotonic() - batch_started,
                                      'timing_scope': 'Single preflight batch including numerical backoffs; not steady-state throughput'})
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
    if name in config['reused_recipe_ids']:
        raise RuntimeError('Reused completed condition must not be trained again')
    spec, common = config['models'][name], config['common']
    amp_requested = use_amp(spec)
    ident = identity(config, name, seed)
    folder = run_dir(name, seed)
    require_fresh_run(folder)
    checked_preflight = require_preflight(config, name)
    from snapshot.utils.amp import autocast_context, make_grad_scaler, amp_metadata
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


def selection_payload(config):
    """Select one recipe for each model using all fixed seeds and no test access."""
    validate_config(config)
    controls_path = ROOT / 'provenance/original_controls.json'
    controls = read(controls_path)
    if set(controls) != set(FACTORIES):
        raise ValueError('Exactly five preserved baseline control groups are required')
    selections = {}
    for factory in FACTORIES:
        control = controls[factory]
        if control.get('id') != 'original_adamw_lr1e3' or control.get('model') != factory:
            raise ValueError('Unexpected original control identity')
        original_runs = control.get('runs', [])
        if [r['seed'] for r in original_runs] != config['common']['seeds']:
            raise ValueError('Original control must retain all five ordered seed identities')
        if control['development_manifest_sha256'] != sha(ROOT / 'data/development.csv'):
            raise ValueError('Original control must match the frozen development membership')
        for record in original_runs:
            if not math.isfinite(float(record['best_val_loss'])) or record['best_val_loss'] < 0:
                raise ValueError('Non-finite original validation loss')
            for kind in ('checkpoint', 'history', 'metadata'):
                path = Path(record[kind + '_path']).resolve()
                if not path.is_relative_to(PROJECT.resolve()):
                    raise ValueError('Original evidence must be read from inside the project')
                if sha(path) != record[kind + '_sha256']:
                    raise ValueError(f'Original {kind} bytes changed')
        original_mean = sum(float(r['best_val_loss']) for r in original_runs) / len(original_runs)
        if not math.isclose(original_mean, float(control['mean_val_loss']), rel_tol=0., abs_tol=1e-12):
            raise ValueError('Original mean validation loss differs from its five run values')
        candidates = [{'id': control['id'], 'kind': 'preserved_original_control',
                       'mean_val_loss': original_mean, 'runs': original_runs}]
        names = [name for name in config['priority_order'] if config['models'][name]['factory'] == factory]
        for name in names:
            selected_runs = []
            for seed in config['common']['seeds']:
                folder, status, source_identity, training_kind = training_evidence(config, name, seed)
                if status is None:
                    raise RuntimeError('All seventy-five sensitivity results (70 fresh plus5 preserved) must complete before selection or test evaluation')
                loss = float(status['best_val_loss'])
                if not math.isfinite(loss) or loss < 0:
                    raise ValueError('Non-finite candidate validation loss')
                with (folder / 'history.csv').open(encoding='utf-8', newline='') as stream:
                    history = list(csv.DictReader(stream))
                if (not history or [int(r['epoch']) for r in history] != list(range(1, len(history) + 1))
                        or any(not math.isfinite(float(r['val_loss'])) or float(r['val_loss']) < 0 for r in history)):
                    raise ValueError('Invalid candidate validation-loss history')
                minimum = min(history, key=lambda r: float(r['val_loss']))
                if float(minimum['val_loss']) != loss or int(minimum['epoch']) != status['best_epoch']:
                    raise ValueError('Candidate selection metadata differs from raw minimum validation loss')
                selected_runs.append({'seed': seed, 'best_val_loss': loss,
                                      'best_epoch': status['best_epoch'],
                                      'checkpoint_sha256': status['checkpoint_sha256'],
                                      'history_sha256': status['history_sha256'],
                                      'training_kind': training_kind, 'source_folder': str(folder),
                                      'source_identity': source_identity})
            candidates.append({'id': name, 'kind': 'preserved_completed_recipe' if name in config['reused_recipe_ids'] else 'fresh_sensitivity_recipe',
                               'mean_val_loss': sum(r['best_val_loss'] for r in selected_runs) / len(selected_runs),
                               'runs': selected_runs})
        winner = min(candidates, key=lambda c: c['mean_val_loss'])
        selections[factory] = {'selected_id': winner['id'], 'candidates': candidates}
    return {'experiment': config['experiment_id'], 'seal_sha256': sha(ROOT / 'provenance/seal.json'),
            'config_sha256': sha(ROOT / 'experiment.json'),
            'development_manifest_sha256': sha(ROOT / 'data/development.csv'),
            'original_controls_sha256': sha(controls_path),
            'selection_metric': 'mean_of_five_minimum_raw_validation_losses_per_model',
            'tie_policy': 'original_control_first_then_fixed_config_order_within_model',
            'seeds': config['common']['seeds'], 'completed_new_fits': 70,
            'completed_reused_fits': 5, 'completed_sensitivity_results': 75,
            'completed_reuse_sha256': sha(ROOT / 'provenance/completed_reuse.json'),
            'selections': selections}


def select_recipe(config):
    payload = selection_payload(config)
    folder = inside(ROOT / 'outputs/selection')
    folder.mkdir(parents=True, exist_ok=True)
    # Exclusive publication preserves an existing decision, including an interrupted write.
    with (folder / 'selection.json').open('x', encoding='utf-8') as stream:
        json.dump({**payload, 'created_unix': time.time()}, stream,
                  indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    return payload


def verify_selection(config):
    path = ROOT / 'outputs/selection/selection.json'
    if not path.is_file():
        raise RuntimeError('Freeze validation-only recipe selection before any test evaluation')
    saved = read(path)
    expected = selection_payload(config)
    if {k: v for k, v in saved.items() if k != 'created_unix'} != expected:
        raise ValueError('Frozen validation selection or its supporting evidence changed')
    if not math.isfinite(float(saved.get('created_unix', float('nan')))):
        raise ValueError('Selection creation time missing or invalid')
    return saved


def evaluate(config, contract, names, device):
    import numpy as np
    import torch
    from sklearn.metrics import f1_score
    if names != config['priority_order']:
        raise ValueError('Test evaluation must include all fifteen fixed recipes')
    selection = verify_selection(config)
    selection_sha = sha(ROOT / 'outputs/selection/selection.json')
    jobs = []
    for name in names:
        for seed in config['common']['seeds']:
            folder, status, source_identity, training_kind = training_evidence(config, name, seed)
            if status is None:
                raise RuntimeError('Five-seed training is incomplete')
            jobs.append((name, seed, folder, status, source_identity, training_kind))
    samples = rows('test.csv')
    for r in samples:
        if sha(data_path(r, contract)) != r['file_sha256']:
            raise ValueError('Test dataset bytes changed')
    summary = []
    for name, seed, folder, status, source_identity, training_kind in jobs:
        output = inside(ROOT / 'outputs/evaluation' / name / f'seed_{seed}')
        if output.exists():
            record = read(output / 'metrics.json')
            expected = {**identity(config, name, seed), 'selection_sha256': selection_sha}
            if any(record.get(k) != v for k, v in expected.items()) or record['checkpoint_sha256'] != status['checkpoint_sha256']:
                raise ValueError('Evaluation provenance mismatch')
            if sha(output / 'predictions.csv') != record['predictions_sha256']:
                raise ValueError('Predictions changed')
            if record['test_manifest_sha256'] != sha(ROOT / 'data/test.csv'):
                raise ValueError('Evaluation test membership changed')
            if (record.get('training_source_identity') != source_identity
                    or record.get('training_kind') != training_kind
                    or record.get('training_source_folder') != str(folder)):
                raise ValueError('Evaluation training provenance changed')
        else:
            set_seed(seed)
            model = build_model(name, config['models'][name]['drop_path_rate']).to(device)
            checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
            if any(checkpoint.get(k) != v for k, v in source_identity.items()):
                raise ValueError('Selected checkpoint provenance differs from the completed run')
            if (checkpoint['epoch'] != status['best_epoch']
                    or checkpoint['validation']['accuracy'] != status['best_val_accuracy']
                    or checkpoint['validation']['loss'] != status['best_val_loss']):
                raise ValueError('Selected checkpoint epoch or validation metrics changed')
            if checkpoint['sparse_state'] is not None:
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
            record = {**identity(config, name, seed), 'selection_sha256': selection_sha, 'accuracy': metric['accuracy'],
                      'macro_f1': f1_score(metric['labels'], metric['predictions'], labels=[0,1,2,3], average='macro', zero_division=0),
                      'cross_entropy': metric['loss'], 'checkpoint_sha256': status['checkpoint_sha256'],
                      'training_kind': training_kind, 'training_source_folder': str(folder),
                      'training_source_identity': source_identity,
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
        raise ValueError('Request a nonempty, unique subset of the fifteen fixed recipes')
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', nargs='?', default='plan', choices=['plan', 'preflight', 'fit', 'select', 'evaluate', 'all'])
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
        print(f'{len(config["common"]["seeds"])*len(fresh_names(config, names))} new fits requested '
              f'({config["planned_new_fits"]} planned in total); '
              'All new fits start from random initialization; five completed fits are referenced unchanged. '
              'Three recipes per model; validation-only selection; no training/test launched.')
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
                for name in fresh_names(config, names):
                    require_preflight(config, name)
                    for seed in config['common']['seeds']:
                        require_fresh_run(run_dir(name, seed))
            device = None if args.stage == 'select' else require_device(wait=args.wait_for_gpu, queue_state=queue)
            # Recheck frozen files after any resource wait, before the first run.
            contract = verify_integrity(check_images=True)
            if args.stage == 'preflight':
                for name in names:
                    queue.update(state='preflight', model=name, updated_unix=time.time())
                    atomic_json(ROOT / 'outputs/queue_status.json', queue)
                    preflight(config, contract, name, device, args.preflight_attempt)
            if args.stage in ('fit', 'all'):
                for name in fresh_names(config, names):
                    for seed in config['common']['seeds']:
                        queue.update(state='running', model=name, seed=seed, updated_unix=time.time())
                        atomic_json(ROOT / 'outputs/queue_status.json', queue)
                        train_one(config, contract, name, seed, device)
                        queue['completed_fits'] += 1
            if args.stage in ('select', 'all'):
                select_recipe(config)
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

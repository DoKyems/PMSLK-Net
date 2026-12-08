"""Audited common training primitives copied from the sealed baseline runner."""
import contextlib, csv, hashlib, json, math, os, random, time, uuid
from pathlib import Path
ROOT = Path(__file__).resolve().parent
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


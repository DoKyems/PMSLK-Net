"""Sealed stem-excluded global pruning ablation: preserved dense parents -> exact global masks -> retraining."""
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

EXPERIMENT = 'global_pruning_no_stem_20261031'
NAMES = ['global_conv_all_no_stem', 'global_spatial_3_9_15_no_stem']
SEEDS = [1, 10, 11, 100, 110]
ARCHITECTURE = 'rgb_single_3x3_stride2_stage1_v1'
PARAMETERS = 10845028
STOP = {'enabled': True, 'monitor': 'val_loss', 'mode': 'min',
        'patience': 10, 'min_delta': 0.0, 'window': 5}
SELECT = {'monitor': 'val_loss', 'mode': 'min', 'min_delta': 0.0}

def validate_config(c):
    if (c['experiment_id'] != EXPERIMENT or list(c['models']) != NAMES
            or c['priority_order'] != NAMES or c['common']['seeds'] != SEEDS
            or c['removed_weights'] != 6690816 or c['excluded_prefixes'] != ['stem.']
            or c['new_training_stages'] != 10 or c['total_pipelines'] != 10
            or c['models'] != {NAMES[0]: {'target_kernels': None}, NAMES[1]: {'target_kernels': [3,9,15]}}):
        raise ValueError('Experiment scope changed')
    spec = c['retraining']
    expected = {'factory': 'pmslk_net', 'epochs': 500, 'batch_size': 64,
        'training_precision': 'float16', 'optimizer':'adamw', 'lr':1e-4,
        'weight_decay':0, 'betas':[0.9,0.999], 'eps':1e-8,
        'early_stopping':STOP, 'checkpoint_selection':SELECT,
        'decay_policy':'all_parameters', 'clip_grad_norm':None}
    if any(spec.get(k) != v for k,v in expected.items()) or spec['schedule']['kind'] != 'constant' or spec['schedule']['warmup_epochs'] != 0:
        raise ValueError('Historical retraining recipe changed')
    expected = {'amp_init_scale':128.0, 'num_workers':0, 'drop_last':False,
        'input_size':224, 'pretrained':False, 'validation_precision':'float32',
        'criterion':'cross_entropy', 'label_smoothing':0.0, 'ema':False, 'automatic_retry':False}
    if any(c['common'].get(k) != v for k,v in expected.items()):
        raise ValueError('Common protocol changed')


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
    if name not in NAMES or seed not in SEEDS or stage not in ('pruned','retrained'):
        raise ValueError('Unknown condition/seed/stage')
    return {'experiment':EXPERIMENT, 'recipe':name, 'seed':seed, 'stage':stage,
        'recipe_sha256':s.digest({'targets':c['models'][name], 'retraining':c['retraining'],
            'common':c['common'], 'removed_weights':c['removed_weights'], 'excluded_prefixes':c['excluded_prefixes']}),
        'seal_sha256':s.sha(ROOT/'provenance/seal.json'),
        'development_manifest_sha256':s.sha(ROOT/'data/development.csv'),
        'architecture_variant':ARCHITECTURE}


def folder(name, seed, stage):
    if name not in NAMES or seed not in SEEDS or stage not in ('dense', 'pruned', 'retrained'):
        raise ValueError('Unsafe pipeline path')
    return s.inside(ROOT / 'outputs/training' / name / f'seed_{seed}' / stage)

def target_masks(m, name):
    import torch
    if name not in NAMES: raise ValueError('Unknown target policy')
    return {f'{key}.weight':layer for key,layer in m.named_modules()
        if isinstance(layer,torch.nn.Conv2d) and not key.startswith('stem.')
        and (name == NAMES[0] or layer.kernel_size in ((3,3),(9,9),(15,15)))}


def prune_global(m, name):
    import torch
    import torch.nn.utils.prune as prune
    before = {k:v.detach().clone() for k,v in m.state_dict().items()}
    targets = target_masks(m,name)
    expected_tensors = 12 if name == NAMES[0] else 9
    if len(targets) != expected_tensors: raise ValueError('Unexpected convolution target count')
    prune.global_unstructured([(layer,'weight') for layer in targets.values()],
        pruning_method=prune.L1Unstructured, amount=6690816)
    masks = {k:v.weight_mask.detach().bool().clone() for k,v in targets.items()}
    for layer in targets.values(): prune.remove(layer,'weight')
    after = m.state_dict()
    for key in before:
        if key not in masks and not torch.equal(before[key],after[key]):
            raise ValueError('Pruning changed an excluded tensor: '+key)
    if not all(p.requires_grad for k,p in m.named_parameters() if k.startswith('stem.')):
        raise ValueError('Stem must remain trainable')
    validate_masks(m,masks)
    return masks


def validate_masks(m,masks):
    import torch
    if not any(set(masks)==set(target_masks(m,name)) for name in NAMES):
        raise ValueError('Mask keys differ from the declared no-stem target sets')
    if any(k.startswith('stem.') for k in masks): raise ValueError('Stem mask forbidden')
    params=dict(m.named_parameters())
    if sum(v.numel()-int(v.count_nonzero()) for v in masks.values()) != 6690816:
        raise ValueError('Global removed-weight count changed')
    for key,keep in masks.items():
        param=params[key]
        if keep.dtype != torch.bool or keep.shape != param.shape:
            raise ValueError('Invalid mask: '+key)
        if bool(param.detach()[~keep.to(param.device)].count_nonzero()):
            raise ValueError('Masked coordinates regrew: '+key)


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
    source = source_record(seed) if stage == 'pruned' else {
        'stage':'pruned', 'checkpoint_sha256':s.sha(folder(name,seed,'pruned')/'best.pt'),
        'status_sha256':s.sha(folder(name,seed,'pruned')/'status.json')}
    if saved.get('source') != source or status.get('source') != source:
        raise ValueError('Parent source chain changed')
    m=model();m.load_state_dict(saved['state_dict'],strict=True);s.check_state(m)
    validate_masks(m,saved['masks'])
    if set(saved['masks']) != set(target_masks(m,name)): raise ValueError('Wrong condition masks')
    if stage == 'pruned':
        dense=torch.load(source['checkpoint_path'],map_location='cpu',weights_only=True)
        for key,value in dense.items():
            if key not in saved['masks'] and not torch.equal(value,saved['state_dict'][key]):
                raise ValueError('Pruned artifact changed an excluded tensor')
    else:
        original=torch.load(folder(name,seed,'pruned')/'best.pt',map_location='cpu',weights_only=True)['masks']
        if set(original)!=set(saved['masks']) or any(not torch.equal(v,saved['masks'][k]) for k,v in original.items()):
            raise ValueError('Fixed masks changed during retraining')
    del m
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

def preflight(c,contract,name,device,attempt='attempt_1'):
    import torch
    from snapshot.utils.amp import autocast_context,make_grad_scaler,backward_and_step
    if not attempt or any(ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for ch in attempt):
        raise ValueError('Unsafe preflight attempt')
    path=s.inside(ROOT/'outputs/preflight'/attempt/name);s.require_fresh_run(path);path.mkdir(parents=True)
    status={'recipe':name,'seal_sha256':s.sha(ROOT/'provenance/seal.json'),'state':'running','checks':[],
        'purpose':'Disposable full/partial hardware update and fixed-mask check; no fit checkpoint produced'}
    s.atomic_json(path/'status.json',status);m=fixed=opt=None
    try:
        s.set_seed(1);m=model();source=source_record(1)
        m.load_state_dict(torch.load(source['checkpoint_path'],map_location='cpu',weights_only=True),strict=True)
        masks=prune_global(m,name);m=m.to(device);fixed=FixedMasks(m,masks)
        spec=c['retraining'];opt=s.build_optimizer(m,spec,spec['lr']);scaler=make_grad_scaler(device,True,128.0)
        train=[r for r in s.rows('development.csv') if r['role']=='train']
        val=[r for r in s.rows('development.csv') if r['role']=='validation']
        partial=len(train)%spec['batch_size']
        for kind,rows in [('full',train[:spec['batch_size']]),('partial',train[-partial:])]:
            x,y=next(iter(s.make_loader(rows,contract,len(rows),1,False)));x,y=x.to(device),y.to(device)
            m.train();torch.cuda.reset_peak_memory_stats(device)
            stem=next(p for key,p in m.named_parameters() if key.startswith('stem.') and p.ndim==4)
            before=stem.detach().clone()
            for skips in range(32):
                opt.zero_grad(set_to_none=True)
                with autocast_context(device,True):
                    logits=m(x);loss=torch.nn.functional.cross_entropy(logits,y)
                s.require_finite(logits,'preflight logits');s.require_finite(loss,'preflight loss')
                step=backward_and_step(loss,opt,scaler)
                if step.succeeded:
                    fixed.apply();break
            else: raise FloatingPointError('No successful preflight update')
            s.check_state(m,opt);validate_masks(m,fixed.masks)
            if torch.equal(before,stem.detach()): raise ValueError('Stem did not update in disposable retraining check')
            status['checks'].append({'stage':'retrained','kind':kind,'batch_size':len(y),'successful_optimizer_updates':1,
                'amp_skips':skips,'peak_allocated_bytes':torch.cuda.max_memory_allocated(device),'fixed_masks_verified':True,'stem_update_verified':True})
            s.atomic_json(path/'status.json',status);del x,y,logits,loss,before
        metrics=s.evaluate_loader(m,s.make_loader(val[:spec['batch_size']],contract,spec['batch_size'],1,False),device)
        status.update(state='completed',fp32_validation_passed=True,fp32_validation_loss=metrics['loss'],
            removed_weights=6690816,stem_unchanged_at_pruning=True,source=source,finished_unix=time.time())
        s.atomic_json(path/'status.json',status)
    except BaseException as exc:
        status.update(state='failed',error_type=type(exc).__name__,error=str(exc));s.atomic_json(path/'status.json',status);raise
    finally:
        if fixed: fixed.close()
        del m,fixed,opt
        gc.collect();torch.cuda.empty_cache()


def require_preflight(name):
    for path in sorted((ROOT/'outputs/preflight').glob(f'*/{name}/status.json'),reverse=True):
        status=s.read(path)
        if (status.get('state')=='completed' and status.get('seal_sha256')==s.sha(ROOT/'provenance/seal.json')
            and status.get('fp32_validation_passed') is True and status.get('removed_weights')==6690816
            and [(x['kind'],x['batch_size'],x['successful_optimizer_updates']) for x in status['checks']]==[('full',64,1),('partial',1,1)]
            and all(x['fixed_masks_verified'] and x['stem_update_verified'] for x in status['checks'])):
            return {'path':str(path.relative_to(ROOT)),'sha256':s.sha(path)}
    raise RuntimeError('Current sealed full/partial preflight required: '+name)


def prune_stage(c,name,seed,device):
    import torch
    if complete(c,name,seed,'pruned'): return
    source=source_record(seed)
    path=folder(name,seed,'pruned');s.require_fresh_run(path);path.mkdir(parents=True)
    ident=identity(c,name,seed,'pruned');status={**ident,'source':source,'state':'running'}
    s.atomic_json(path/'status.json',status)
    m=None
    try:
        m=model()
        m.load_state_dict(torch.load(source['checkpoint_path'],map_location='cpu',weights_only=True),strict=True)
        s.check_state(m)
        masks=prune_global(m,name)
        saved=payload(m,ident,0,{'loss':0.,'accuracy':0.},masks,source)
        saved['validation']=None;saved['purpose']='Exact global magnitude mask transform, stem excluded; no training or score relabeling'
        s.atomic_checkpoint(path/'best.pt',saved)
        status.update(state='completed',checkpoint_sha256=s.sha(path/'best.pt'),
            mask_counts={k:{'total':v.numel(),'retained':int(v.count_nonzero())} for k,v in masks.items()},
            removed_weights=6690816,retained_parameter_positions=4154212,
            stem_unchanged_at_pruning=True,stem_trainable_during_retraining=True,finished_unix=time.time())
        s.atomic_json(path/'status.json',status)
    except BaseException as exc:
        status.update(state='failed',error_type=type(exc).__name__,error=str(exc));s.atomic_json(path/'status.json',status);raise
    finally:
        del m
        gc.collect();torch.cuda.empty_cache()


def train_stage(c, contract, name, seed, stage, device):
    import torch
    from snapshot.utils.amp import autocast_context, make_grad_scaler, backward_and_step, amp_metadata
    if stage != 'retrained':
        raise ValueError('This experiment only retrains preserved dense parents after global pruning')
    if complete(c, name, seed, stage):
        return
    preflight_record = require_preflight(name)
    source = None
    if stage == 'retrained':
        if not complete(c, name, seed, 'pruned'):
            raise RuntimeError('Pruning must complete before retraining')
        parent = folder(name, seed, 'pruned')
        source = {'stage': 'pruned', 'checkpoint_sha256': s.sha(parent / 'best.pt'), 'status_sha256': s.sha(parent / 'status.json')}
    spec = c['retraining']
    ident = identity(c, name, seed, stage)
    path = folder(name, seed, stage)
    s.require_fresh_run(path); path.mkdir(parents=True)
    status = {**ident, 'source': source, 'state': 'running', 'started_unix': time.time(),
              'spec': spec, 'epoch': 0, 'successful_optimizer_steps': 0, 'overflow_skipped_steps': 0,
              'preflight': preflight_record, 'gpu': torch.cuda.get_device_name(device),
              'initialization': 'original dense checkpoint with fixed global masks excluding stem',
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
    registry=s.read(ROOT/'provenance/dense_sources.json')
    if (registry['development_manifest_sha256'] != s.sha(ROOT/'data/development.csv')
        or registry['architecture_variant'] != ARCHITECTURE or [r['seed'] for r in registry['runs']] != SEEDS):
        raise ValueError('Dense registry identity changed')
    for run in registry['runs']:
        for kind in ('dense_checkpoint','dense_metadata','dense_history'):
            path=Path(run[kind+'_path']).resolve()
            if not path.is_relative_to(PROJECT.resolve()) or s.sha(path)!=run[kind+'_sha256']:
                raise ValueError('Original dense artifact bytes changed')
        meta=s.read(run['dense_metadata_path'])
        if (meta['seed']!=run['seed'] or meta['architecture_variant']!=ARCHITECTURE
            or meta['dataset_fingerprint']!=s.read(ROOT/'data/contract.json')['dataset_fingerprint']
            or meta['output_checkpoint_sha256']!=run['dense_checkpoint_sha256']
            or meta['selected_split_fingerprint']!=run['historical_dense_split_fingerprint']):
            raise ValueError('Original dense identity differs')
    for record in s.read(ROOT/'provenance/historical_global_sources.json'):
        path=Path(record['metadata_path']).resolve()
        if not path.is_relative_to(PROJECT.resolve()) or s.sha(path)!=record['metadata_sha256']:
            raise ValueError('Historical global source provenance changed')
        meta=s.read(path)
        dense=next(r for r in registry['runs'] if r['seed']==record['seed'])
        if meta['source_checkpoint_sha256']!=dense['dense_checkpoint_sha256'] or meta['global_prune_count']!=6690816:
            raise ValueError('New and historical global conditions must use identical dense parents and counts')
    return registry

def source_record(seed):
    run=next(r for r in control_record()['runs'] if r['seed']==seed)
    return {'stage':'preserved_original_dense','seed':seed,
        'checkpoint_path':run['dense_checkpoint_path'],'checkpoint_sha256':run['dense_checkpoint_sha256'],
        'metadata_path':run['dense_metadata_path'],'metadata_sha256':run['dense_metadata_sha256'],
        'history_path':run['dense_history_path'],'history_sha256':run['dense_history_sha256']}


def selection_payload(c):
    candidates=[]
    for name in NAMES:
        runs=[]
        for seed in SEEDS:
            for stage in ('pruned','retrained'):
                status=complete(c,name,seed,stage)
                if not status: raise RuntimeError('All ten retrained fits required before test gate')
            path=folder(name,seed,'retrained')
            runs.append({'seed':seed,'best_epoch':status['best_epoch'],'best_val_loss':status['best_val_loss'],
                'checkpoint_path':str(path/'best.pt'),'checkpoint_sha256':status['checkpoint_sha256'],
                'history_sha256':status['history_sha256'],'status_sha256':s.sha(path/'status.json')})
        candidates.append({'id':name,'kind':'fresh_pipeline','mean_val_loss':sum(r['best_val_loss'] for r in runs)/5,'runs':runs})
    return {'experiment':EXPERIMENT,'seal_sha256':s.sha(ROOT/'provenance/seal.json'),
        'selection_metric':'Each checkpoint is earliest minimum raw validation CE; all declared conditions evaluated',
        'selected_id':None,'candidates':candidates,'completed_new_pipelines':10,'completed_training_stages':10,
        'test_policy':'No condition or seed chosen by test; both controlled ablations reported'}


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
                    prune_stage(c, name, seed, device)
                    train_stage(c, contract, name, seed, 'retrained', device)
        elif args.command == 'evaluate':
            evaluate(c, contract, device)
        s.atomic_json(ROOT / 'outputs/queue_status.json', {'state': args.command + '_completed', 'pid': os.getpid(), 'finished_unix': time.time()})

if __name__ == '__main__':
    main()

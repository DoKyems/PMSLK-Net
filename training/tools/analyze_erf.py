"""Initial/final ERF from the four approved trained models; never trains.

Run from the validated medicalaifinal environment, using a new output directory.
The positive input-gradient definition follows RepLKNet's official ERF script.
Absolute gradients are retained as a predeclared sign-sensitivity check.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

from configs import brisc2025 as config
from tools.train import create_model
from utils.main_checkpoint import validate_main_masks
from utils.amp import require_finite_model_state
from utils.checkpointing import atomic_json_dump, validate_checkpoint_metadata
from utils.runtime import require_validated_runtime, runtime_provenance
from utils.submission_contract import validate_main_submission_contract

MODELS = ('MSLKNet', 'densenet121', 'xception', 'resnet18')
LABELS = {'MSLKNet': 'MSLKNet 50/70', 'densenet121': 'DenseNet-121',
          'xception': 'Xception', 'resnet18': 'ResNet-18'}
STAGES = ('initial', 'final')
METHODS = ('positive', 'absolute')
STAGE_SPECS = {
    'MSLKNet': [('stages.0', [96, 112, 112], 2), ('stages.2', [384, 28, 28], 8)],
    'densenet121': [('features.denseblock1', [256, 56, 56], 4),
                    ('relu(features.norm5)', [1024, 7, 7], 32)],
    'xception': [('block1', [128, 55, 55], 4), ('act4', [2048, 7, 7], 32)],
    'resnet18': [('layer1', [64, 56, 56], 4), ('layer4', [512, 7, 7], 32)],
}
# Nominal pixel-centre coordinates of the selected central feature, with input
# pixel centres numbered 0..223. Native padding/strides give different offsets.
INPUT_ANCHORS = {'MSLKNet': [112, 112], 'densenet121': [112, 110],
                 'xception': [111, 99], 'resnet18': [112, 96]}
STRIDE2_SPECS = {
    'MSLKNet': STAGE_SPECS['MSLKNet'],
    'densenet121': [('features.relu0', [64, 112, 112], 2), STAGE_SPECS['densenet121'][1]],
    'xception': [('act2', [64, 109, 109], 2), STAGE_SPECS['xception'][1]],
    'resnet18': [('relu (after bn1)', [64, 112, 112], 2), STAGE_SPECS['resnet18'][1]],
}
STRIDE2_DEPTH = {
    'MSLKNet': {'max_conv_depth': 3, 'max_spatial_conv_depth': 2, 'theoretical_rf_side': 31},
    'densenet121': {'max_conv_depth': 1, 'max_spatial_conv_depth': 1, 'theoretical_rf_side': 7},
    'xception': {'max_conv_depth': 2, 'max_spatial_conv_depth': 2, 'theoretical_rf_side': 7},
    'resnet18': {'max_conv_depth': 1, 'max_spatial_conv_depth': 1, 'theoretical_rf_side': 7},
}


def stage_specs(initial_level):
    require(initial_level in ('native_stage', 'output_stride2'), 'Unknown initial measurement level')
    return STRIDE2_SPECS if initial_level == 'output_stride2' else STAGE_SPECS


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, values):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mass_area(gradient_map, fraction):
    """Smallest number of highest-mass pixels reaching fraction; percent input area.

    Zero maps have an undefined area (NaN), never a misleading zero area.
    This is a ranked-pixel support measure, not a bounding box or the theoretical RF.
    """
    array = np.asarray(gradient_map, dtype=np.float64)
    require(np.isfinite(array).all() and (array >= 0).all(), 'Invalid gradient map')
    require(0 < fraction <= 1, 'Invalid mass fraction')
    total = array.sum()
    if total == 0:
        return float('nan')
    ranked = np.sort(array.ravel())[::-1]
    count = min(np.searchsorted(np.cumsum(ranked), total * fraction) + 1, array.size)
    return float(100 * count / array.size)


def feature_pair(model, name, x, initial_level='native_stage'):
    """Expose native stage outputs, preserving the native final feature computation."""
    if name == 'MSLKNet':
        x = model.stem(x)
        early = model.stages[0](x)
        x = early
        for stage in model.stages[1:]:
            x = stage(x)
        return early, x
    if name == 'resnet18':
        stem = model.relu(model.bn1(model.conv1(x)))
        stage1 = model.layer1(model.maxpool(stem))
        early = stem if initial_level == 'output_stride2' else stage1
        return early, model.layer4(model.layer3(model.layer2(stage1)))
    if name == 'densenet121':
        early = None
        for layer_name, layer in model.features.named_children():
            x = layer(x)
            if layer_name == ('relu0' if initial_level == 'output_stride2' else 'denseblock1'):
                early = x.clone()
        return early, F.relu(x, inplace=False)
    if name == 'xception':
        captured = []
        # Clone protects the selected activation from downstream in-place operations.
        selected_module = model.act2 if initial_level == 'output_stride2' else model.block1
        hook = selected_module.register_forward_hook(lambda _m, _i, y: captured.append(y.clone()))
        try:
            final = model.forward_features(x)
        finally:
            hook.remove()
        return captured[0], final
    raise ValueError(name)


def head_logits(model, name, feature):
    if name == 'xception':
        return model.forward_head(feature)
    pooled = F.adaptive_avg_pool2d(feature, (1, 1)).flatten(1)
    return model.classifier(pooled) if name == 'densenet121' else model.fc(pooled)


def single_stage(model, name, stage, x, initial_level='native_stage'):
    """Independent early-only forward for auditing the two-stage extraction."""
    if stage == 'final':
        return feature_pair(model, name, x, initial_level)[1]
    if name == 'MSLKNet':
        return model.stages[0](model.stem(x))
    if name == 'resnet18':
        stem = model.relu(model.bn1(model.conv1(x)))
        return stem if initial_level == 'output_stride2' else model.layer1(model.maxpool(stem))
    if name == 'densenet121':
        for layer_name, layer in model.features.named_children():
            x = layer(x)
            if layer_name == ('relu0' if initial_level == 'output_stride2' else 'denseblock1'):
                return x
    if name == 'xception':
        x = model.act1(model.bn1(model.conv1(x)))
        x = model.act2(model.bn2(model.conv2(x)))
        return x if initial_level == 'output_stride2' else model.block1(x)
    raise ValueError(name)


def objective(features):
    return F.relu(features[:, :, features.shape[2] // 2, features.shape[3] // 2]).sum()


def gradients(model, name, x, initial_level='native_stage'):
    early, final = feature_pair(model, name, x, initial_level)
    features = (early, final)
    maps = {}
    for index, stage in enumerate(STAGES):
        feature = features[index]
        require(list(feature.shape[1:]) == stage_specs(initial_level)[name][index][1],
                f'Unexpected feature shape: {name} {stage}: {feature.shape}')
        grad = torch.autograd.grad(objective(feature), x, retain_graph=index == 0)[0]
        require(bool(torch.isfinite(grad).all()), f'Non-finite gradient: {name} {stage}')
        maps[stage] = {
            'positive': grad.clamp_min(0).sum(1).detach().cpu().numpy(),
            'absolute': grad.abs().sum(1).detach().cpu().numpy(),
        }
    return maps


def checkpoint_jobs(seeds, allowed_splits):
    evidence = {
        'MSLKNet': ROOT / 'results/main_sweep/eval_20260914_full50_v2/seed_results.csv',
        'densenet121': ROOT / 'results/baseline_additions/final_20260915_1240/seed_results.csv',
        'xception': ROOT / 'results/reused/seed_results.csv',
        'resnet18': ROOT / 'results/reused/seed_results.csv',
    }
    protocol = read_json(ROOT / 'configs/submission_protocol.json')
    jobs = []
    for name in MODELS:
        candidates = rows(evidence[name])
        for seed in seeds:
            found = [r for r in candidates if r['Model'] == name and int(r['Seed']) == seed
                     and (r.get('Ratio') == '50/70' if name == 'MSLKNet'
                          else r.get('Type', 'trained') == 'trained')]
            require(len(found) == 1, f'Expected unique validated result: {name} seed {seed}')
            record = found[0]
            checkpoint = ROOT / record.get('Checkpoint', record.get('CheckpointPath'))
            require(checkpoint.resolve().is_relative_to(ROOT), 'Checkpoint outside project')
            require(sha(checkpoint) == record['CheckpointSHA256'], f'Changed checkpoint: {checkpoint}')
            metadata = checkpoint.parent / ('retraining_metadata.json' if name == 'MSLKNet' else 'training_metadata.json')
            meta = validate_checkpoint_metadata(
                checkpoint, metadata, expected_model_name=name, expected_seed=seed,
                expected_dataset_name=config.dataset_name,
                expected_dataset_fingerprint=config.dataset_fingerprint,
                expected_ratio_label='50_70%' if name == 'MSLKNet' else None,
                expected_architecture_variant=protocol['architecture_variant'] if name == 'MSLKNet' else None)
            for field in ('split_fingerprint', 'selected_split_fingerprint'):
                require(meta[field] in allowed_splits, f'Unverified {field}: {checkpoint}')
            require(meta['selected_train_samples'] == 3969 and meta['selected_validation_samples'] == 993,
                    f'Wrong training fraction: {checkpoint}')
            require(meta.get('run_status') in (None, 'completed'), f'Unfinished checkpoint: {checkpoint}')
            if name != 'MSLKNet':
                require(meta['pretrained_weights'] is False, f'Unexpected pretraining: {checkpoint}')
            if 'TrainingMetadataSHA256' in record:
                require(sha(metadata) == record['TrainingMetadataSHA256'], f'Metadata changed: {metadata}')
            jobs.append({'model': name, 'seed': seed, 'checkpoint': checkpoint.relative_to(ROOT).as_posix(),
                         'checkpoint_sha256': sha(checkpoint), 'metadata': metadata.relative_to(ROOT).as_posix(),
                         'metadata_sha256': sha(metadata), 'split_fingerprint': meta['selected_split_fingerprint'],
                         'evidence_table': evidence[name].relative_to(ROOT).as_posix(),
                         'evidence_table_sha256': sha(evidence[name])})
    return jobs


def cohort(images_per_class):
    """Deterministic, class-balanced sample, without model outputs or visual selection."""
    manifest = ROOT / 'results/main_sweep/eval_20260914_full50_v2/test_manifest.csv'
    records = rows(manifest)
    dataset = datasets.ImageFolder(config.test_dir)
    require(tuple(dataset.classes) == config.class_names and len(dataset) == 894, 'Unexpected test dataset')
    actual = {(Path(p).relative_to(config.test_dir).as_posix(), str(target)) for p, target in dataset.samples}
    require(actual == {(r['image'], r['target']) for r in records}, 'Test membership changed')
    for r in records:
        require(sha(Path(config.test_dir) / r['image']) == r['sha256'], f"Changed test image: {r['image']}")
    selected = []
    for target in range(4):
        pool = [r for r in records if int(r['target']) == target]
        require(len(pool) >= images_per_class, 'Insufficient class images')
        pool.sort(key=lambda r: hashlib.sha256(('erf-cohort-v1|42|' + r['image']).encode()).hexdigest())
        selected.extend(pool[:images_per_class])
    transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    images = torch.stack([transform(dataset.loader(str(Path(config.test_dir) / r['image']))) for r in selected])
    return selected, images, manifest


def load_job(job, device):
    name = job['model']
    model = create_model(name, 4)
    state = torch.load(ROOT / job['checkpoint'], map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    require_finite_model_state(model, job['checkpoint'])
    if name == 'MSLKNet':
        require(sum(p.numel() for p in model.parameters()) == 10845028, 'Wrong MSLKNet architecture')
        pruned = ROOT / f"outputs/brisc2025/checkpoints/proposed_model/MSLKNet/pruned/50_70%/pruned_model_seed{job['seed']}.pt"
        validate_main_masks(pruned, model, seed=job['seed'], ratio_label='50_70%')
        job['mask_path'] = str(pruned.relative_to(ROOT)).replace('\\', '/') + '.masks.pt'
        job['mask_sha256'] = sha(ROOT / job['mask_path'])
    model.eval().requires_grad_(False).to(device)
    job['parameters'] = sum(p.numel() for p in model.parameters())
    job['implementation_file'] = inspect.getfile(type(model))
    job['implementation_sha256'] = sha(job['implementation_file'])
    return model


def verify_extraction(model, name, images, device, initial_level='native_stage'):
    """Compare native logits; early-only gradients; single-image vs batch gradients."""
    x = images[:2].to(device).requires_grad_(True)
    with torch.no_grad():
        early, final = feature_pair(model, name, x, initial_level)
        modules = {'MSLKNet': model.stages[0]} if name == 'MSLKNet' else {}
        if name == 'resnet18':
            modules[name] = model.relu if initial_level == 'output_stride2' else model.layer1
        elif name == 'densenet121':
            modules[name] = model.features.relu0 if initial_level == 'output_stride2' else model.features.denseblock1
        elif name == 'xception':
            modules[name] = model.act2 if initial_level == 'output_stride2' else model.block1
        captured = []
        hook = modules[name].register_forward_hook(lambda _m, _i, y: captured.append(y.clone()))
        try:
            native = model(x)
        finally:
            hook.remove()
        require(len(captured) == 1, 'Ambiguous native early activation')
        torch.testing.assert_close(early, captured[0], rtol=0, atol=0)
        extracted = head_logits(model, name, final)
        torch.testing.assert_close(native, extracted, rtol=2e-5, atol=2e-5)
    batch = gradients(model, name, x, initial_level)
    solo_x = images[:1].to(device).requires_grad_(True)
    solo = gradients(model, name, solo_x, initial_level)
    errors = {}
    for stage in STAGES:
        a, b = batch[stage]['positive'][0], solo[stage]['positive'][0]
        error = float(np.abs(a - b).sum() / max(float(np.abs(b).sum()), 1e-30))
        require(error < 0.002, f'Batch-dependent ERF: {name} {stage}: {error}')
        errors[stage + '_batch_relative_l1'] = error
    independent_x = images[:1].to(device).requires_grad_(True)
    out = single_stage(model, name, 'initial', independent_x, initial_level)
    independent_grad = torch.autograd.grad(objective(out), independent_x)[0].clamp_min(0).sum(1)
    torch.testing.assert_close(independent_grad.cpu(), torch.from_numpy(solo['initial']['positive']), rtol=2e-5, atol=2e-5)
    return {'native_logits_max_abs_error': float((native - extracted).abs().max()),
            'native_early_activation_exactly_equal': True, 'early_only_gradient_agrees': True, **errors}


def summarize(output, seeds):
    seed_rows = rows(output / 'seed_metrics.csv')
    summary = []
    for name in MODELS:
        for stage in STAGES:
            for method in METHODS:
                selected = [r for r in seed_rows if r['model'] == name and r['stage'] == stage and r['method'] == method]
                require({int(r['seed']) for r in selected} == set(seeds), 'Incomplete seed set')
                record = {'model': name, 'stage': stage, 'method': method, 'seeds': len(seeds)}
                for metric in ('A50_percent', 'A90_percent', 'A95_percent'):
                    values = [float(r[metric]) for r in selected]
                    record[metric + '_mean'] = float(np.mean(values))
                    record[metric + '_sd'] = float(np.std(values, ddof=1)) if len(seeds) > 1 else 0.0
                record['zero_image_maps'] = sum(int(r['zero_image_maps']) for r in selected)
                summary.append(record)
    write_csv(output / 'summary.csv', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--images-per-class', default=32, type=int)
    parser.add_argument('--batch-size', default=4, type=int)
    parser.add_argument('--initial-level', choices=('native_stage', 'output_stride2'), default='native_stage')
    parser.add_argument('--smoke', action='store_true', help='One seed and one image/class; clearly labelled nonfinal')
    args = parser.parse_args()
    output = args.output.resolve()
    require(output.is_relative_to(ROOT), 'Outputs must stay inside MSLKFINAL')
    require(not output.exists(), 'Output already exists; choose a new directory')
    require(args.batch_size > 0 and args.images_per_class > 0, 'Counts must be positive')
    require_validated_runtime()
    require(torch.cuda.is_available(), 'Validated CUDA runtime required')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda')
    protocol = read_json(ROOT / 'configs/submission_protocol.json')
    seeds = [1] if args.smoke else protocol['training_seeds']
    print('Checking copied data, split membership and checkpoint evidence...', flush=True)
    contract = validate_main_submission_contract(check_existing=False)
    jobs = checkpoint_jobs(seeds, {contract['current_split_fingerprint'], contract['verified_legacy_split_fingerprint']})
    selected, images, manifest = cohort(1 if args.smoke else args.images_per_class)
    output.mkdir(parents=True)
    (output / 'maps').mkdir()
    write_csv(output / 'image_manifest.csv', selected)
    spec = {
        'analysis': 'Initial and final input-gradient ERF', 'smoke_only': args.smoke,
        'created_utc': datetime.now(timezone.utc).isoformat(), 'models': list(MODELS), 'seeds': seeds,
        'initial_level': args.initial_level,
        'stage_definitions': stage_specs(args.initial_level),
        'initial': ('MSLKNet first multi-scale stage; baseline stem activation before first pooling/block downsampling; native output stride 2'
                    if args.initial_level == 'output_stride2' else 'End of first feature stage after stem'),
        'early_depth': STRIDE2_DEPTH if args.initial_level == 'output_stride2' else None,
        'endpoint_selection': ('User-requested resolution alignment after inspecting the earlier native-stage comparison; endpoints fixed before this run'
                               if args.initial_level == 'output_stride2' else 'First native feature stage'),
        'resolution_exception': ('Xception act2 is 109x109 at output stride 2 because of valid padding; no native 112x112 activation exists for a 224x224 input; no resizing, added padding or model changes'
                                 if args.initial_level == 'output_stride2' else None),
        'native_input_anchors_xy': INPUT_ANCHORS,
        'spatial_alignment': 'Central native feature cell; original input coordinates; no recentering, warping, or per-model crop',
        'final': 'Last spatial feature immediately before global average pooling',
        'objective': 'Sum over channels of ReLU(feature at floor(H/2), floor(W/2))',
        'positive': 'Sum over RGB channels of max(d objective / d input, 0)',
        'absolute': 'Sum over RGB channels of abs(d objective / d input); sign-sensitivity analysis',
        'aggregation': 'Arithmetic mean of raw image maps within each seed; normalize each seed mean to unit mass; equal-weight seed mean for display',
        'area': 'Aq = smallest number of highest-mass pixels reaching q% gradient mass / (224*224) * 100; seed mean +/- sample SD',
        'zero_policy': 'Retain and count zero maps; undefined per-image area is blank; abort if a whole seed-stage map is zero',
        'theoretical_support_tolerance': 'MSLKNet outside-support gradient mass fraction <= 1e-6; retain all numerical residuals without clipping',
        'cohort': 'Fixed class-balanced sample of cleaned test images; no correctness or visual filtering',
        'sampling': 'Per-class SHA256 ranking of erf-cohort-v1|42|relative_image_path; first N',
        'images_per_class': len(selected) // 4, 'images': len(selected), 'class_names': list(config.class_names),
        'preprocessing': 'RGB; torchvision Resize((224,224)), bilinear antialias=True; ToTensor; no normalization or augmentation',
        'dataset_fingerprint': config.dataset_fingerprint, 'full_test_manifest': manifest.relative_to(ROOT).as_posix(),
        'full_test_manifest_sha256': sha(manifest), 'sample_manifest_sha256': sha(output / 'image_manifest.csv'),
        'precision': 'FP32; no autocast; cuDNN and matmul TF32 disabled; deterministic cuDNN; eval mode',
        'batch_size': args.batch_size, 'training_executed': False, 'runtime': runtime_provenance(),
        'code_sha256': {p: sha(ROOT / p) for p in ['tools/analyze_erf.py', 'tools/train.py', 'models/model_zoo.py', 'configs/submission_protocol.json']},
        'method_reference': 'https://github.com/DingXiaoH/RepLKNet-pytorch/blob/main/erf/visualize_erf.py',
        'interpretation': 'Descriptive architecture-level sensitivity at the recorded feature resolution, depth and channel count; no kernel-only causal inference, tumor-localization claim, or patient-independence claim',
    }
    atomic_json_dump(spec, output / 'protocol.json')
    atomic_json_dump(contract, output / 'split_verification.json')
    atomic_json_dump(jobs, output / 'checkpoint_manifest.json')
    started = time.monotonic()
    seed_records, image_records, checks = [], [], []
    status = {'status': 'running', 'total_checkpoints': len(jobs), 'completed_checkpoints': 0,
              'images_per_checkpoint': len(images), 'training_executed': False}
    try:
        for index, job in enumerate(jobs):
            name, seed = job['model'], job['seed']
            status.update(current_model=name, current_seed=seed, completed_images=0)
            atomic_json_dump(status, output / 'status.json')
            model = load_job(job, device)
            buffers_before = {n: b.detach().cpu().clone() for n, b in model.named_buffers()}
            check = verify_extraction(model, name, images, device, args.initial_level)
            sums = {(stage, method): np.zeros((224, 224), np.float64) for stage in STAGES for method in METHODS}
            zero_counts = {key: 0 for key in sums}
            for start in range(0, len(images), args.batch_size):
                x = images[start:start + args.batch_size].to(device).requires_grad_(True)
                batch_maps = gradients(model, name, x, args.initial_level)
                for stage in STAGES:
                    for method in METHODS:
                        batch = batch_maps[stage][method]
                        sums[stage, method] += batch.sum(axis=0, dtype=np.float64)
                        for offset, value in enumerate(batch):
                            total = float(value.sum(dtype=np.float64))
                            zero_counts[stage, method] += total == 0
                            record = {'model': name, 'seed': seed, 'stage': stage, 'method': method,
                                      'image': selected[start + offset]['image'], 'gradient_mass': total}
                            for q in (50, 90, 95):
                                record[f'A{q}_percent'] = mass_area(value, q / 100) if total > 0 else ''
                            image_records.append(record)
                status.update(completed_images=min(start + args.batch_size, len(images)), elapsed_seconds=round(time.monotonic() - started, 1))
                atomic_json_dump(status, output / 'status.json')
            saved = {}
            for (stage, method), value in sums.items():
                value /= len(images)
                require(value.sum() > 0, f'Entire seed-stage map is zero: {name}/{seed}/{stage}/{method}')
                outside_fraction = ''
                if name == 'MSLKNet' or (stage == 'initial' and args.initial_level == 'output_stride2'):
                    # Derived from kernels/strides: RF=3+28=31, then +28+56=115.
                    radius = (15 if name == 'MSLKNet' else 3) if stage == 'initial' else 57
                    anchor = INPUT_ANCHORS[name][STAGES.index(stage)]
                    outside = value.copy()
                    outside[anchor-radius:anchor+radius+1, anchor-radius:anchor+radius+1] = 0
                    outside_fraction = float(outside.sum() / value.sum())
                    require(outside_fraction <= 1e-6, f'Gradient exceeds theoretical RF tolerance: {name}/{stage}: {outside_fraction}')
                saved[f'{stage}_{method}_raw_mean'] = value
                saved[f'{stage}_{method}_unit_mass'] = value / value.sum()
                record = {'model': name, 'seed': seed, 'stage': stage, 'method': method,
                          'images': len(images), 'zero_image_maps': zero_counts[stage, method],
                          'mean_raw_mass': float(value.sum()),
                          'theoretical_support_outside_mass_fraction': outside_fraction}
                for q in (50, 90, 95):
                    record[f'A{q}_percent'] = mass_area(value, q / 100)
                seed_records.append(record)
            np.savez_compressed(output / 'maps' / f'{name}_seed{seed}.npz', **saved)
            for n, b in model.named_buffers():
                require(torch.equal(b.detach().cpu(), buffers_before[n]), f'Changed model buffer: {name}/{n}')
            require(all(p.grad is None for p in model.parameters()), 'Unexpected parameter gradients')
            require(sha(ROOT / job['checkpoint']) == job['checkpoint_sha256'], 'Checkpoint changed during ERF')
            require(sha(ROOT / job['metadata']) == job['metadata_sha256'], 'Metadata changed during ERF')
            checks.append({'model': name, 'seed': seed, **check, 'checkpoint_unchanged': True, 'buffers_unchanged': True})
            status.update(completed_checkpoints=index + 1)
            write_csv(output / 'seed_metrics.csv', seed_records)
            write_csv(output / 'image_metrics.csv', image_records)
            atomic_json_dump(jobs, output / 'checkpoint_manifest.json')
            atomic_json_dump(checks, output / 'extraction_checks.json')
            atomic_json_dump(status, output / 'status.json')
            print(f'{index + 1}/{len(jobs)} {name} seed {seed}: both stages, {len(images)} images; {time.monotonic() - started:.1f}s elapsed', flush=True)
            del model, buffers_before, x
            torch.cuda.empty_cache()
        summarize(output, seeds)
        for record in selected:
            require(sha(Path(config.test_dir) / record['image']) == record['sha256'], 'Image changed during analysis')
        for path, digest in spec['code_sha256'].items():
            require(sha(ROOT / path) == digest, 'Analysis code changed during run')
        status.update(status='completed', finished_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=round(time.monotonic() - started, 1), current_model=None,
                      checkpoint_bytes_unchanged=True, image_bytes_unchanged=True)
    except BaseException as error:
        status.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        atomic_json_dump(status, output / 'status.json')


if __name__ == '__main__':
    main()

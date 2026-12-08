"""Measure ERF at native 28x28 stage outputs using the existing MRI checkpoints."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from tools.analyze_erf import (
    MODELS, METHODS, checkpoint_jobs, cohort, load_job, mass_area, objective,
    read_json, require, sha, write_csv,
)
from utils.checkpointing import atomic_json_dump
from utils.runtime import require_validated_runtime, runtime_provenance
from utils.submission_contract import validate_main_submission_contract

STAGE = 'matched28'
# Central cell is (14,14); input pixel centres are indexed from zero.
# The anchors and theoretical supports follow the native kernels, padding and pools.
ENDPOINTS = {
    'MSLKNet': {'layer': 'stages.2', 'shape': [384, 28, 28], 'output_stride': 8,
                'input_anchor': 112, 'rf_side': 115, 'role': 'final multi-scale stage'},
    'densenet121': {'layer': 'features.denseblock2', 'shape': [512, 28, 28], 'output_stride': 8,
                    'input_anchor': 114, 'rf_side': 255, 'role': 'intermediate dense block'},
    'xception': {'layer': 'block2', 'shape': [256, 28, 28], 'output_stride': 8,
                 'input_anchor': 115, 'rf_side': 43, 'role': 'intermediate entry block'},
    'resnet18': {'layer': 'layer2', 'shape': [128, 28, 28], 'output_stride': 8,
                 'input_anchor': 112, 'rf_side': 99, 'role': 'intermediate residual stage'},
}


def feature28(model, name, x):
    if name == 'MSLKNet':
        x = model.stem(x)
        for stage in model.stages:
            x = stage(x)
        return x
    if name == 'resnet18':
        x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        return model.layer2(model.layer1(x))
    if name == 'densenet121':
        for label, layer in model.features.named_children():
            x = layer(x)
            if label == 'denseblock2':
                return x
    if name == 'xception':
        x = model.act1(model.bn1(model.conv1(x)))
        x = model.act2(model.bn2(model.conv2(x)))
        return model.block2(model.block1(x))
    raise ValueError(name)


def gradient_maps(model, name, x):
    feature = feature28(model, name, x)
    require(list(feature.shape[1:]) == ENDPOINTS[name]['shape'], f'Wrong feature shape: {name}')
    gradient = torch.autograd.grad(objective(feature), x)[0]
    require(bool(torch.isfinite(gradient).all()), 'Nonfinite input gradient')
    return {'positive': gradient.clamp_min(0).sum(1).detach().cpu().numpy(),
            'absolute': gradient.abs().sum(1).detach().cpu().numpy()}


def verify_extraction(model, name, images, device):
    """Compare truncated forward/gradients against hooks in the full native model."""
    direct_x = images[:2].to(device).requires_grad_(True)
    native_x = images[:2].to(device).requires_grad_(True)
    direct = feature28(model, name, direct_x)
    captured = []
    hook = model.get_submodule(ENDPOINTS[name]['layer']).register_forward_hook(
        lambda _m, _i, y: captured.append(y.clone()))
    try:
        native_logits = model(native_x)
    finally:
        hook.remove()
    require(len(captured) == 1, 'Ambiguous feature hook')
    require(list(direct.shape[1:]) == ENDPOINTS[name]['shape'], 'Wrong endpoint shape')
    torch.testing.assert_close(direct, captured[0], rtol=0, atol=0)
    a = torch.autograd.grad(objective(direct), direct_x)[0]
    b = torch.autograd.grad(objective(captured[0]), native_x)[0]
    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)
    with torch.no_grad():
        torch.testing.assert_close(native_logits, model(images[:2].to(device)), rtol=0, atol=0)
    batch = gradient_maps(model, name, images[:2].to(device).requires_grad_(True))
    solo = gradient_maps(model, name, images[:1].to(device).requires_grad_(True))
    errors = {}
    for method in METHODS:
        delta = np.abs(batch[method][0] - solo[method][0]).sum()
        error = float(delta / max(float(np.abs(solo[method][0]).sum()), 1e-30))
        require(error < 0.002, f'Batch-dependent ERF: {name}/{method}: {error}')
        errors[method + '_batch_relative_l1'] = error
    return {'native_activation_exactly_equal': True, 'native_hook_gradient_agrees': True,
            'hook_preserves_logits': True, 'shape': list(direct.shape[1:]), **errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--reference', type=Path, default=ROOT / 'results/erf/early_stride2_20260921')
    args = parser.parse_args()
    output, reference = args.output.resolve(), args.reference.resolve()
    require(output.is_relative_to(ROOT) and not output.exists(), 'Use a new output directory inside MSLKFINAL')
    require(reference.is_relative_to(ROOT), 'Reference outside project')
    prior = read_json(reference / 'protocol.json')
    require(read_json(reference / 'status.json')['status'] == 'completed' and not prior['smoke_only'], 'Incomplete reference')
    for path, digest in read_json(reference / 'artifact_sha256.json').items():
        require(sha(reference / path) == digest, 'Reference artifact changed: ' + path)
    require_validated_runtime()
    require(torch.cuda.is_available(), 'Validated CUDA runtime required')
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda')
    seeds = read_json(ROOT / 'configs/submission_protocol.json')['training_seeds']
    require(seeds == prior['seeds'], 'Changed seed identities')
    print('Validating cleaned data, checkpoints and unchanged reference artifacts...', flush=True)
    contract = validate_main_submission_contract(check_existing=False)
    jobs = checkpoint_jobs(seeds, {contract['current_split_fingerprint'], contract['verified_legacy_split_fingerprint']})
    selected, images, _ = cohort(prior['images_per_class'])
    previous_jobs = {(j['model'], j['seed']): j for j in read_json(reference / 'checkpoint_manifest.json')}
    for job in jobs:
        old = previous_jobs[job['model'], job['seed']]
        for key in ('checkpoint_sha256', 'metadata_sha256'):
            require(job[key] == old[key], 'Changed comparison input: ' + key)
    output.mkdir(parents=True)
    (output / 'maps').mkdir()
    write_csv(output / 'image_manifest.csv', selected)
    require(sha(output / 'image_manifest.csv') == prior['sample_manifest_sha256'], 'Changed image cohort')
    keep = ('models', 'seeds', 'objective', 'positive', 'absolute', 'aggregation', 'area', 'zero_policy',
            'cohort', 'sampling', 'images_per_class', 'images', 'class_names', 'preprocessing',
            'dataset_fingerprint', 'full_test_manifest', 'full_test_manifest_sha256',
            'sample_manifest_sha256', 'precision', 'batch_size', 'method_reference')
    spec = {key: prior[key] for key in keep}
    code_paths = ['tools/analyze_erf_28.py', 'tools/analyze_erf.py', 'tools/train.py',
                  'models/model_zoo.py', 'configs/submission_protocol.json']
    spec.update(analysis='Input-gradient ERF at native 28x28 features', stages=[STAGE],
                smoke_only=False, created_utc=datetime.now(timezone.utc).isoformat(),
                stage_definitions={name: [[v['layer'], v['shape'], v['output_stride']]] for name, v in ENDPOINTS.items()},
                endpoints=ENDPOINTS, training_executed=False, runtime=runtime_provenance(),
                code_sha256={path: sha(ROOT / path) for path in code_paths},
                reference=reference.relative_to(ROOT).as_posix(), reference_protocol_sha256=sha(reference / 'protocol.json'),
                endpoint_selection='User-requested common 28x28 stage/block outputs; endpoints fixed before this run after earlier ERF analyses',
                spatial_alignment='Native central feature cell (14,14); full original 224x224 input coordinates; no resizing, recentering or model changes',
                interpretation='Descriptive sensitivity at equal feature-grid size; MSLKNet final stage and baseline intermediate stages; depth, channels and native padding differ')
    atomic_json_dump(spec, output / 'protocol.json')
    atomic_json_dump(contract, output / 'split_verification.json')
    atomic_json_dump(jobs, output / 'checkpoint_manifest.json')
    status = {'status': 'running', 'total_checkpoints': len(jobs), 'completed_checkpoints': 0,
              'images_per_checkpoint': len(images), 'training_executed': False}
    records, image_records, checks, comparisons = [], [], [], []
    started = time.monotonic()
    try:
        for index, job in enumerate(jobs):
            name, seed = job['model'], job['seed']
            status.update(current_model=name, current_seed=seed, completed_images=0)
            atomic_json_dump(status, output / 'status.json')
            model = load_job(job, device)
            require(job['implementation_sha256'] == previous_jobs[name, seed]['implementation_sha256'], 'Changed model implementation')
            before = {n: b.detach().cpu().clone() for n, b in model.named_buffers()}
            check = verify_extraction(model, name, images, device)
            sums = {method: np.zeros((224, 224), np.float64) for method in METHODS}
            zero = dict.fromkeys(METHODS, 0)
            for start in range(0, len(images), spec['batch_size']):
                x = images[start:start + spec['batch_size']].to(device).requires_grad_(True)
                batch = gradient_maps(model, name, x)
                for method, maps in batch.items():
                    sums[method] += maps.sum(axis=0, dtype=np.float64)
                    for offset, value in enumerate(maps):
                        mass = float(value.sum(dtype=np.float64))
                        zero[method] += mass == 0
                        record = dict(model=name, seed=seed, stage=STAGE, method=method,
                                      image=selected[start + offset]['image'], gradient_mass=mass)
                        record.update({f'A{q}_percent': mass_area(value, q / 100) if mass > 0 else '' for q in (50, 90, 95)})
                        image_records.append(record)
                status.update(completed_images=min(start + spec['batch_size'], len(images)))
            saved = {}
            for method, value in sums.items():
                value /= len(images)
                require(value.sum() > 0, 'Whole seed map is zero')
                endpoint = ENDPOINTS[name]
                center, radius = endpoint['input_anchor'], (endpoint['rf_side'] - 1) // 2
                outside = value.copy()
                lo, hi = max(0, center - radius), min(224, center + radius + 1)
                outside[lo:hi, lo:hi] = 0
                outside_fraction = float(outside.sum() / value.sum())
                require(outside_fraction <= 1e-6, f'ERF exceeds theoretical support: {name}/{method}: {outside_fraction}')
                saved[f'{STAGE}_{method}_raw_mean'] = value
                saved[f'{STAGE}_{method}_unit_mass'] = value / value.sum()
                record = dict(model=name, seed=seed, stage=STAGE, method=method, images=len(images),
                              zero_image_maps=zero[method], mean_raw_mass=float(value.sum()),
                              theoretical_support_outside_mass_fraction=outside_fraction)
                record.update({f'A{q}_percent': mass_area(value, q / 100) for q in (50, 90, 95)})
                records.append(record)
                if name == 'MSLKNet':
                    with np.load(reference / 'maps' / f'{name}_seed{seed}.npz') as old:
                        old_map = old[f'final_{method}_raw_mean']
                    difference = float(np.abs(value - old_map).sum() / old_map.sum())
                    require(difference <= 1e-6, 'MSLKNet final map changed')
                    comparisons.append(dict(model=name, seed=seed, method=method, relative_l1_change=difference,
                                            exactly_equal=bool(np.array_equal(value, old_map))))
            np.savez_compressed(output / 'maps' / f'{name}_seed{seed}.npz', **saved)
            for label, buffer in model.named_buffers():
                require(torch.equal(buffer.detach().cpu(), before[label]), 'Changed model buffer')
            require(all(p.grad is None for p in model.parameters()), 'Unexpected parameter gradients')
            for field in ('checkpoint', 'metadata'):
                require(sha(ROOT / job[field]) == job[field + '_sha256'], 'Changed ' + field)
            checks.append(dict(model=name, seed=seed, **check, checkpoint_unchanged=True, buffers_unchanged=True))
            status.update(completed_checkpoints=index + 1, elapsed_seconds=round(time.monotonic() - started, 1))
            write_csv(output / 'seed_metrics.csv', records)
            write_csv(output / 'image_metrics.csv', image_records)
            atomic_json_dump(jobs, output / 'checkpoint_manifest.json')
            atomic_json_dump(checks, output / 'extraction_checks.json')
            atomic_json_dump(status, output / 'status.json')
            print(f'{index + 1}/{len(jobs)} {name} seed {seed}: 28x28 ERF, {len(images)} images; {status["elapsed_seconds"]}s', flush=True)
            del model, before, x
            torch.cuda.empty_cache()
        summary = []
        for name in MODELS:
            for method in METHODS:
                chosen = [r for r in records if r['model'] == name and r['method'] == method]
                require({r['seed'] for r in chosen} == set(seeds), 'Missing seed')
                record = dict(model=name, stage=STAGE, method=method, seeds=len(seeds),
                              zero_image_maps=sum(r['zero_image_maps'] for r in chosen))
                for q in (50, 90, 95):
                    values = [r[f'A{q}_percent'] for r in chosen]
                    record[f'A{q}_percent_mean'] = float(np.mean(values))
                    record[f'A{q}_percent_sd'] = float(np.std(values, ddof=1))
                summary.append(record)
        write_csv(output / 'summary.csv', summary)
        for path, digest in spec['code_sha256'].items():
            require(sha(ROOT / path) == digest, 'Code changed during analysis')
        for path, digest in read_json(reference / 'artifact_sha256.json').items():
            require(sha(reference / path) == digest, 'Reference artifacts changed')
        atomic_json_dump({'same_images_checkpoints_and_method': True, 'previous_artifacts_unchanged': True,
                          'MSLKNet_same_endpoint_checks': comparisons}, output / 'comparison_checks.json')
        status.update(status='completed', current_model=None, checkpoint_bytes_unchanged=True,
                      finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=round(time.monotonic() - started, 1))
    except BaseException as error:
        status.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        atomic_json_dump(status, output / 'status.json')


if __name__ == '__main__':
    main()

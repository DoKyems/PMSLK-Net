"""Evaluate the fixed main sweep with finite-output checks; never trains.

Writes a new self-contained evaluation directory. No model ranking changes
the manuscript's representative 50/70 primary comparison point.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from configs import brisc2025 as config
from models import get_mslknet
from utils.main_checkpoint import validate_main_masks
from utils.amp import require_finite_model_state, require_finite_tensor
from utils.checkpointing import atomic_json_dump, validate_checkpoint_metadata
from utils.runtime import require_validated_runtime, runtime_provenance
from utils.submission_contract import validate_main_submission_contract


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot write an empty result table')
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classification_metrics(targets, predictions):
    if len(targets) != 894 or len(predictions) != 894:
        raise ValueError('Every model must evaluate exactly 894 test images')
    if any(value not in range(4) for value in targets + predictions):
        raise ValueError('Class indices must be in the fixed four-class label space')
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=list(range(4)), zero_division=0)
    if support.tolist() != [253, 207, 139, 295]:
        raise ValueError('Test class counts changed')
    accuracy = float(accuracy_score(targets, predictions))
    macro_f1 = float(f1.mean())
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in [accuracy, macro_f1, *f1]):
        raise ValueError('Invalid classification metric')
    return accuracy, macro_f1, precision, recall, f1, support


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if not output.is_relative_to(ROOT / 'results/main_sweep'):
        raise ValueError('Evaluation output must be under results/main_sweep')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'predictions').mkdir()
    status = {'status': 'preflight', 'training_executed': False,
              'started_utc': datetime.now(timezone.utc).isoformat(), 'completed_models': 0}
    atomic_json_dump(status, output / 'status.json')
    try:
        require_validated_runtime()
        protocol = json.loads((ROOT / 'configs/submission_protocol.json').read_text(encoding='utf-8'))
        contract = validate_main_submission_contract(check_existing=True)
        atomic_json_dump(contract, output / 'protocol_verification.json')
        dataset = datasets.ImageFolder(config.test_dir, transform=transforms.Compose([
            transforms.Resize(config.image_size), transforms.ToTensor()]))
        if dataset.classes != list(config.class_names) or len(dataset) != 894:
            raise ValueError('Unexpected dataset class order or image count')
        image_provenance_path = ROOT / 'provenance/desktop_reference_manifest.csv'
        import_rows = list(csv.DictReader(image_provenance_path.open(encoding='utf-8')))
        expected_images = {row['source_relative_path']: row['sha256'] for row in import_rows
                           if row['source_id'] == 'desktop' and row['source_relative_path'].startswith(
                               'data/brisc2025/cleaned_test_dedup_v2/classification_task/test/')}
        if len(expected_images) != 894:
            raise ValueError('Expected exactly 894 test entries in the image provenance manifest')
        image_rows = []
        for path, target in dataset.samples:
            relative = Path(path).relative_to(ROOT).as_posix()
            digest = sha(path)
            if expected_images.get(relative) != digest:
                raise ValueError(f'Test image differs from verified imported data: {relative}')
            image_rows.append({'image': Path(path).relative_to(Path(config.test_dir)).as_posix(),
                               'target': target, 'sha256': digest})
        if len(expected_images) != 894 or len({row['image'] for row in image_rows}) != 894:
            raise ValueError('Imported test membership is incomplete or ambiguous')
        write_csv(output / 'test_manifest.csv', image_rows)
        manifest_sha = sha(output / 'test_manifest.csv')
        # Cache the deterministic CPU transforms once; every checkpoint sees identical tensors.
        transformed = [dataset[index] for index in range(len(dataset))]
        images = torch.stack([entry[0] for entry in transformed])
        targets = torch.tensor([entry[1] for entry in transformed], dtype=torch.long)
        del transformed
        require_finite_tensor(images, 'cached test inputs')
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        loader = DataLoader(TensorDataset(images, targets), batch_size=32, shuffle=False,
                            num_workers=0, pin_memory=device.type == 'cuda')
        runtime = runtime_provenance()
        evaluation_spec = {'runtime': runtime, 'evaluator_sha256': sha(Path(__file__)),
                           'protocol_sha256': sha(ROOT / 'configs/submission_protocol.json'),
                           'prior_comparison_csv_sha256': sha(ROOT / 'results/reused/seed_results.csv'),
                           'image_source_manifest': image_provenance_path.relative_to(ROOT).as_posix(),
                           'image_source_manifest_sha256': sha(image_provenance_path),
                           'test_manifest_sha256': manifest_sha, 'dataset_fingerprint': config.dataset_fingerprint,
                           'precision': 'FP32; no autocast', 'batch_size': 32,
                           'cudnn_allow_tf32': bool(torch.backends.cudnn.allow_tf32),
                           'cuda_matmul_allow_tf32': bool(torch.backends.cuda.matmul.allow_tf32),
                           'cudnn_deterministic': bool(torch.backends.cudnn.deterministic),
                           'cudnn_benchmark': bool(torch.backends.cudnn.benchmark),
                           'preprocessing': 'RGB, Resize(224,224), ToTensor; no normalization or augmentation',
                           'class_order': dataset.classes, 'primary_ratio': '50/70',
                           'training_executed': False, 'macs_latency_measured': False}
        atomic_json_dump(evaluation_spec, output / 'evaluation_spec.json')
        jobs = [('trained', None, seed) for seed in protocol['training_seeds']]
        jobs += [('retrained', ratio, seed) for ratio in protocol['pruning_ratios_percent'] for seed in protocol['training_seeds']]
        model = get_mslknet().to(device).eval()
        results, classwise, matrices = [], [], []
        prior = list(csv.DictReader((ROOT / 'results/reused/seed_results.csv').open(encoding='utf-8')))
        for number, (stage, ratio, seed) in enumerate(jobs, 1):
            label = 'dense' if ratio is None else f'{ratio[0]}/{ratio[1]}'
            base = ROOT / 'outputs/brisc2025/checkpoints/proposed_model/MSLKNet'
            checkpoint = base / f'trained/seed_{seed}/best_model_MSLKNet.pt'  if ratio is None else (
                base / f'retrained/{ratio[0]}_{ratio[1]}%/seed_{seed}/best_model_MSLKNet_retrained.pt')
            metadata_path = checkpoint.parent / ('training_metadata.json' if ratio is None else 'retraining_metadata.json')
            metadata = validate_checkpoint_metadata(
                checkpoint, metadata_path, expected_model_name='MSLKNet', expected_seed=seed,
                expected_dataset_name=config.dataset_name, expected_dataset_fingerprint=config.dataset_fingerprint,
                expected_ratio_label=None if ratio is None else f'{ratio[0]}_{ratio[1]}%',
                expected_architecture_variant=protocol['architecture_variant'])
            if metadata.get('run_status') not in (None, 'completed'):
                raise ValueError(f'Unfinished or failed checkpoint: {checkpoint}')
            checkpoint_sha = sha(checkpoint)
            model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
            require_finite_model_state(model, 'evaluation checkpoint')
            if ratio is not None:
                pruned = base / f'pruned/{ratio[0]}_{ratio[1]}%/pruned_model_seed{seed}.pt'
                validate_main_masks(pruned, model, seed=seed, ratio_label=f'{ratio[0]}_{ratio[1]}%')
            model.eval()
            status.update(status='running', current_model={'stage': stage, 'ratio': label, 'seed': seed}, total_models=len(jobs))
            atomic_json_dump(status, output / 'status.json')
            truth, predictions, loss_total = [], [], 0.0
            with torch.inference_mode():
                for batch, target in loader:
                    batch, target = batch.to(device), target.to(device)
                    logits = model(batch)
                    require_finite_tensor(logits, 'test logits')
                    loss = torch.nn.functional.cross_entropy(logits, target, reduction='sum')
                    require_finite_tensor(loss, 'test loss')
                    loss_total += float(loss.item())
                    truth.extend(target.cpu().tolist())
                    predictions.extend(logits.argmax(dim=1).cpu().tolist())
            accuracy, macro_f1, precision, recall, f1, support = classification_metrics(truth, predictions)
            if truth != [row['target'] for row in image_rows]:
                raise ValueError('Prediction ordering differs from test membership')
            if sha(checkpoint) != checkpoint_sha:
                raise ValueError('Checkpoint changed during evaluation')
            matched_prior = None
            if ratio is None or ratio == [60, 80]:
                old_type = 'trained' if ratio is None else 'retrained (selective)'
                old = [row for row in prior if row['Model'] == 'MSLKNet' and row['Type'] == old_type and int(row['Seed']) == seed]
                if len(old) != 1 or old[0]['CheckpointSHA256'] != checkpoint_sha:
                    raise ValueError('Prior main comparison does not identify this checkpoint')
                matched_prior = abs(float(old[0]['Accuracy']) - accuracy) <= 1e-12 and abs(float(old[0]['MacroF1']) - macro_f1) <= 1e-12
                if not matched_prior:
                    raise ValueError(f'Fresh inference differs from previously verified main measurement: {label}/{seed}')
            prediction_rows = [{'image': image_rows[index]['image'], 'target': truth[index], 'prediction': predictions[index]}
                               for index in range(len(truth))]
            prediction_path = output / 'predictions' / f"{stage}_{label.replace('/', '_')}_seed{seed}.csv"
            write_csv(prediction_path, prediction_rows)
            row = {'Model': 'MSLKNet', 'Stage': stage, 'Ratio': label, 'Seed': seed,
                   'NumImages': 894, 'Accuracy': accuracy, 'MacroF1': macro_f1, 'CrossEntropy': loss_total / 894,
                   'Checkpoint': checkpoint.relative_to(ROOT).as_posix(), 'CheckpointSHA256': checkpoint_sha,
                   'TrainingMetadataSHA256': sha(metadata_path), 'DatasetFingerprint': config.dataset_fingerprint,
                   'TestManifestSHA256': manifest_sha, 'PredictionFile': prediction_path.relative_to(ROOT).as_posix(),
                   'PredictionSHA256': sha(prediction_path), 'PriorMeasurementMatches': matched_prior}
            results.append(row)
            atomic_json_dump(row, prediction_path.with_suffix('.metrics.json'))
            for index, name in enumerate(dataset.classes):
                classwise.append({'Stage': stage, 'Ratio': label, 'Seed': seed, 'Class': name,
                                  'Precision': float(precision[index]), 'Recall': float(recall[index]),
                                  'F1': float(f1[index]), 'Support': int(support[index])})
            matrices.append({'stage': stage, 'ratio': label, 'seed': seed,
                             'class_order': dataset.classes,
                             'matrix_true_rows_prediction_columns': confusion_matrix(truth, predictions, labels=list(range(4))).tolist()})
            status['completed_models'] = number
            atomic_json_dump(status, output / 'status.json')
            print(f'{number}/{len(jobs)} {label} seed {seed}: accuracy={100*accuracy:.4f}% macro-F1={100*macro_f1:.4f}%', flush=True)
        summary = []
        for label in ['dense'] + [f'{a}/{b}' for a,b in protocol['pruning_ratios_percent']]:
            group = [row for row in results if row['Ratio'] == label]
            if len(group) != 5 or {row['Seed'] for row in group} != set(protocol['training_seeds']):
                raise ValueError(f'Incomplete fixed seed set: {label}')
            summary.append({'Ratio': label, 'NSeeds': 5,
                            'AccuracyMeanPercent': statistics.mean(row['Accuracy'] for row in group) * 100,
                            'AccuracySampleSDPercent': statistics.stdev(row['Accuracy'] for row in group) * 100,
                            'MacroF1MeanPercent': statistics.mean(row['MacroF1'] for row in group) * 100,
                            'MacroF1SampleSDPercent': statistics.stdev(row['MacroF1'] for row in group) * 100})
        write_csv(output / 'seed_results.csv', results)
        write_csv(output / 'summary.csv', summary)
        write_csv(output / 'classwise_seed_results.csv', classwise)
        atomic_json_dump(matrices, output / 'confusion_matrices.json')
        lines = ['# Main sweep test performance', '',
                 'Fresh FP32 evaluation on the same cleaned test set of 894 images; five original seeds per row. Values are mean 짹 sample standard deviation in percent. The primary comparison remains 60/80. No training or significance tests were performed by this evaluator.', '',
                 '| Ratio | Accuracy (%) | Macro-F1 (%) |', '|---|---:|---:|']
        for row in summary:
            lines.append(f"| {row['Ratio']} | {row['AccuracyMeanPercent']:.2f} 짹 {row['AccuracySampleSDPercent']:.2f} | {row['MacroF1MeanPercent']:.2f} 짹 {row['MacroF1SampleSDPercent']:.2f} |")
        lines += ['', 'All logits and losses were finite. Prior dense and 60/80 seed metrics matched the previously verified measurements. A larger observed mean is descriptive and does not establish significance or replace the preselected primary ratio.', '',
                  'Prediction rows, checkpoint hashes, test image manifest, per-class metrics and confusion matrices are retained. Seed variability does not imply independent patient cohorts. MACs/latency are not measured here.']
        (output / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        artifact_hashes = {path.relative_to(output).as_posix(): sha(path) for path in output.rglob('*')
                           if path.is_file() and path.name != 'status.json'}
        atomic_json_dump(artifact_hashes, output / 'artifact_sha256.json')
        status.update(status='completed', current_model=None, finished_utc=datetime.now(timezone.utc).isoformat(),
                      all_outputs_finite=True, original_ten_metrics_matched=True)
        print('All 50 model evaluations completed; no training executed.', flush=True)
    except BaseException as error:
        status.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        atomic_json_dump(status, output / 'status.json')


if __name__ == '__main__':
    main()

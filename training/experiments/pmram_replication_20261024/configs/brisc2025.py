import os


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

raw_dataset_root = os.path.join(PROJECT_ROOT, 'data', 'brisc2025', 'raw')
cleaned_dataset_root = os.path.join(
    PROJECT_ROOT, 'data', 'brisc2025', 'cleaned_test_dedup_v2'
)
dataset_root = os.path.join(cleaned_dataset_root, 'classification_task')
dataset_manifest = os.path.join(cleaned_dataset_root, 'manifests', 'summary.json')
dataset_name = 'brisc2025_test_dedup_v2'
dataset_fingerprint = '97c210041db9e015d2e9c57a8bc1bdfe32971b498b74cd7ff0000ce793369dae'
class_names = ('glioma', 'meningioma', 'no_tumor', 'pituitary')
split_seed = 42
train_dir = os.path.join(dataset_root, 'train')
test_dir = os.path.join(dataset_root, 'test')
default_output_root = os.path.join(PROJECT_ROOT, 'outputs', 'brisc2025')


def _resolve_output_root():
    """Resolve an optional override without allowing artifacts outside the repo."""
    requested = os.environ.get('MSLKNET_BRISC_OUTPUT_ROOT', default_output_root)
    resolved = os.path.abspath(os.path.expanduser(requested))
    try:
        inside_project = os.path.commonpath((PROJECT_ROOT, resolved)) == PROJECT_ROOT
    except ValueError:
        inside_project = False
    if not inside_project:
        raise ValueError(
            'MSLKNET_BRISC_OUTPUT_ROOT must stay inside the project: '
            f'{resolved}'
        )
    return resolved


output_root = _resolve_output_root()
checkpoint_root = os.path.join(output_root, 'checkpoints')
proposed_model_root = os.path.join(checkpoint_root, 'proposed_model', 'MSLKNet')
baseline_root = os.path.join(checkpoint_root, 'baselines')
ablation_root = os.path.join(checkpoint_root, 'ablations')
results_root = os.path.join(output_root, 'results')
main_results_root = os.path.join(results_root, 'main')
ablation_results_root = os.path.join(results_root, 'ablations')

trained_name = 'trained'
pruned_name = 'pruned'
retrained_name = 'retrained'


def trained_model_dir(model_name):
    if model_name == 'MSLKNet':
        return os.path.join(proposed_model_root, trained_name)
    if model_name in (
        'MSLKNet_maxpooling',
        'MSLKNet_flatten',
        'MSLKNet_GMP',
        'MSLKNet_no_15x15_branch',
        'MSLKNet_no_9x9_branch',
        'MSLKNet_no_3x3_branch',
        'MSLKNet_with_21x21_branch',
    ):
        return os.path.join(ablation_root, model_name, trained_name)
    return os.path.join(baseline_root, model_name, trained_name)


def pruned_model_dir(model_name):
    if model_name == 'MSLKNet':
        return os.path.join(proposed_model_root, pruned_name)
    return os.path.join(ablation_root, model_name, pruned_name)


def retrained_model_dir(model_name):
    if model_name == 'MSLKNet':
        return os.path.join(proposed_model_root, retrained_name)
    return os.path.join(ablation_root, model_name, retrained_name)


num_classes = 4
image_size = (224, 224)
batch_size = 64
epochs = 500
learning_rate = 1e-3
weight_decay = 0
# One shared precision policy is used by every main model and ablation.
# Parameters, optimizer state, pruning, validation, and testing remain FP32.
use_amp = True
amp_init_scale = 128.0
slak_update_frequency = 400
# BRISC models historically converge well before 100 epochs. Anneal the
# topology adaptation rate over this window, then clamp it at the minimum.
slak_decay_epochs = 100
slak_prune_rate = 0.5
slak_min_prune_rate = 0.005
slak_sparsity = 0.4

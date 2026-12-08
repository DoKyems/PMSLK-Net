"""Dataset adapter; the copied train/prune/retrain implementations remain unchanged."""
from pathlib import Path
from types import SimpleNamespace
import json
ROOT=Path(__file__).resolve().parents[1]
PROTOCOL_PATH=ROOT/'configs/pmram_protocol.json'
MANIFEST_PATH=ROOT/'data/pmram_v1/cleaned/manifests/summary.json'

def make_config(retraining=False):
    p=json.loads(PROTOCOL_PATH.read_text(encoding='utf-8'))
    m=json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
    out=ROOT/'outputs/pmram_5070'
    def trained_model_dir(model):
        return str(out/'checkpoints'/('proposed_model' if model=='MSLKNet' else 'baselines')/model/'trained')
    def pruned_model_dir(model):
        assert model=='MSLKNet'
        return str(out/'checkpoints/proposed_model/MSLKNet/pruned')
    def retrained_model_dir(model):
        assert model=='MSLKNet'
        return str(out/'checkpoints/proposed_model/MSLKNet/retrained')
    values=dict(p['training'])
    values['image_size']=tuple(values['image_size'])
    if retraining:values['learning_rate']=p['retraining_learning_rate']
    return SimpleNamespace(**values,PROJECT_ROOT=str(ROOT),class_names=tuple(p['class_names']),split_seed=p['split_seed'],dataset_name=p['dataset_name'],dataset_fingerprint=m['cleaned']['fingerprint'],dataset_manifest=str(MANIFEST_PATH),dataset_content_manifest=str(MANIFEST_PATH.parent/'inventory.csv'),train_dir=str(ROOT/'data/pmram_v1/cleaned/classification_task/train'),test_dir=str(ROOT/'data/pmram_v1/cleaned/classification_task/test'),output_root=str(out),trained_model_dir=trained_model_dir,pruned_model_dir=pruned_model_dir,retrained_model_dir=retrained_model_dir)

def bind():
    from tools import train,prune,retrain
    a=make_config();b=make_config(retraining=True)
    train.config=prune.config=retrain.main_config=a
    retrain.config=b
    assert retrain.train_utils is train
    for c in (a,b):
        for key in ('train_dir','test_dir','output_root','dataset_manifest'):
            assert Path(getattr(c,key)).resolve().is_relative_to(ROOT)
        assert c.dataset_name=='pmram_v1_raw_exact_dedup'
    return train,prune,retrain,a,b

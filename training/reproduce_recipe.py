"""Run one model-specific BRISC2025 recipe on the released image split."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
ENGINES = ('baseline_adapted8_20261028', 'baseline_precision_fp32_20261028',
           'densenet_recipe_sensitivity_20261029', 'baseline_cnn_sensitivity_20261029',
           'baseline_cnn_hardware_20261030', 'pmslk_recipe_sensitivity_20261030')

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('engine', choices=ENGINES)
    p.add_argument('--list', action='store_true')
    p.add_argument('--recipe')
    p.add_argument('--seed', type=int, choices=[1, 10, 11, 100, 110], default=1)
    p.add_argument('--images', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--preflight-only', action='store_true')
    args = p.parse_args()
    original = ROOT / 'experiments' / args.engine
    conf = json.loads((original/'experiment.json').read_text(encoding='utf-8'))
    choices = conf.get('models') or conf.get('recipes') or conf.get('dense_recipes')
    if not isinstance(choices,dict):
        raise ValueError('Missing recipe dictionary in distributed experiment definition')
    if args.list:
        print('\n'.join(choices))
        return
    if args.recipe not in choices or not args.images or not args.output:
        p.error('Supply --recipe from --list, --images and a new --output directory.')
    if args.recipe in conf.get('reused_recipe_ids',[]):
        p.error('This recipe was originally trained by baseline_cnn_sensitivity_20261029. Use that engine.')
    from utils.runtime import require_validated_runtime
    require_validated_runtime()
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('A CUDA device is required for training')
    out=args.output.resolve()
    if out.exists():raise FileExistsError('Choose a new output directory to preserve prior results')
    dataset=args.images.resolve()
    contract=json.loads((original/'data/contract.json').read_text(encoding='utf-8'))
    contract['dataset_root']=str(dataset)
    for split in ('development','test'):
        manifest=original/'data'/f'{split}.csv'
        with manifest.open(encoding='utf-8-sig',newline='') as handle:
            for row in csv.DictReader(handle):
                file=(dataset/row['relative_path']).resolve()
                if not file.is_relative_to(dataset) or digest(file)!=row['file_sha256']:
                    raise ValueError(f"Image mismatch: {row['relative_path']}")
    shutil.copytree(original,out)
    (out/'data/contract.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
    prov=out/'provenance';prov.mkdir(exist_ok=True)
    if args.engine=='baseline_cnn_hardware_20261030':
        (prov/'completed_reuse.json').write_text('{"preflights":{}}',encoding='utf-8')
    seal={f.relative_to(out).as_posix():digest(f) for f in sorted(out.rglob('*')) if f.is_file()}
    (prov/'seal.json').write_text(json.dumps(seal,indent=2),encoding='utf-8')
    sys.path.insert(0,str(out))
    spec=importlib.util.spec_from_file_location('replication_engine',out/'run.py')
    engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
    device=torch.device('cuda')
    engine.preflight(conf,contract,args.recipe,device)
    if not args.preflight_only:
        if args.engine=='pmslk_recipe_sensitivity_20261030':
            engine.train_stage(conf,contract,args.recipe,args.seed,'dense',device)
            engine.prune_stage(conf,args.recipe,args.seed,device)
            engine.train_stage(conf,contract,args.recipe,args.seed,'retrained',device)
        else:
            engine.train_one(conf,contract,args.recipe,args.seed,device)

if __name__=='__main__':
    main()


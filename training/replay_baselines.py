"""Evaluate released common-recipe checkpoints for the fourteen BRISC2025 baselines."""
import argparse
import csv
import gc
import hashlib
import io
from pathlib import Path
import sys
import zipfile

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archives',type=Path,required=True)
    p.add_argument('--index',type=Path,required=True)
    p.add_argument('--images',type=Path,required=True)
    p.add_argument('--expected',type=Path,required=True,help='results/brisc2025/brisc_recipe_seeds.csv')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--batch',type=int,help='Override the original evaluation batch size')
    p.add_argument('--primary',type=Path,help='Use brisc_main_model_specific.csv for model-specific checkpoint selection')
    p.add_argument('--device',default='cuda')
    p.add_argument('--report',type=Path,required=True)
    args=p.parse_args()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    from sklearn.metrics import f1_score
    from torchvision.datasets import ImageFolder
    from torchvision.transforms import Compose,Resize,ToTensor
    from tools.train import create_model
    from tools.test import load_state_dict_for_eval
    def rows(f):
        with f.open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
    manifest=Path(__file__).resolve().parent/'experiments/baseline_cnn_hardware_20261030/data/test.csv'
    index=rows(args.index);dataset=ImageFolder(args.images/'test',Compose([Resize((224,224)),ToTensor()]))
    test_files={(args.images/r['relative_path']).resolve():(int(r['label']),r['file_sha256']) for r in rows(manifest)}
    if len(dataset)!=894 or len(dataset)!=len(test_files):raise ValueError('Test membership mismatch')
    for name,y in dataset.samples:
        path=Path(name).resolve()
        with path.open('rb') as stream: actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if test_files[path]!=(y,actual):raise ValueError(f'Test identity mismatch: {path.name}')
    history=[r for r in rows(args.expected) if int(r['seed'])==args.seed]
    selected=[(r,None) for r in index if r['experiment']=='baseline' and int(r['seed'])==args.seed]
    expected={r['model']:r for r in history if r['condition']=='original_common'}
    if args.primary:
        selected=[]
        for primary in rows(args.primary):
            name,engine,recipe=(primary[k] for k in ('model','condition','configuration_id'))
            if name not in expected:continue
            expected[name]=next(r for r in history if (r['model'],r['condition'],r['configuration_id'])==(name,engine,recipe))
            candidates=[r for r in index if r['model']==name and int(r['seed'])==args.seed]
            if engine=='original_common':matched=[r for r in candidates if r['experiment']=='baseline']
            elif engine.startswith('baseline_cnn_'):matched=[r for r in candidates if r['experiment']=='cnn_recipes' and r['condition']==recipe]
            else:matched=[r for r in candidates if r['experiment']=='baseline_recipe' and r['condition']==engine+':'+recipe]
            if len(matched)!=1:raise ValueError((name,engine,recipe,len(matched)))
            selected.append((matched[0],primary))
    assert len(expected)==len(selected)==14
    with args.report.open('x',newline='',encoding='utf-8') as out:
        writer=csv.writer(out);writer.writerow(['model','seed','n','accuracy','macro_f1','recorded_accuracy','recorded_macro_f1','match','error'])
        successes=0
        for r,primary in selected:
            modelid=r['model'].lower()
            try:
                with zipfile.ZipFile(args.archives/r['asset']) as z: data=z.read(r['member'])
                if hashlib.sha256(data).hexdigest()!=r['sha256']:raise ValueError('Checkpoint digest mismatch')
                ckpt=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
                # The four additional baselines used a separate evaluator.
                from configs import brisc2025
                additional_baselines = {'mobilenetv2', 'densenet121', 'tiny_vit_5m_224', 'deit_tiny_patch16_224'}
                batch = 32 if modelid in additional_baselines else brisc2025.batch_size
                torch.backends.cudnn.deterministic = modelid in additional_baselines
                if primary and primary['condition']!='original_common':
                    torch.backends.cudnn.deterministic = True
                    import importlib,json
                    name=primary['condition'];recipe=primary['configuration_id']
                    engine=importlib.import_module('experiments.'+name+'.run')
                    cfg=json.loads((engine.ROOT/'experiment.json').read_text(encoding='utf-8'))
                    spec=cfg['models'][recipe];batch=spec['batch_size']
                    model=engine.build_model(recipe,spec.get('drop_path_rate'))
                else:model=create_model(modelid,4)
                loader=torch.utils.data.DataLoader(dataset,batch_size=args.batch or batch,shuffle=False,num_workers=0)
                load_state_dict_for_eval(model,ckpt,modelid)
                del ckpt,data
                model.to(args.device).eval()
                y,yhat=[],[]
                with torch.inference_mode():
                    for x,labels in loader:
                        y.extend(labels.tolist());yhat.extend(model(x.to(args.device)).argmax(1).cpu().tolist())
                acc=sum(a==b for a,b in zip(y,yhat))/len(y);f1=f1_score(y,yhat,average='macro')
                exp=expected[modelid];match=abs(acc-float(exp['accuracy']))<1e-10 and abs(f1-float(exp['macro_f1']))<1e-10
                writer.writerow([modelid,args.seed,len(y),acc,f1,exp['accuracy'],exp['macro_f1'],match,'']);successes+=match
                del model
                print(modelid,acc,f1,match,flush=True)
            except Exception as exc:
                writer.writerow([modelid,args.seed,0,'','','','',False,type(exc).__name__+': '+str(exc)]);print(modelid,type(exc).__name__,str(exc),flush=True)
            out.flush();gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
    if successes!=14:raise SystemExit(f'{successes}/14 reproduced for seed {args.seed}')

if __name__=='__main__':
    main()


"""Fixed PMRAM queue. All learning uses the unmodified copied paper loops."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,csv,gc,hashlib,json,os,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['PYTHONUNBUFFERED']='1'
from configs.pmram import bind,PROTOCOL_PATH,MANIFEST_PATH
from utils.checkpointing import atomic_json_dump,validate_checkpoint_metadata,load_pruning_masks
from utils.runtime import require_validated_runtime,runtime_provenance,project_source_fingerprint
OUT=ROOT/'outputs/pmram_5070'

def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def inside(p):
    p=Path(p).resolve()
    assert p.is_relative_to(ROOT),str(p)
    return p
def protocol():
    p=read(PROTOCOL_PATH)
    assert p['seeds']==[1,10,11,100,110]
    assert p['models']==['MSLKNet','densenet121','xception','inception_resnet_v2']
    assert p['pruning_ratios']==[.5,.7] and p['pretrained_weights'] is False
    assert p['training']=={'num_classes':4,'image_size':[224,224],'batch_size':64,'epochs':500,'learning_rate':.001,'weight_decay':0,'use_amp':True,'amp_init_scale':128.0}
    assert p['retraining_learning_rate']==.0001 and p['split_seed']==42
    return p

def verify_sources(check_original=False):
    records=read(ROOT/'configs/source_copy_manifest.json')
    for r in records:
        assert sha(inside(ROOT/r['relative_path']))==r['sha256'],r['relative_path']
        if check_original:assert sha(ROOT.parents[1]/r['source'])==r['sha256'],r['source']
    return len(records)

def contract():
    project_source_fingerprint.cache_clear()
    files=['configs/pmram_protocol.json','configs/source_copy_manifest.json','configs/reference_submission_protocol.json','data/pmram_v1/cleaned/manifests/summary.json','data/pmram_v1/cleaned/manifests/inventory.csv']
    return {'source_fingerprint':project_source_fingerprint(),**{f:sha(ROOT/f) for f in files}}

def verify_data(pixel_check=False):
    import numpy as np
    from PIL import Image
    m=read(MANIFEST_PATH)
    inventory=MANIFEST_PATH.parent/'inventory.csv'
    assert sha(inventory)==m['inventory_sha256']
    with inventory.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==1408 and len({r['pixel_sha256'] for r in rows})==1408
    with (ROOT/'data/provenance/brisc_raw_pixel_hashes.csv').open(encoding='utf-8-sig',newline='') as f:brisc={r['pixel_sha256'] for r in csv.DictReader(f)}
    assert not brisc.intersection(r['pixel_sha256'] for r in rows)
    for r in rows:
        path=inside(ROOT/r['relative_path'])
        assert sha(path)==r['file_sha256'],str(path)
        if pixel_check:
            with Image.open(path) as im:
                im=im.convert('RGB');im.load()
                h=hashlib.sha256(f'RGB:{im.width}x{im.height}:'.encode()+im.tobytes()).hexdigest()
                assert h==r['pixel_sha256']
    train,_,retrain,a,b=bind()
    assert a.train_dir==b.train_dir and a.test_dir==b.test_dir and a.learning_rate==.001 and b.learning_rate==.0001
    for seed in protocol()['seeds'] if pixel_check else [1]:
        tl,vl,meta=train.get_loaders(loader_seed=seed,return_metadata=True)
        tr,vr,rm=retrain.get_loaders(loader_seed=seed,return_metadata=True)
        assert meta['selected_split_fingerprint']==rm['selected_split_fingerprint']
        assert len(tl.dataset)==938 and len(vl.dataset)==235
        assert tl.batch_size==tr.batch_size==64 and not tl.drop_last and tl.num_workers==0
        assert tl.dataset.indices.tolist()==tr.dataset.indices.tolist()
        assert vl.dataset.indices.tolist()==vr.dataset.indices.tolist()
        selected={}
        for role,loader in [('train',tl),('validation',vl)]:
            selected[role]={Path(loader.dataset.dataset.samples[int(i)][0]).resolve().relative_to(ROOT).as_posix() for i in loader.dataset.indices}
            assert selected[role]=={r['relative_path'] for r in rows if r['split']==role}
        assert not selected['train'].intersection(selected['validation'])
        expected={'glioma':0,'meningioma':1,'no_tumor':2,'pituitary':3}
        assert meta['class_to_idx']==expected
        if seed==1:reference=meta['selected_split_fingerprint']
        assert meta['selected_split_fingerprint']==reference
    return meta,rows

def job_list():
    p=protocol();jobs=[]
    for seed in p['seeds']:
        jobs += [{'kind':'train','model':'MSLKNet','seed':seed},{'kind':'prune','model':'MSLKNet','seed':seed},{'kind':'retrain','model':'MSLKNet','seed':seed}]
        jobs += [{'kind':'train','model':model,'seed':seed} for model in p['models'][1:]]
    for seed in p['seeds']:
        jobs += [{'kind':'evaluate','model':'MSLKNet','seed':seed,'state':s} for s in ['trained','pruned','retrained']]
        jobs += [{'kind':'evaluate','model':model,'seed':seed,'state':'trained'} for model in p['models'][1:]]
    for j in jobs:j['id']=f"{j['kind']}_{j['model']}_{j.get('state','')}_seed{j['seed']}".replace('__','_')
    assert len(jobs)==60 and sum(j['kind'] in ('train','retrain') for j in jobs)==25
    return jobs

def checkpoint_paths(model,seed,state,a):
    if state=='trained':
        folder=inside(Path(a.trained_model_dir(model))/f'seed_{seed}')
        return folder/f'best_model_{model}.pt',folder/'training_metadata.json'
    if state=='pruned':
        c=inside(Path(a.pruned_model_dir(model))/'50_70%'/f'pruned_model_seed{seed}.pt')
        return c,Path(str(c)+'.metadata.json')
    folder=inside(Path(a.retrained_model_dir(model))/'50_70%'/f'seed_{seed}')
    return folder/f'best_model_{model}_retrained.pt',folder/'retraining_metadata.json'

def validate_checkpoint(model,seed,state,a,selected):
    c,m=checkpoint_paths(model,seed,state,a)
    record=validate_checkpoint_metadata(c,m,expected_model_name=model,expected_seed=seed,expected_dataset_name=a.dataset_name,expected_dataset_fingerprint=a.dataset_fingerprint,expected_ratio_label='50_70%' if state!='trained' else None,expected_architecture_variant='rgb_single_3x3_stride2_stage1_v1' if model=='MSLKNet' else model)
    if state=='trained':
        assert record['training_status']=='completed' and record['pretrained_weights'] is False
    elif state=='retrained':assert record['run_status']=='completed'
    if state!='pruned':assert record['selected_split_fingerprint']==selected['selected_split_fingerprint']
    assert record['source_fingerprint']==project_source_fingerprint()
    return c,record

def check_sparse(model,seed,a):
    import torch
    c,m=checkpoint_paths('MSLKNet',seed,'pruned',a)
    dense,_=checkpoint_paths('MSLKNet',seed,'trained',a)
    pruned=torch.load(c,map_location='cpu',weights_only=True)
    original=torch.load(dense,map_location='cpu',weights_only=True)
    scratch=__import__('tools.train',fromlist=['create_model']).create_model('MSLKNet',4)
    scratch.load_state_dict(pruned)
    masks=load_pruning_masks(c,scratch,expected_model_name='MSLKNet',expected_seed=seed,expected_dataset_name=a.dataset_name,expected_dataset_fingerprint=a.dataset_fingerprint,expected_ratio_label='50_70%',expected_architecture_variant='rgb_single_3x3_stride2_stage1_v1')
    assert len(masks)==6 and sum(int((x==0).sum()) for x in masks.values())==6690816
    modules=dict(scratch.named_modules())
    for key,mask in masks.items():
        kernel=modules[key.removesuffix('.weight')].kernel_size
        assert kernel in ((9,9),(15,15)) and not key.startswith('stem.')
        rate=.5 if kernel==(9,9) else .7
        assert int((mask==0).sum())==round(mask.numel()*rate)
        assert torch.equal(pruned[key],original[key]*mask)
    for key,value in original.items():
        if key not in masks:assert torch.equal(pruned[key],value),key
    state=model.state_dict()
    for key,mask in masks.items():assert torch.count_nonzero(state[key].cpu()[mask==0])==0,key
    return {'masked_tensors':6,'removed_positions':6690816,'retained_positions':4154212}

def evaluate(job,selected):
    import torch,numpy as np
    from torchvision import datasets,transforms
    from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,classification_report
    train,_,_,a,_=bind()
    c,record=validate_checkpoint(job['model'],job['seed'],job['state'],a,selected)
    model=train.create_model(job['model'],4)
    model.load_state_dict(torch.load(c,map_location='cpu',weights_only=True))
    sparse=check_sparse(model,job['seed'],a) if job['state']!='trained' else None
    transform=transforms.Compose([transforms.Lambda(lambda im:im.convert('RGB')),transforms.Resize(a.image_size),transforms.ToTensor()])
    ds=datasets.ImageFolder(a.test_dir,transform=transform)
    assert ds.class_to_idx==selected['class_to_idx'] and len(ds)==235
    dl=torch.utils.data.DataLoader(ds,batch_size=64,shuffle=False,num_workers=0)
    model=model.cuda().eval();labels=[];preds=[];losses=[];rows=[]
    with torch.inference_mode():
        for x,y in dl:
            logits=model(x.cuda().float())
            assert logits.dtype==torch.float32 and tuple(logits.shape)==(len(y),4) and torch.isfinite(logits).all()
            batchloss=torch.nn.functional.cross_entropy(logits,y.cuda(),reduction='none')
            for target,pred,loss,logit in zip(y.tolist(),logits.argmax(1).cpu().tolist(),batchloss.cpu().tolist(),logits.cpu().tolist()):
                rows.append([Path(ds.samples[len(labels)][0]).relative_to(ROOT).as_posix(),target,pred,loss,*logit]);labels.append(target);preds.append(pred);losses.append(loss)
    dest=OUT/'results'/f"{job['model']}_{job['state']}_seed{job['seed']}"
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'predictions.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['image','target','prediction','loss','logit_0','logit_1','logit_2','logit_3']);w.writerows(rows)
    metrics={'status':'completed','job':job,'num_images':len(labels),'accuracy':float(accuracy_score(labels,preds)),'macro_f1':float(f1_score(labels,preds,labels=range(4),average='macro',zero_division=0)),'loss':float(np.mean(losses)),'class_names':ds.classes,'confusion_matrix':confusion_matrix(labels,preds,labels=range(4)).tolist(),'classification_report':classification_report(labels,preds,labels=range(4),target_names=ds.classes,output_dict=True,zero_division=0),'checkpoint':c.relative_to(ROOT).as_posix(),'checkpoint_sha256':sha(c),'predictions_sha256':sha(dest/'predictions.csv'),'dataset_fingerprint':a.dataset_fingerprint,'selected_split_fingerprint':selected['selected_split_fingerprint'],'sparse_check':sparse,'runtime':runtime_provenance()}
    atomic_json_dump(metrics,dest/'metrics.json')
    return metrics

def worker(job):
    require_validated_runtime();verify_sources();frozen=read(ROOT/'audit/preflight.json')
    assert frozen['status']=='passed' and contract()==frozen['contract']
    selected,_=verify_data()
    train,prune,retrain,a,_=bind()
    assert __import__('torch').cuda.is_available()
    if job['kind']=='train':
        train.run_training(job['model'],job['seed'],save_dir=a.trained_model_dir(job['model']),run_label='PMRAM scratch training',overwrite=False)
        c,record=validate_checkpoint(job['model'],job['seed'],'trained',a,selected)
    elif job['kind']=='prune':
        validate_checkpoint('MSLKNet',job['seed'],'trained',a,selected)
        prune.prune_model(.5,.7,job['seed'],'MSLKNet',overwrite=False)
        c,record=validate_checkpoint('MSLKNet',job['seed'],'pruned',a,selected)
        import torch
        model=train.create_model('MSLKNet',4);model.load_state_dict(torch.load(c,map_location='cpu',weights_only=True))
        check_sparse(model,job['seed'],a)
    elif job['kind']=='retrain':
        validate_checkpoint('MSLKNet',job['seed'],'pruned',a,selected)
        retrain.run_retrain(.5,.7,job['seed'],'MSLKNet',overwrite=False)
        c,record=validate_checkpoint('MSLKNet',job['seed'],'retrained',a,selected)
        import torch
        model=train.create_model('MSLKNet',4);model.load_state_dict(torch.load(c,map_location='cpu',weights_only=True))
        check_sparse(model,job['seed'],a)
    else:
        record=evaluate(job,selected);c=ROOT/record['checkpoint']
    assert contract()==frozen['contract']
    atomic_json_dump({'job':job,'status':'completed','finished_utc':now(),'checkpoint':c.relative_to(ROOT).as_posix(),'checkpoint_sha256':sha(c)},OUT/'jobs'/f"{job['id']}.json")

def preflight():
    import torch
    from utils.amp import make_grad_scaler,autocast_context,backward_and_step,require_finite_model_state
    require_validated_runtime();assert torch.cuda.is_available()
    p=protocol();verify_sources(check_original=True)
    selected,_=verify_data(pixel_check=True)
    train,_,retrain,a,b=bind()
    reference=read(ROOT/'configs/reference_submission_protocol.json')
    for key in ('batch_size','epochs','weight_decay','learning_rate'):
        refkey='max_epochs' if key=='epochs' else key
        assert getattr(a,key)==reference['dense_training'][refkey]
    assert b.learning_rate==reference['retraining']['learning_rate']
    assert p['seeds']==reference['training_seeds']
    assert retrain.EARLY_STOPPING_PATIENCE==10 and retrain.EARLY_STOPPING_WINDOW==5
    smoke=[]
    for name in p['models']:
        print('GPU preflight:',name,flush=True)
        train.set_seed(1)
        tl,vl,_=train.get_loaders(loader_seed=1,return_metadata=True)
        images,targets=next(iter(tl))
        model=train.create_model(name,4).cuda().train()
        params=sum(x.numel() for x in model.parameters())
        if name=='MSLKNet':
            assert params==10845028 and model.architecture_variant==reference['architecture_variant']
            assert model.stem[0].kernel_size==(3,3) and model.stem[0].stride==(2,2)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=0)
        scaler=make_grad_scaler(torch.device('cuda'),True,128)
        torch.cuda.reset_peak_memory_stats()
        with autocast_context(torch.device('cuda'),True):
            logits=model(images.cuda());loss=torch.nn.functional.cross_entropy(logits,targets.cuda())
        assert torch.isfinite(loss)
        step=backward_and_step(loss,optimizer,scaler)
        require_finite_model_state(model)
        model.eval()
        with torch.no_grad():
            val=model(images[:2].cuda().float())
            assert val.dtype==torch.float32 and val.shape==(2,4) and torch.isfinite(val).all()
        smoke.append({'model':name,'parameters':params,'full_batch':64,'finite_loss':float(loss.detach()),'optimizer_step_succeeded':step.succeeded,'peak_allocated_bytes':torch.cuda.max_memory_allocated()})
        del model,optimizer,scaler,logits,loss,val,images,targets,tl,vl
        gc.collect();torch.cuda.empty_cache()
    for prefix in ('tools','models','utils','configs'):
        for n,m in list(sys.modules.items()):
            if (n==prefix or n.startswith(prefix+'.')) and getattr(m,'__file__',None):assert Path(m.__file__).resolve().is_relative_to(ROOT),(n,m.__file__)
    report={'status':'passed','completed_utc':now(),'runtime':runtime_provenance(),'contract':contract(),'dataset':read(MANIFEST_PATH),'selected_split_fingerprint':selected['selected_split_fingerprint'],'core_source_bytes_match_original':True,'all_five_seed_and_retrain_memberships_identical':True,'smoke_checks':smoke,'jobs':job_list(),'training_phases':25}
    atomic_json_dump(report,ROOT/'audit/preflight.json')
    print(json.dumps({'status':'passed','training_phases':25,'split':[938,235,235],'smoke':smoke}),flush=True)

def summarize():
    import numpy as np
    from sklearn.metrics import accuracy_score,f1_score
    groups={};rows=[]
    for j in job_list():
        if j['kind']!='evaluate':continue
        d=OUT/'results'/f"{j['model']}_{j['state']}_seed{j['seed']}";m=read(d/'metrics.json')
        assert sha(d/'predictions.csv')==m['predictions_sha256']
        with (d/'predictions.csv').open(encoding='utf-8',newline='') as f:r=list(csv.DictReader(f))
        truth=[int(x['target']) for x in r];pred=[int(x['prediction']) for x in r]
        acc=accuracy_score(truth,pred);f1=f1_score(truth,pred,labels=range(4),average='macro',zero_division=0)
        assert len(r)==235 and abs(acc-m['accuracy'])<1e-12 and abs(f1-m['macro_f1'])<1e-12
        key=(j['model'],j['state']);groups.setdefault(key,[]).append((acc,f1))
        rows.append({'model':j['model'],'state':j['state'],'seed':j['seed'],'accuracy':acc,'macro_f1':f1})
    with (OUT/'results/seed_results.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for (model,state),values in groups.items():
        assert len(values)==5
        a=np.asarray(values)*100
        summary.append({'model':model,'state':state,'seeds':5,'accuracy_mean_percent':float(a[:,0].mean()),'accuracy_sample_sd':float(a[:,0].std(ddof=1)),'macro_f1_mean_percent':float(a[:,1].mean()),'macro_f1_sample_sd':float(a[:,1].std(ddof=1))})
    with (OUT/'results/summary.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)

def execute():
    frozen=read(ROOT/'audit/preflight.json')
    assert frozen['status']=='passed' and contract()==frozen['contract']
    verify_sources(check_original=True);protocol()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'logs').mkdir(exist_ok=True)
    lock=OUT/'queue.lock';state_path=OUT/'status.json'
    if state_path.exists():raise FileExistsError('Queue already has a run; no silent restart')
    owner={'pid':os.getpid(),'started_utc':now()}
    with lock.open('x',encoding='utf-8') as f:json.dump(owner,f)
    state={'status':'running','controller_pid':os.getpid(),'started_utc':now(),'total_jobs':60,'total_training_phases':25,'completed_jobs':[],'completed_training_phases':0,'child_pid':None}
    child=None
    try:
        for j in job_list():
            assert contract()==frozen['contract']
            if (OUT/'STOP_AFTER_CURRENT_JOB').exists():
                state['status']='stopped_at_user_marker';break
            state.update(current_job=j,heartbeat_utc=now(),child_pid=None)
            atomic_json_dump(state,state_path)
            logfile=OUT/'logs'/f"{j['id']}.log"
            with logfile.open('x',encoding='utf-8') as log:
                env={**os.environ,'CONDA_DEFAULT_ENV':'medicalaifinal','PYTHONIOENCODING':'utf-8','MSLKNET_BRISC_OUTPUT_ROOT':str(ROOT/'outputs/unused_brisc_default')}
                child=subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'pipeline.py'),'--worker',j['id']],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                state['child_pid']=child.pid;state['current_log']=logfile.relative_to(ROOT).as_posix()
                while child.poll() is None:
                    state['heartbeat_utc']=now();atomic_json_dump(state,state_path);time.sleep(5)
                if child.returncode:raise RuntimeError(f"Worker failed ({child.returncode}): {j['id']}; preserve log and partial output")
            state['child_pid']=None
            result=read(OUT/'jobs'/f"{j['id']}.json");assert result['status']=='completed'
            state['completed_jobs'].append(j['id'])
            if j['kind'] in ('train','retrain'):state['completed_training_phases']+=1
            atomic_json_dump(state,state_path)
        else:
            summarize();state['status']='completed';state['finished_utc']=now()
    except BaseException as e:
        state.update(status='failed',error=f'{type(e).__name__}: {e}',finished_utc=now())
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        state['child_pid']=None
        traceback.print_exc()
        raise
    finally:
        atomic_json_dump(state,state_path)
        if lock.exists() and read(lock)==owner:lock.unlink()

if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight',action='store_true');group.add_argument('--execute',action='store_true');group.add_argument('--worker')
    args=parser.parse_args()
    if args.preflight:preflight()
    elif args.execute:execute()
    else:
        matches=[j for j in job_list() if j['id']==args.worker]
        assert len(matches)==1
        worker(matches[0])

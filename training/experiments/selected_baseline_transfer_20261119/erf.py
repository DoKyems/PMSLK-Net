from common import *
import statistics
import numpy as np
import torch
from tools import analyze_erf as prior
from tools.analyze_erf_28 import feature28

ENDPOINTS={
    "densenet121":[("features.relu0",112),("features.denseblock2",28),("features.norm5",7)],
    "xception":[("act2",109),("block2",28),("act4",7)],
    "inception_resnet_v2":[("conv2d_2b",109),("repeat",25),("conv2d_7b",5)],
}
STAGES=("stride2","stride8","native_final")

def measure(model,name,imgs):
    spec=ENDPOINTS[name]
    captured={}
    def hook(key):
        def capture(module,inputs,output):
            captured[key]=output.clone()
        return capture
    handles=[model.get_submodule(key).register_forward_hook(hook(key)) for key,_ in spec]
    sums={(s,m):np.zeros((224,224),dtype=np.float64) for s in STAGES for m in prior.METHODS}
    try:
        for idx,img in enumerate(imgs):
            x=img[None].cuda().requires_grad_(True)
            logits=model(x)
            features=[captured[key] for key,_ in spec]
            if name=="densenet121":features[-1]=features[-1].relu()
            if idx==0:
                with torch.no_grad():
                    head=model.forward_head(features[-1]) if name!="densenet121" else prior.head_logits(model,name,features[-1])
                    torch.testing.assert_close(head,logits)
                    if name in ("densenet121","xception"):
                        early,final=prior.feature_pair(model,name,x,"output_stride2")
                        torch.testing.assert_close(early,features[0]);torch.testing.assert_close(final,features[2])
                        torch.testing.assert_close(feature28(model,name,x),features[1])
            for i,((key,side),feat) in enumerate(zip(spec,features,strict=True)):
                check(tuple(feat.shape[-2:])==(side,side),(name,key,feat.shape))
                g=torch.autograd.grad(prior.objective(feat),x,retain_graph=i<2)[0]
                check(torch.isfinite(g).all().item(),(name,key,idx))
                for method,v in (("positive",g.clamp_min(0)),("absolute",g.abs())):
                    sums[STAGES[i],method]+=v.sum(1)[0].detach().cpu().numpy()
            captured.clear()
    finally:
        for h in handles:h.remove()
    maps={};rows=[]
    for (stage,method),total in sums.items():
        avg=total/len(imgs)
        check(avg.sum()>0,(name,stage,method))
        norm=avg/avg.sum()
        metrics={"A"+str(q):prior.mass_area(norm,q/100) for q in (50,90,95)}
        check(abs(norm.sum()-1)<1e-10 and metrics["A50"]<=metrics["A90"]<=metrics["A95"],metrics)
        maps[stage+"_"+method]=norm
        key,side=spec[STAGES.index(stage)]
        rows.append(dict(stage=stage,layer=key,side=side,method=method,images=len(imgs),**metrics))
    return maps,rows

def run(plan):
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    from run import start_model
    out=R/"outputs/erf";out.mkdir(parents=True,exist_ok=True)
    selected,imgs,_=prior.cohort(32)
    check(selected==csvrows(P/"results/erf/early_stride2_20260921/image_manifest.csv"),"ERF cohort")
    writecsv(out/"image_manifest.csv",list(selected[0]),selected)
    cohort_hash=sha(out/"image_manifest.csv");values=[]
    for ref in plan["brisc_checkpoint_sources"]:
        seed=ref["seed"];name=ref["model"];path=P/ref["path"]
        check(sha(path)==ref["sha256"],path)
        folder=out/name/f"seed_{seed}";folder.mkdir(parents=True,exist_ok=True)
        mark=folder/"completed.json";arrays=folder/"maps.npz"
        if mark.exists():
            record=read(mark);check(record["source"]==ref and record["cohort_sha256"]==cohort_hash and record["maps_sha256"]==sha(arrays),mark)
        else:
            model=start_model(plan,ref).eval().requires_grad_(False)
            blob=torch.load(path,map_location="cpu",weights_only=True);model.load_state_dict(blob["state_dict"],strict=True);del blob
            maps,rows=measure(model,name,imgs)
            with (folder/"maps.tmp").open("wb") as f:np.savez_compressed(f,**maps)
            os.replace(folder/"maps.tmp",arrays)
            record=dict(source=ref,cohort_sha256=cohort_hash,maps_sha256=sha(arrays),metrics=rows)
            save(mark,record);del model;torch.cuda.empty_cache()
        values.extend(dict(model=name,seed=seed,**r) for r in record["metrics"])
    check(len(values)==90,"incomplete ERF")
    writecsv(out/"seed_metrics.csv",list(values[0]),values)
    summary=[]
    for name in ENDPOINTS:
        for st in STAGES:
            for method in prior.METHODS:
                group=[r for r in values if (r["model"],r["stage"],r["method"])==(name,st,method)]
                check(sorted(r["seed"] for r in group)==SEEDS,group)
                raw=[r["A90"] for r in group]
                summary.append(dict(model=name,stage=st,native_side=group[0]["side"],method=method,mean_A90_percent=statistics.mean(raw),sample_sd_A90_percent=statistics.stdev(raw)))
    writecsv(out/"summary.csv",list(summary[0]),summary)



from common import *
from types import SimpleNamespace
from tools import train
from torchvision.datasets import ImageFolder
from collections import Counter
import importlib.metadata
from functools import lru_cache
PM=P/"experiments/pmram_replication_20261024"
@lru_cache(maxsize=None)
def image_sha(path):
    return sha(path)
def convert(entries):
    return [{"relative_path":Path(p).relative_to(P).as_posix(),"label":int(y),"file_sha256":image_sha(p)} for p,y in entries]
def pack(loader):
    sub=loader.dataset
    return convert([sub.dataset.samples[int(i)] for i in sub.indices])
def prepare():
    names=chosen(); recipes={}; sources={}; reference_weights=[]
    for factory,name in names.items():
        m=EXPS[factory]; cfg=read(m.ROOT/"experiment.json");recipes[factory]=cfg["models"][name]
        seal=m.ROOT/"provenance/seal.json"
        for rel,original in read(seal).items():check(sha(m.ROOT/rel)==original,m.ROOT/rel)
        for pkg,required in read(m.ROOT/"provenance/runtime.json").items():check(importlib.metadata.version(pkg)==required,pkg)
        for seed in SEEDS:
            folder=m.ROOT/"outputs/training"/name/f"seed_{seed}"
            old=m.complete(folder,m.identity(cfg,name,seed));check(old and old["state"]=="completed",folder)
            check(old["tf32_matmul"] is False and old["tf32_cudnn"] is True,(factory,seed,"runtime precision"))
            check(recipes[factory]["training_precision"]=="float16" and cfg["common"]["amp_init_scale"]==128.0,(factory,"AMP policy"))
            reference_weights.append(dict(model=factory,seed=seed,path=(folder/"best.pt").relative_to(P).as_posix(),sha256=old["checkpoint_sha256"]))
        for p in [m.ROOT/"run.py",seal,m.ROOT/"experiment.json"]:
            sources[p.relative_to(P).as_posix()]=sha(p)
    cnn.verify_optimizer_implementation()
    for p in [P/"tools/train.py",P/"tools/analyze_erf.py",P/"tools/analyze_erf_28.py",P/"utils/amp.py",P/"results/integration_20261101/supplementary_best_test_comparison.csv"]:
        sources[p.relative_to(P).as_posix()]=sha(p)
    sets={}
    for project in ["brisc05","brisc10","brisc25","brisc50","pmram","imagenette2_4class","imagewoof2_4class"]:
        print("Checking image bytes, labels and subset",project,flush=True)
        frac=int(project[-2:])/100 if project.startswith("brisc") else 1.
        if project.startswith("brisc"):
            root=Path(train.config.dataset_root)
            historical=P/"outputs/densenet_auxiliary_20260925"/f"reduced_{int(100*frac)}pct_seed_1"/"metrics.json"
            truth={role:[r for r in csvrows(cnn.ROOT/"data"/f) if r["role"]==role] for role,f in [("train","development.csv"),("validation","development.csv"),("test","test.csv")]}
        elif project=="pmram":
            root=PM/"data/pmram_v1/cleaned/classification_task"
            historical=None
            raw=csvrows(root.parent/"manifests/inventory.csv")
            truth={role:[{"relative_path":(PM/r["relative_path"]).relative_to(root).as_posix(),"label":r["target"],"file_sha256":r["file_sha256"]} for r in raw if r["split"]==role] for role in ("train","validation","test")}
        else:
            root=P/"data/natural_images/processed"/project
            historical=P/"outputs/densenet_auxiliary_20260925"/(project+"_seed_1")/"metrics.json"
            raw=csvrows(root/"split_manifest.csv")
            lookup=ImageFolder(root/"train").class_to_idx
            truth={role:[{"relative_path":r["destination_path"],"label":lookup[r["class_name"]],"file_sha256":r["sha256"]} for r in raw if r["split"]==("val" if role=="validation" else role)] for role in ("train","validation","test")}
        cfg=SimpleNamespace(train_dir=str(root/"train"),val_dir=str(root/"val") if (root/"val").is_dir() else None,image_size=(224,224),batch_size=32,split_seed=42)
        tl,vl,meta=train.get_loaders(frac,frac,subset_seed=42,loader_seed=1,return_metadata=True,dataset_config=cfg)
        if historical:check(meta["selected_split_fingerprint"]==read(historical)["selected_split_fingerprint"],(project,"historical split"))
        records={"train":pack(tl),"validation":pack(vl),"test":convert(ImageFolder(root/"test").samples)}
        for role,rows in records.items():
            ref={(r["relative_path"].replace("\\","/"),int(r["label"]),r["file_sha256"]) for r in truth[role]}
            actual={(Path(P/r["relative_path"]).relative_to(root).as_posix(),r["label"],r["file_sha256"]) for r in rows}
            check(len(actual)==len(rows) and (actual<=ref if project.startswith("brisc") and role!="test" else actual==ref),(project,role,"membership/label/hash"))
        sets[project]={"counts":{k:len(v) for k,v in records.items()},"classes":meta["class_to_idx"],"selected_split_fingerprint":meta["selected_split_fingerprint"]}
        for role,arr in records.items():
            f=R/"data"/project/(role+".csv");writecsv(f,list(arr[0]),arr)
            sets[project][role+"_sha256"]=sha(f)
    jobs=[dict(dataset=dataset,model=factory,seed=seed) for dataset in sets for seed in SEEDS for factory in names]
    check(len(jobs)==105,"job count")
    save(R/"plan.json",dict(recipes=recipes,names=names,seeds=SEEDS,datasets=sets,jobs=jobs,brisc_checkpoint_sources=reference_weights,source_hashes=sources,
        scripts={n:sha(R/n) for n in ("common.py","prepare.py","run.py","erf.py")},selection="BRISC highest five-seed mean test accuracy among evaluated settings; fixed on all follow-up sets"))
if __name__=="__main__":prepare()


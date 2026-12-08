from common import *
import argparse, gc, math, msvcrt, statistics, traceback
from contextlib import contextmanager
import torch
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

OUT=R/"outputs"
def jobpath(j):
    return OUT/"runs"/j["dataset"]/j["model"]/f"seed_{j['seed']}"
def engine(factory):
    return dense if factory=="densenet121" else cnn
def start_model(plan,j):
    return engine(j["model"]).build_model(plan["names"][j["model"]]).to("cuda")
def get_loader(plan,j,role):
    records=csvrows(R/"data"/j["dataset"]/(role+".csv"))
    return cnn.make_loader(records,{"dataset_root":str(P)},plan["recipes"][j["model"]]["batch_size"],j["seed"],role=="train")
def identity(plan,j):
    spec=plan["datasets"][j["dataset"]]
    return {**j,"recipe":plan["names"][j["model"]],"plan_sha256":sha(R/"plan.json"),"train_sha256":spec["train_sha256"],"validation_sha256":spec["validation_sha256"]}
def completed(plan,j):
    base=jobpath(j);p=base/"completed.json"
    if not p.exists():return None
    c=read(p);ident=identity(plan,j);check(all(c[k]==v for k,v in ident.items()),p)
    a=base/c["attempt"];hist=csvrows(a/"history.csv")
    check(sha(a/"best.pt")==c["checkpoint_sha256"] and sha(a/"history.csv")==c["history_sha256"],p)
    check(len(hist)==c["epochs"] and len(hist)>0 and int(hist[-1]["optimizer_updates"])>0,p)
    first=min(hist,key=lambda v:float(v["val_loss"]))
    check(int(first["epoch"])==c["best_epoch"] and float(first["val_loss"])==c["best_val_loss"],p)
    return c
@contextmanager
def lock():
    OUT.mkdir(exist_ok=True)
    with (OUT/"queue.lock").open("a+b") as f:
        if f.tell()==0:f.write(b"0");f.flush()
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
def check_inputs(plan):
    for n,h in plan["scripts"].items():check(sha(R/n)==h,n)
    for n,h in plan["source_hashes"].items():check(sha(P/n)==h,n)
    for d,s in plan["datasets"].items():
        for role in ("train","validation","test"):
            f=R/"data"/d/(role+".csv");check(sha(f)==s[role+"_sha256"],f)
    cnn.verify_optimizer_implementation()
def train_one(plan,j):
    base=jobpath(j);base.mkdir(parents=True,exist_ok=True)
    attempt=base/f"attempt_{time.time_ns()}";attempt.mkdir()
    ident=identity(plan,j);seed=j["seed"];spec=plan["recipes"][j["model"]];device=torch.device("cuda")
    eng=engine(j["model"]);start=time.time();cnn.set_seed(seed)
    model=start_model(plan,j);optim=eng.build_optimizer(model,spec,spec["lr"])
    scaler=amp.make_grad_scaler(device,True,128.)
    tl=get_loader(plan,j,"train");vl=get_loader(plan,j,"validation")
    scheduler=eng.build_epoch_scheduler(optim,spec);trajectory=eng.learning_rate_schedule(spec,len(tl))
    stop=eng.make_stopper(spec);best=math.inf;steps=skipped=0
    evidence={**ident,"attempt":attempt.name,"started":start,"batch":spec["batch_size"],"device":torch.cuda.get_device_name(device),"state":"training","tf32_matmul":torch.backends.cuda.matmul.allow_tf32,"tf32_cudnn":torch.backends.cudnn.allow_tf32,"amp_init_scale":128.0}
    save(attempt/"status.json",evidence)
    with (attempt/"history.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["epoch","lr","train_loss","train_accuracy","val_loss","val_accuracy","seconds","optimizer_updates","overflow_skips"]);w.writeheader()
        for ep in range(spec["epochs"]):
            tick=time.monotonic();model.train();total=correct=0;ls=0.
            for idx,(x,y) in enumerate(tl):
                lr=eng.apply_learning_rate(optim,spec,trajectory,ep,idx,len(tl))
                x,y=x.to(device),y.to(device);optim.zero_grad(set_to_none=True)
                with amp.autocast_context(device,True):
                    logits=model(x);loss=torch.nn.functional.cross_entropy(logits,y)
                cnn.require_finite(logits,"training logits");cnn.require_finite(loss,"training CE")
                update=amp.backward_and_step(loss,optim,scaler);steps+=int(update.succeeded);skipped+=int(not update.succeeded)
                total+=len(y);ls+=loss.item()*len(y);correct+=int((logits.argmax(1)==y).sum().item())
            cnn.check_state(model,optim);val=cnn.evaluate_loader(model,vl,device)
            row=dict(epoch=ep+1,lr=lr,train_loss=ls/total,train_accuracy=correct/total,val_loss=val["loss"],val_accuracy=val["accuracy"],seconds=time.monotonic()-tick,optimizer_updates=steps,overflow_skips=skipped)
            check(all(math.isfinite(float(v)) for v in row.values()),row)
            w.writerow(row);f.flush()
            if val["loss"]<best:
                best=val["loss"]
                payload=cnn.checkpoint_payload(model,None,ident,ep+1,val)
                tmp=attempt/"best.tmp";torch.save(payload,tmp);os.replace(tmp,attempt/"best.pt");del payload
                evidence.update(best_epoch=ep+1,best_val_loss=best)
            eng.step_epoch_scheduler(scheduler,spec,ep,val);done=stop.update(val)
            evidence.update(epoch=ep+1,last_epoch=row,updated=time.time());save(attempt/"status.json",evidence)
            print(f"{j['dataset']} {j['model']} seed={seed} ep={ep+1} CE={best:.5f} steps={steps}",flush=True)
            if done:break
    check(steps>0,"all optimizer updates skipped")
    evidence.update(state="completed",epochs=ep+1,finished=time.time(),stop_reason="early_stopping" if done else "max_epochs",history_sha256=sha(attempt/"history.csv"),checkpoint_sha256=sha(attempt/"best.pt"))
    save(attempt/"status.json",evidence);save(base/"completed.json",evidence)
def eval_one(plan,j):
    c=completed(plan,j);check(c is not None,j);base=jobpath(j);out=base/"evaluation";out.mkdir(exist_ok=True)
    if (out/"metrics.json").is_file():
        m=read(out/"metrics.json")
        check(m["checkpoint_sha256"]==c["checkpoint_sha256"] and m["test_sha256"]==plan["datasets"][j["dataset"]]["test_sha256"] and m["predictions_sha256"]==sha(out/"predictions.csv"),out)
        return m
    blob=torch.load(base/c["attempt"]/"best.pt",map_location="cpu",weights_only=True)
    check(all(blob[k]==v for k,v in identity(plan,j).items()) and blob["epoch"]==c["best_epoch"],base)
    model=start_model(plan,j);model.load_state_dict(blob["state_dict"],strict=True);del blob
    val=cnn.evaluate_loader(model,get_loader(plan,j,"validation"),torch.device("cuda"))
    check(abs(val["loss"]-c["best_val_loss"])<1e-5,(j,val["loss"],c["best_val_loss"]))
    met=cnn.evaluate_loader(model,get_loader(plan,j,"test"),torch.device("cuda"))
    rows=csvrows(R/"data"/j["dataset"]/"test.csv")
    check([int(r["label"]) for r in rows]==met["labels"],j)
    outrows=[dict(relative_path=r["relative_path"],label=y,prediction=pred,**{f"p{k}":v for k,v in enumerate(probs)}) for r,y,pred,probs in zip(rows,met["labels"],met["predictions"],met["probabilities"],strict=True)]
    writecsv(out/"predictions.csv",list(outrows[0]),outrows)
    preds=csvrows(out/"predictions.csv");y=[int(r["label"]) for r in preds];yp=[int(r["prediction"]) for r in preds]
    acc=float(accuracy_score(y,yp));check(abs(acc-met["accuracy"])<1e-12,j)
    record={**identity(plan,j),"checkpoint_sha256":c["checkpoint_sha256"],"test_sha256":plan["datasets"][j["dataset"]]["test_sha256"],"predictions_sha256":sha(out/"predictions.csv"),"accuracy":acc,"macro_f1":float(f1_score(y,yp,labels=list(range(4)),average="macro",zero_division=0)),"confusion_matrix":confusion_matrix(y,yp,labels=list(range(4))).tolist(),"n":len(y),"cross_entropy":met["loss"]}
    save(out/"metrics.json",record);return record
def run():
    plan=read(R/"plan.json");check_inputs(plan)
    device=torch.device("cuda");check(torch.cuda.is_available(),device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=True
    status={"pid":os.getpid(),"started":time.time(),"target_fits":len(plan["jobs"])}
    try:
        for i,j in enumerate(plan["jobs"]):
            status.update(state="training",completed_fits=i,active=j);save(OUT/"status.json",status)
            if not completed(plan,j):train_one(plan,j)
            gc.collect();torch.cuda.empty_cache()
        for j in plan["jobs"]:check(completed(plan,j),j)
        status.update(state="evaluating",completed_fits=len(plan["jobs"]));save(OUT/"status.json",status)
        aggregate=[]
        for j in plan["jobs"]:
            aggregate.append(eval_one(plan,j));gc.collect();torch.cuda.empty_cache()
        table=[]
        for dataset in plan["datasets"]:
            for model in EXPS:
                group=[v for v in aggregate if v["dataset"]==dataset and v["model"]==model]
                check([r["seed"] for r in group]==SEEDS,(dataset,model))
                table.append(dict(dataset=dataset,model=model,n_seeds=len(group),**{f"{k}_{n}_percent":fun([100*v[k] for v in group]) for k in ("accuracy","macro_f1") for n,fun in (("mean",statistics.mean),("sample_sd",statistics.stdev))}))
        writecsv(OUT/"summary.csv",list(table[0]),table)
        status.update(state="erf",evaluated=len(aggregate));save(OUT/"status.json",status)
        import erf
        erf.run(plan)
        status.update(state="completed",finished=time.time(),erf_verified=True);save(OUT/"status.json",status)
    except BaseException:
        status.update(state="failed",error=traceback.format_exc(),failed=time.time());save(OUT/"status.json",status);raise
if __name__=="__main__":
    with lock():run()



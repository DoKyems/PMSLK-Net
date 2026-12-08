"""Use the BRISC transfer fit loop with five-class heads and five-class test metrics."""
from pathlib import Path
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from prepare import CLASSES, DATASET, ROOT, sha


def start_model(plan, job):
    import timm
    from torchvision.models import densenet121
    registry = {"inception_resnet_v2":"inception_resnet_v2","xception":"legacy_xception"}
    key = job["model"]
    assert job["dataset"]==DATASET and plan["recipes"][key]["factory"]==key
    if key=="densenet121":
        model=densenet121(weights=None,num_classes=len(CLASSES))
    else:
        model=timm.create_model(registry[key],pretrained=False,num_classes=len(CLASSES))
    return model.cuda()


def validate_test(base,plan,job):
    completed=base.completed(plan,job)
    base.check(completed is not None,job)
    place=base.jobpath(job)
    out=place/"evaluation"
    out.mkdir(exist_ok=True)
    checkpoint=place/completed["attempt"]/"best.pt"
    test=ROOT/"data"/DATASET/"test.csv"
    metrics_file=out/"metrics.json"
    if metrics_file.exists():
        saved=base.read(metrics_file)
        base.check(saved["plan_sha256"]==sha(ROOT/"plan.json") and saved["checkpoint_sha256"]==sha(checkpoint)
                   and saved["test_sha256"]==sha(test) and saved["predictions_sha256"]==sha(out/"predictions.csv"),out)
        return saved
    blob=torch.load(checkpoint,weights_only=True,map_location="cpu")
    base.check(all(blob[k]==v for k,v in base.identity(plan,job).items()) and blob["epoch"]==completed["best_epoch"],job)
    model=start_model(plan,job)
    model.load_state_dict(blob["state_dict"])
    device=torch.device("cuda")
    val=base.cnn.evaluate_loader(model,base.get_loader(plan,job,"validation"),device)
    base.check(abs(val["loss"]-completed["best_val_loss"])<1e-5,job)
    result=base.cnn.evaluate_loader(model,base.get_loader(plan,job,"test"),device)
    rows=base.csvrows(test)
    labels,preds=result["labels"],result["predictions"]
    base.check([int(r["label"]) for r in rows]==labels and set(labels)==set(range(len(CLASSES))),job)
    records=[]
    for r,y,p,probs in zip(rows,labels,preds,result["probabilities"],strict=True):
        base.check(len(probs)==len(CLASSES) and abs(sum(probs)-1)<1e-5,job)
        records.append(dict(relative_path=r["relative_path"],label=y,prediction=p,**{f"p{i}":prob for i,prob in enumerate(probs)}))
    base.writecsv(out/"predictions.csv",list(records[0]),records)
    keys=list(range(len(CLASSES)))
    metrics={**base.identity(plan,job),"n":len(rows),"checkpoint_sha256":sha(checkpoint),"test_sha256":sha(test),
             "predictions_sha256":sha(out/"predictions.csv"),"accuracy":accuracy_score(labels,preds),
             "macro_f1":f1_score(labels,preds,average="macro",labels=keys,zero_division=0),
             "confusion_matrix":confusion_matrix(labels,preds,labels=keys).tolist(),"cross_entropy":result["loss"]}
    base.save(metrics_file,metrics)
    return metrics


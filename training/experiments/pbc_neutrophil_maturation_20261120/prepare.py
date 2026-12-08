"""Prepare the five explicitly labelled neutrophil maturation stages of Barcelona PBC v1."""
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
DATA = ROOT / "data"
DATASET = "barcelona_pbc_maturation_v1"
DEST = DATA / DATASET
CLASSES = {code:code for code in ("BNE", "MMY", "MY", "PMY", "SNE")}
FULL_NAMES = dict(BNE="Band neutrophil", MMY="Metamyelocyte", MY="Myelocyte", PMY="Promyelocyte", SNE="Segmented neutrophil")
ROLES = ("train", "validation", "test")
TRANSFER = PROJECT / "experiments/selected_baseline_transfer_20261119/plan.json"
PMRAM = PROJECT / "experiments/pmram_replication_20261024/configs/pmram_protocol.json"
ARCHIVE = DATA / "PBC_dataset_normal_DIB.zip"
DIGEST = "6c50b82d1ab499b0b5a6beda0d0f75e6013df4a7233f116da354351ac10ca4f8"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen content mismatch: {path}")
        return
    with path.open("xb") as stream:
        stream.write(data)


def write_json(path, obj):
    freeze(path, (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())


def write_csv(path, rows):
    buff = io.StringIO(newline="")
    w = csv.DictWriter(buff, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    freeze(path, buff.getvalue().encode())


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    assert sha(ARCHIVE) == DIGEST
    ref = json.loads(TRANSFER.read_text(encoding="utf-8-sig"))
    pm = json.loads(PMRAM.read_text(encoding="utf-8-sig"))
    assert ref["seeds"] == pm["seeds"]
    external = PMRAM.parents[1] / "data"
    references = [external/"provenance/brisc_raw_pixel_hashes.csv",external/"pmram_v1/cleaned/manifests/inventory.csv",
                  PROJECT/"experiments/all_blood_4class_20261120/data/all_original_v1/raw_audit.csv"]
    outside = {r["pixel_sha256"] for path in references for r in records(path)}
    selected, groups, others = [], defaultdict(list), Counter()
    with zipfile.ZipFile(ARCHIVE) as z:
        for name in sorted(z.namelist()):
            p = PurePosixPath(name)
            if not (len(p.parts)==3 and p.parts[0]=="PBC_dataset_normal_DIB" and p.suffix.lower()==".jpg" and not p.name.startswith(".")):
                continue
            prefix = p.stem.split("_")[0].upper()
            payload = z.read(name)
            with Image.open(io.BytesIO(payload)) as img:
                im = img.convert("RGB")
                h = hashlib.sha256(f"RGB:{im.width}x{im.height}:".encode()+im.tobytes()).hexdigest()
            belongs = (p.parts[1]=="ig" and prefix in ("PMY","MY","MMY")) or (p.parts[1]=="neutrophil" and prefix in ("BNE","SNE"))
            if not belongs:
                others[h] += 1
                continue
            assert re.fullmatch(r"[A-Za-z]+_\d+\.jpg",p.name,re.I),name
            r = dict(source_member=name, category=prefix, pixel_sha256=h, file_sha256=hashlib.sha256(payload).hexdigest(), disposition="retained")
            selected.append(r)
            groups[h].append(r)
        source_counts = Counter(r["category"] for r in selected)
        assert source_counts == dict(BNE=1633, MMY=1015, MY=1137, PMY=592, SNE=1646)
        assert sum(others.values())+len(selected)==17092
        eligible = []
        for h, group in groups.items():
            for idx,r in enumerate(group):
                if len({v["category"] for v in group})>1 or h in others:
                    r["disposition"]="conflicting_or_unspecified_label"
                elif h in outside:
                    r["disposition"]="overlap_with_previous_dataset"
                elif idx:
                    r["disposition"]="same_class_exact_duplicate"
                else:
                    eligible.append(r)
        eligible.sort(key=lambda r:r["source_member"])
        labels = [r["category"] for r in eligible]
        dev,test = train_test_split(range(len(labels)),test_size=pm["test_fraction"],stratify=labels,random_state=pm["split_seed"])
        dev.sort()
        train,val = train_test_split(dev,test_size=pm["development_validation_fraction"],stratify=[labels[i] for i in dev],random_state=pm["split_seed"])
        inventory,counts = [],{}
        for role,indices in zip(ROLES,(train,val,test),strict=True):
            manifest=[]
            for i in sorted(indices):
                r=eligible[i]
                path=DEST/"images"/role/r["category"]/PurePosixPath(r["source_member"]).name
                freeze(path,z.read(r["source_member"]))
                data=dict(relative_path=path.relative_to(PROJECT).as_posix(),label=list(CLASSES).index(r["category"]),file_sha256=r["file_sha256"])
                manifest.append(data)
                inventory.append({**r,**data,"role":role})
            counts[role]=dict(Counter(labels[i] for i in indices))
            assert set(counts[role])==set(CLASSES)
            write_csv(DEST/(role+".csv"),manifest)
    assert len({r["pixel_sha256"] for r in inventory})==len(inventory)==len(eligible)
    write_csv(DEST/"inventory.csv",inventory)
    write_csv(DEST/"raw_audit.csv",selected)
    audit=dict(source_images=17092,selected_images=len(selected),source_class_counts=dict(source_counts),
               dispositions=dict(Counter(r["disposition"] for r in selected)),retained=len(inventory),split_counts=counts,
               cross_split_exact_pixel_overlap=0,patient_ids_available=False,split_unit="image",split_seed=pm["split_seed"])
    write_json(DEST/"audit.json",audit)
    fit_jobs=[{**j,"dataset":DATASET} for j in ref["jobs"] if j["dataset"]=="pmram"]
    assert len(fit_jobs)==15
    provenance=[TRANSFER,PMRAM,*references,DEST/"inventory.csv",DEST/"raw_audit.csv",DEST/"audit.json",PMRAM.parents[1]/"pipeline.py",
                *(ROOT/f for f in ("prepare.py","run_queue.py","baseline_jobs.py","verify_masks.py"))]
    spec={k:pm[k] for k in ("training","pruning_ratios","retraining_learning_rate","checkpoint_selection","early_stopping","pretrained_weights","augmentation","channel_normalization")}
    spec["training"]={**spec["training"],"num_classes":len(CLASSES)}
    plan=dict(dataset=DATASET,classes=FULL_NAMES,source_doi="10.17632/snkd93bnjr.1",license="CC BY 4.0",
              creators="Andrea Acevedo, Anna Merino, Santiago Alférez, Ángel Molina, Laura Boldú, José Rodellar",
              source_archive_sha256=DIGEST,subset="All expressly labelled PMY, MY, MMY, BNE and SNE images in the original IG and neutrophil folders; no performance-based class or image selection.",
              reference_hashes={x.relative_to(PROJECT).as_posix():sha(x) for x in provenance},seeds=ref["seeds"],split_seed=pm["split_seed"],
              jobs=fit_jobs,names=ref["names"],recipes=ref["recipes"],pmslk=spec,pmslk_variant="rgb_single_3x3_stride2_stage1_v1",
              pmslk_parameters=10845028+385,inventory_sha256=sha(DEST/"inventory.csv"),
              datasets={DATASET:{role+"_sha256":sha(DEST/(role+".csv")) for role in ROLES}})
    write_json(ROOT/"plan.json",plan)
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()


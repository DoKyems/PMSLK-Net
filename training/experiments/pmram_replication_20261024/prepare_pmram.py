"""Prepare PMRAM once, preserving source JPEG bytes and fixed image-level splits."""
from pathlib import Path, PurePosixPath
from collections import Counter,defaultdict
import csv,hashlib,io,json,zipfile
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parent

def sha(data): return hashlib.sha256(data).hexdigest()
def main():
    p=json.loads((ROOT/'configs/pmram_protocol.json').read_text())
    source=ROOT/p['source_archive']
    assert sha(source.read_bytes())==p['archive_sha256']
    out=ROOT/'data/pmram_v1/cleaned'
    if out.exists(): raise FileExistsError('Prepared dataset already exists; never silently resplit or overwrite')
    with (ROOT/'data/provenance/brisc_raw_pixel_hashes.csv').open(encoding='utf-8-sig',newline='') as f:
        ref=list(csv.DictReader(f))
    assert len(ref)==6000
    brisc_hashes={r['pixel_sha256'] for r in ref}
    mapping={'512Glioma':'glioma','512Meningioma':'meningioma','512Normal':'no_tumor','512Pituitary':'pituitary'}
    rows=[]; groups=defaultdict(list)
    with zipfile.ZipFile(source) as z:
        for name in sorted(z.namelist()):
            member=PurePosixPath(name)
            if member.parent.name not in mapping or member.suffix.lower()!='.jpg': continue
            payload=z.read(name)
            with Image.open(io.BytesIO(payload)) as im:
                im=im.convert('RGB');im.load()
                pixel=sha(f'RGB:{im.width}x{im.height}:'.encode()+im.tobytes())
            r={'source_member':name,'class':mapping[member.parent.name],'pixel_sha256':pixel,'file_sha256':sha(payload)}
            rows.append(r);groups[pixel].append(r)
        assert len(rows)==1505
        assert not any(len({r['class'] for r in g})>1 for g in groups.values())
        eligible=sorted([g[0] for h,g in groups.items() if h not in brisc_hashes],key=lambda r:(r['class'],PurePosixPath(r['source_member']).name))
        assert len(eligible)==1408
        expected={'glioma':368,'meningioma':327,'no_tumor':341,'pituitary':372}
        assert dict(Counter(r['class'] for r in eligible))==expected
        labels=[p['class_names'].index(r['class']) for r in eligible]
        dev,test=train_test_split(np.arange(len(eligible)),test_size=p['test_fraction'],shuffle=True,stratify=labels,random_state=p['split_seed'])
        dev=sorted(dev,key=lambda i:(eligible[i]['class'],PurePosixPath(eligible[i]['source_member']).name))
        tr,va=train_test_split(np.arange(len(dev)),test_size=.2,shuffle=True,stratify=[labels[i] for i in dev],random_state=42)
        train_ids={dev[i] for i in tr}; val_ids={dev[i] for i in va};test_ids=set(test)
        assert len(train_ids)==938 and len(val_ids)==235 and len(test_ids)==235
        assert not (train_ids&val_ids or train_ids&test_ids or val_ids&test_ids)
        manifest=[]
        for i,r in enumerate(eligible):
            role='test' if i in test_ids else 'validation' if i in val_ids else 'train'
            parent='test' if role=='test' else 'train'
            rel=Path('data/pmram_v1/cleaned/classification_task')/parent/r['class']/PurePosixPath(r['source_member']).name
            path=ROOT/rel;assert path.resolve().is_relative_to(ROOT)
            path.parent.mkdir(parents=True,exist_ok=True)
            payload=z.read(r['source_member'])
            with path.open('xb') as f:f.write(payload)
            manifest.append({**r,'split':role,'relative_path':rel.as_posix(),'target':p['class_names'].index(r['class'])})
    fingerprint=sha(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode())
    meta=out/'manifests';meta.mkdir()
    with (meta/'inventory.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
    counts={s:dict(Counter(r['class'] for r in manifest if r['split']==s)) for s in ['train','validation','test']}
    summary={'dataset_name':p['dataset_name'],'doi':p['dataset_doi'],'raw_images':1505,'internal_duplicate_excess':95,'brisc_matching_images':2,'retained_images':1408,'class_names':p['class_names'],'partition_counts':{s:sum(c.values()) for s,c in counts.items()},'partition_class_counts':counts,'split_seed':42,'test_fraction':p['test_fraction'],'validation_fraction_of_development':.2,'patient_grouping_available':False,'cleaned':{'fingerprint':fingerprint,'train_images':1173,'test_images':235,'train_class_counts':dict(Counter(r['class'] for r in manifest if r['split']!='test'))},'archive_sha256':p['archive_sha256'],'inventory_sha256':sha((meta/'inventory.csv').read_bytes()),'deduplication':'native-size decoded RGB exact pixels; retain first filename per pixel group; exclude all BRISC-matching groups','split_definition':'PMRAM test first at 1/6, then unchanged original stratified 80/20 development loader; fixed image-level split, no patient-level claim'}
    (meta/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

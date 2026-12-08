"""List or extract a trained model after verifying both archive and member digests."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import tempfile
import zipfile

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog',type=Path,default=Path(__file__).resolve().parent/'checkpoints')
    p.add_argument('--model')
    p.add_argument('--experiment')
    p.add_argument('--condition')
    p.add_argument('--stage')
    p.add_argument('--seed',type=int)
    p.add_argument('--archives',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    filters={k:str(v) for k,v in vars(a).items() if k in ('model','experiment','condition','stage','seed') and v is not None}
    found=[r for r in rows(a.catalog/'checkpoint_index.csv') if all(r[k]==v for k,v in filters.items())]
    if not found: p.error('No matching checkpoint')
    for r in found:
        print(*[r[k] for k in ('experiment','model','condition','stage','seed','status','asset','member')],sep='\t')
    if not a.output:return
    if len(found)!=1 or not a.archives:p.error('Extraction needs exactly one row and --archives')
    row=found[0]
    if row['status']!='available':p.error('Only the historical metrics were retained for this run')
    asset=next(r for r in rows(a.catalog/'weight_assets.csv') if r['asset']==row['asset'])
    path=a.archives/asset['asset']
    if path.stat().st_size!=int(asset['bytes']) or sha(path)!=asset['sha256']:raise ValueError('Archive size or SHA-256 mismatch')
    dist=next(r for r in rows(a.catalog/'checkpoint_distribution.csv') if r['original_sha256']==row['sha256'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path) as archive, tempfile.TemporaryFile(dir=a.output.parent) as tmp:
        with archive.open(row['member']) as member:shutil.copyfileobj(member,tmp)
        tmp.seek(0)
        if hashlib.file_digest(tmp,'sha256').hexdigest()!=dist['distributed_sha256']:raise ValueError('Member digest mismatch')
        tmp.seek(0)
        with a.output.open('xb') as dest:shutil.copyfileobj(tmp,dest)
    print(a.output,dist['distributed_sha256'])

if __name__=='__main__':main()


"""Successor-only evidence utilities; no old artifact is ever rewritten."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
WS=ROOT/'r20_6g_tsn'
OUT=WS/'artifacts/stage8b_vq_native'


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def write(path,data):
    if not path.resolve().is_relative_to(OUT.resolve()):raise ValueError('successor artifacts only')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')


def capture():
    target=OUT/'entry.json'
    if target.exists():return read(target)
    old=WS/'artifacts/stage8_vq_interface';review=read(old/'review.json')
    if not review['valid'] or not review['G1_G7'] or review['G8']:raise ValueError('unexpected predecessor')
    hashes=dict(read(old/'entry.json')['hashes'])
    hashes.update(review['input_hashes'])
    for name in ['entry.json','review.json']:
        path=old/name;hashes[path.relative_to(ROOT).as_posix()]=sha(path)
    mismatch=[p for p,h in hashes.items() if sha(ROOT/p)!=h]
    if mismatch:raise ValueError('protected predecessor changed '+repr(mismatch[:10]))
    value=dict(id='G8B-VQ-NATIVE-v1',hashes=hashes,protected_files=len(hashes),
        G8=False,authorization='one new policy architecture, two development seeds; no old PPO training/search',
        old_routes='VQ-augmented PPO baselines; historical stop locks retained')
    write(target,value);return value


if __name__=='__main__':
    r=capture();print(json.dumps({k:v for k,v in r.items() if k!='hashes'},ensure_ascii=False,indent=2))

import gzip
import json
import time
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import numpy as np

BASE=Path(__file__).resolve().parents[2];ROOT=BASE.parent
OUT=BASE/'artifacts/g8_rl_terminal_fair_v1'
PARENT=BASE/'artifacts/g8_rl_terminal_comparison_plan_v1'
PROTO=BASE/'docs/G8_RL_TERMINAL_FAIR_COMPARISON_V1_PROTOCOL.md'
REPORT=BASE/'docs/G8_RL_TERMINAL_FAIR_COMPARISON_FINDINGS_20261016.md'
PARENT_SHA='a3bd1eed9a1ff7c3e2df57c3fe348851714d08f9ba0f9915d81ec1f6c32366bf'
SEEDS=(42,43,44);ARMS=('noVQ','VQ');METHODS=('O','R')

def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def plain(value):
    if isinstance(value,F):return str(value)
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return plain(value.tolist())
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    return value
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as stream:json.dump(plain(value),stream,ensure_ascii=False,indent=2,allow_nan=False)
def store(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as stream:
            stream.write(json.dumps(plain(value),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8'))
def load(p):
    with gzip.open(p,'rt',encoding='utf-8') as stream:return json.load(stream)

class Budget:
    def __init__(self):
        self.started=time.monotonic();self.count=0;self.optimizer_counts={};self.analysis_started=False
    def elapsed(self):return time.monotonic()-self.started
    def check(self):
        if self.elapsed()>=7140:raise TimeoutError('registered 119-minute start cutoff reached')
    def begin(self,label,metadata):
        self.check()
        if self.count>=2700:raise RuntimeError('registered 2700 execution cap reached')
        self.count+=1
        write(OUT/'counter'/f'{self.count:04d}.json',dict(count=self.count,label=label,metadata=metadata,elapsed_seconds=self.elapsed()))
        return self.count
    def optimizer(self,kind):
        self.check();cap={'RL_actor':96,'RL_critic':96,'BC_actor':768}[kind]
        self.optimizer_counts[kind]=self.optimizer_counts.get(kind,0)+1
        assert self.optimizer_counts[kind]<=cap

def verify_parent():
    manifest=PARENT/'delivery_manifest.json';receipt=read(PARENT/'final_receipt.json')
    assert sha(manifest)==PARENT_SHA==receipt['manifest_sha256'] and receipt['passed']
    bindings=dict(read(manifest)['bindings']);assert len(bindings)==7563
    for name,digest in bindings.items():assert sha(ROOT/name)==digest,name
    return bindings

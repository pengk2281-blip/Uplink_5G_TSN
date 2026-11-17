from pathlib import Path
import hashlib
import json
from time import monotonic

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'r20_6g_tsn/artifacts/mainline_behavior_repair_real_equivalence_v1'
CONFIG=ROOT/'r20_6g_tsn/configs/mainline_behavior_repair_real_equivalence_v1.json'
PROTO=ROOT/'r20_6g_tsn/docs/MAINLINE_BEHAVIOR_REPAIR_REAL_EQUIVALENCE_V1_PROTOCOL.md'


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def verify(bindings,external):
    bad=[p for p,h in bindings.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    bad+=[p for p,h in external.items() if not Path(p).is_file() or sha(Path(p))!=h]
    if bad:raise AssertionError('Binding mismatch: '+repr(bad[:5]))


def write(name,value):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def phase(name):
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/'phase.json';tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(phase=name,since=monotonic())),encoding='utf-8');tmp.replace(p)


def deadline(end):
    if monotonic()>=end:raise TimeoutError('registered read-only phase deadline')


def array_hash(a):return hashlib.sha256(a.tobytes(order='C')).hexdigest()


def save(name,a):
    import numpy as np
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:np.save(f,a,allow_pickle=False)

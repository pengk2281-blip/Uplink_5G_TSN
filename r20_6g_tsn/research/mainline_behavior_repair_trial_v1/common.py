from pathlib import Path
from time import monotonic
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT/'r20_6g_tsn'
OUT = BASE/'artifacts/mainline_behavior_repair_trial_v1'
CONFIG = BASE/'configs/mainline_behavior_repair_trial_v1.json'
PROTO = BASE/'docs/MAINLINE_BEHAVIOR_REPAIR_TRIAL_V1_PROTOCOL.md'
OLD = BASE/'artifacts/stage8c4n'
BOUND = BASE/'artifacts/mainline_boundary_attribution_v1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def write(name, value):
    path = OUT/name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def phase(cell, name, counters):
    path = OUT/'phases'/f'{cell}.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    value = dict(cell=cell,phase=name,since=monotonic(),counts=counters)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def deadline(end):
    if monotonic() >= end:
        raise TimeoutError('registered phase deadline')


def cells(config):
    return [f'{v}_seed{s}_cp{cp}' for cp in config['checkpoints'] for v in config['variants'] for s in config['seeds']]


def save(name, arrays):
    path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)


def check_bindings(bindings):
    bad=[p for p,h in bindings.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    if bad:
        raise AssertionError('source binding changed: '+str(bad[:4]))

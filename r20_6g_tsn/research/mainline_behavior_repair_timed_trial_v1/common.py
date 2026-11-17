from pathlib import Path
import hashlib
import json
from time import monotonic

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'r20_6g_tsn'
PLAN=BASE/'configs/mainline_behavior_repair_timed_trial_v1.json'
PROTO=BASE/'docs/MAINLINE_BEHAVIOR_REPAIR_TIMED_TRIAL_V1_PROTOCOL.md'
DESIGN=BASE/'artifacts/mainline_behavior_repair_timed_design_v1'
RUN=BASE/'artifacts/mainline_behavior_repair_timed_trial_v1'


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def verify(bindings,external):
    bad=[p for p,h in bindings.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    bad+=[p for p,h in external.items() if not Path(p).is_file() or sha(Path(p))!=h]
    if bad:raise AssertionError('Changed frozen file: '+repr(bad[:5]))


def write_at(out,name,value):
    p=out/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def save_at(out,name,arrays):
    import numpy as np
    p=out/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:np.savez_compressed(f,**arrays)


def settings():return read(ROOT/read(PLAN)['frozen_trial_config'])


def cells():
    c=settings();return [f'{v}_seed{s}_cp{cp}' for cp in c['checkpoints'] for v in c['variants'] for s in c['seeds']]


def deadline(end):
    if monotonic()>=end:raise TimeoutError('frozen preflight deadline; no retry')


def freeze_design():
    if DESIGN.exists():raise FileExistsError('preflight already registered; preserve result')
    p=ROOT/read(PLAN)['parent_manifest'];parent=read(p);verify(parent['bindings'],parent['external'])
    files=[PLAN,PROTO,p,*sorted(Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
               external=parent['external'],parent_count=len(parent['bindings']),scientific_trial_started=False)
    write_at(DESIGN,'entry.json',entry);return entry

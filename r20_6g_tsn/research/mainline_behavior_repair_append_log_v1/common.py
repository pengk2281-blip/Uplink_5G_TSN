from pathlib import Path
import hashlib
import json
from time import monotonic

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'r20_6g_tsn'
CONFIG=BASE/'configs/mainline_behavior_repair_append_log_v1.json'
PROTO=BASE/'docs/MAINLINE_BEHAVIOR_REPAIR_APPEND_LOG_V1_PROTOCOL.md'
OUT=BASE/'artifacts/mainline_behavior_repair_append_log_v1'

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def verify(bindings,external):
    bad=[p for p,h in bindings.items() if sha(ROOT/p)!=h]
    bad+=[p for p,h in external.items() if sha(Path(p))!=h]
    if bad:raise AssertionError('frozen files changed: '+repr(bad[:5]))
def write(name,value):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def deadline(end):
    if monotonic()>=end:raise TimeoutError('registered interface budget, no retry')
def scientific():return read(ROOT/read(CONFIG)['original_trial_config'])
def enter():
    if OUT.exists():raise FileExistsError('one registered interface check; no overwrite')
    cfg=read(CONFIG);parent_path=ROOT/cfg['parent_manifest'];parent=read(parent_path)
    verify(parent['bindings'],parent['external'])
    files=[CONFIG,PROTO,parent_path,*sorted(Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        external=parent['external'],parent_count=len(parent['bindings']),research_execution=False)
    write('entry.json',entry);return cfg,entry

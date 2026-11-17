from pathlib import Path
import hashlib
import json
from time import monotonic

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'r20_6g_tsn/artifacts/mainline_behavior_repair_stream_v1'
CONFIG=ROOT/'r20_6g_tsn/configs/mainline_behavior_repair_stream_v1.json'
PROTO=ROOT/'r20_6g_tsn/docs/MAINLINE_BEHAVIOR_REPAIR_STREAM_V1_PROTOCOL.md'


def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def verify(bindings,external):
    bad=[p for p,h in bindings.items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    bad += [p for p,h in external.items() if not Path(p).is_file() or sha(Path(p))!=h]
    if bad:raise AssertionError('Changed binding: '+repr(bad[:5]))


def write(name,value):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def deadline(end):
    if monotonic()>=end:raise TimeoutError('implementation-check budget exhausted; stop')


def enter():
    config=read(CONFIG);p=ROOT/config['parent_manifest'];parent=read(p)
    verify(parent['bindings'],parent['external'])
    files=[CONFIG,PROTO,p,*sorted(Path(__file__).parent.glob('*.py'))]
    bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}}
    entry=dict(bindings=bindings,external=parent['external'],parent_count=len(parent['bindings']),
               research_data_allowed=False,solver_calls_allowed=0)
    write('entry.json',entry);return config,entry

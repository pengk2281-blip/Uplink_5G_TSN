from pathlib import Path
from ..mainline_behavior_repair_append_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,deadline

CONFIG=BASE/'configs/mainline_constraint_equivalence_audit_v1.json'
PROTO=BASE/'docs/MAINLINE_CONSTRAINT_EQUIVALENCE_AUDIT_V1_PROTOCOL.md'
OUT=BASE/'artifacts/mainline_constraint_equivalence_audit_v1'


def write(name,value):return write_at(OUT,name,value)


def enter():
    if OUT.exists():raise FileExistsError('one static audit; no overwrite or retry')
    cfg=read(CONFIG);parent_path=ROOT/cfg['parent_manifest'];parent=read(parent_path)
    verify(parent['bindings'],parent['external'])
    local=Path(cfg['scipy_source']);external=dict(parent['external'])
    if str(local) in external:assert sha(local)==external[str(local)]
    else:external[str(local)]=sha(local)
    files=[CONFIG,PROTO,parent_path,*sorted(Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
        external=external,parent_count=len(parent['bindings']),research_execution=False)
    write('entry.json',entry);return cfg,entry

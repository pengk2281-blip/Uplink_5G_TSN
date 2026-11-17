from pathlib import Path
from ..mainline_behavior_repair_timed_trial_v1.common import ROOT, BASE, read, sha, verify, write_at, save_at, deadline
from ..mainline_constraint_representation_adapter_v1.common import settings, cells

PLAN=BASE/'configs/mainline_constraint_representation_trial_v1.json'
PROTO=BASE/'docs/MAINLINE_CONSTRAINT_REPRESENTATION_TRIAL_V1_PROTOCOL.md'
PREP=BASE/'artifacts/mainline_constraint_representation_trial_preflight_v1'
RUN=BASE/'artifacts/mainline_constraint_representation_trial_v1'
ADAPTER=BASE/'artifacts/mainline_constraint_representation_adapter_v1'


def freeze():
    if PREP.exists():raise FileExistsError('one entrance preflight; no overwrite/retry')
    cfg=read(PLAN);p=ROOT/cfg['parent_manifest'];parent=read(p);verify(parent['bindings'],parent['external'])
    files=[PLAN,PROTO,p,*sorted(Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
               external=parent['external'],parent_count=len(parent['bindings']))
    write_at(PREP,'entry.json',entry);return cfg,entry

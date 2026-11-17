from pathlib import Path
from ..mainline_behavior_repair_timed_trial_v1.common import ROOT, BASE, read, sha, verify, write_at, save_at, deadline
from ..mainline_constraint_representation_adapter_v1.common import settings, cells

PLAN=BASE/'configs/mainline_binding_guard_repair_v1_1.json'
PROTO=BASE/'docs/MAINLINE_BINDING_GUARD_REPAIR_V1_1_PROTOCOL.md'
PREP=BASE/'artifacts/mainline_binding_guard_repair_preflight_v1_1'
RUN=BASE/'artifacts/mainline_binding_guard_repair_trial_v1_1'


def freeze():
    if PREP.exists():raise FileExistsError('one preflight registration; no overwrite')
    cfg=read(PLAN);p=ROOT/cfg['parent_manifest'];m=read(p);verify(m['bindings'],m['external'])
    files=[PLAN,PROTO,p,*sorted(Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
               external=m['external'],parent_count=len(m['bindings']),stage='SYNTHETIC_PREFLIGHT_ONLY')
    write_at(PREP,'entry.json',entry);return cfg,entry


def seal(out,entry):
    files=sorted(p for p in out.rglob('*') if p.is_file())
    write_at(out,'delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
                                              external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))

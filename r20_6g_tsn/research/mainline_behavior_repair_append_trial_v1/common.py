from pathlib import Path
from ..mainline_behavior_repair_timed_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,deadline

PLAN=BASE/'configs/mainline_behavior_repair_append_trial_v1.json'
PROTO=BASE/'docs/MAINLINE_BEHAVIOR_REPAIR_APPEND_TRIAL_V1_PROTOCOL.md'
DESIGN=BASE/'artifacts/mainline_behavior_repair_append_trial_design_v1'
RUN=BASE/'artifacts/mainline_behavior_repair_append_trial_v1'


def settings():return read(ROOT/read(PLAN)['frozen_trial_config'])


def cells():
    c=settings()
    return [f'{v}_seed{s}_cp{cp}' for cp in c['checkpoints'] for v in c['variants'] for s in c['seeds']]


def freeze_design():
    if DESIGN.exists():raise FileExistsError('one preflight; no overwrite or retry')
    cfg=read(PLAN);parent_path=ROOT/cfg['parent_manifest'];parent=read(parent_path)
    verify(parent['bindings'],parent['external'])
    files=[PLAN,PROTO,parent_path,*sorted(Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
               external=parent['external'],parent_count=len(parent['bindings']),research_execution=False)
    write_at(DESIGN,'entry.json',entry)
    return entry

from pathlib import Path
from ..mainline_behavior_repair_timed_trial_v1.common import ROOT, BASE, read, sha, verify, write_at, save_at, deadline

PLAN = BASE/'configs/mainline_constraint_representation_adapter_v1.json'
PROTO = BASE/'docs/MAINLINE_CONSTRAINT_REPRESENTATION_ADAPTER_V1_PROTOCOL.md'
OUT = BASE/'artifacts/mainline_constraint_representation_adapter_v1'
RUN = BASE/'artifacts/mainline_constraint_representation_trial_v1'


def settings(): return read(ROOT/read(PLAN)['frozen_trial_config'])


def cells():
    c = settings()
    return [f'{v}_seed{s}_cp{cp}' for cp in c['checkpoints'] for v in c['variants'] for s in c['seeds']]


def enter():
    if OUT.exists(): raise FileExistsError('one preflight registration; no overwrite or retry')
    cfg = read(PLAN); path = ROOT/cfg['parent_manifest']; parent = read(path)
    verify(parent['bindings'], parent['external'])
    files = [PLAN, PROTO, path, *sorted(Path(__file__).parent.glob('*.py'))]
    entry = dict(bindings={**parent['bindings'], **{p.relative_to(ROOT).as_posix(): sha(p) for p in files}},
                 external=parent['external'], parent_count=len(parent['bindings']), stage='SYNTHETIC_PREFLIGHT_ONLY')
    write_at(OUT, 'entry.json', entry)
    return cfg, entry

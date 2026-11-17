from pathlib import Path
from ..mainline_behavior_repair_timed_trial_v1.common import ROOT, BASE, read, sha, verify, write_at, deadline

CONFIG = BASE/'configs/mainline_constraint_representation_design_v1.json'
PROTO = BASE/'docs/MAINLINE_CONSTRAINT_REPRESENTATION_DESIGN_V1_PROTOCOL.md'
OUT = BASE/'artifacts/mainline_constraint_representation_design_v1'


def write(name, value):
    return write_at(OUT, name, value)


def enter():
    if OUT.exists():
        raise FileExistsError('single design registration; no overwrite or retry')
    cfg = read(CONFIG)
    parent_path = ROOT/cfg['parent_manifest']
    parent = read(parent_path)
    verify(parent['bindings'], parent['external'])
    files = [CONFIG, PROTO, parent_path, *sorted(Path(__file__).parent.glob('*.py'))]
    entry = dict(bindings={**parent['bindings'], **{p.relative_to(ROOT).as_posix(): sha(p) for p in files}},
                 external=parent['external'], parent_count=len(parent['bindings']),
                 stage='DESIGN_ONLY', research_execution=False)
    write('entry.json', entry)
    return cfg, entry


def reference_binding(cfg, entry):
    return dict(cell=cfg['reference_cell'], baseline=entry['bindings'][cfg['reference_baseline_binding']],
                inputs=entry['bindings'][cfg['reference_input_binding']],
                proxy_source=entry['bindings'][cfg['proxy_source']], states=7680, parameters=2305)

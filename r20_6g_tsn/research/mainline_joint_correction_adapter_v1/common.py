import os
from pathlib import Path
from . import __file__ as package_file
from ..mainline_full_coverage_trial_v1.common import ROOT, BASE, read, sha, verify, write_at, save_at, seal, deadline, manifest
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set

OUT=BASE/'artifacts/mainline_joint_correction_adapter_v1'
PLAN=BASE/'configs/mainline_joint_correction_adapter_v1.json'
PROTO=BASE/'docs/MAINLINE_JOINT_CORRECTION_ADAPTER_V1_PROTOCOL.md'
PROXY='r20_6g_tsn/research/mainline_behavior_repair_trial_v1/constructor.py'


def settings():
    return read(ROOT/read(PLAN)['scientific_settings'])


def limits(end):
    c=read(PLAN);deadline(end)
    if working_set(os.getpid())>c['worker_memory_bytes']:raise MemoryError('joint adapter memory cap')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>c['output_bytes']:raise MemoryError('joint adapter output cap')


def freeze():
    if OUT.exists():raise FileExistsError('one joint adapter registration; no overwrite/retry')
    c=read(PLAN);parent=ROOT/c['parent']/'delivery_manifest.json';m=read(parent);verify(m['bindings'],m['external'])
    assert read(parent.parent/'decision.json')['status']=='FROZEN_CORRECTION_PROBE_RISK_AUDIT_PASSED'
    files=[PLAN,PROTO,parent,*sorted(Path(package_file).parent.glob('*.py'))]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
           stage='SYNTHETIC_JOINT_CORRECTION_PREFLIGHT',authorization=c['authorization'],research_registered=False,
           scientific_settings=settings(),old_trials_resumed=False)
    write_at(OUT,'entry.json',e);return c,e

import os
from pathlib import Path
from time import monotonic
from ..mainline_zero_guard_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,seal,manifest
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set
OUT=BASE/'artifacts/mainline_exp_reuse_preflight_v1_1'
PLAN=BASE/'configs/mainline_exp_reuse_preflight_v1_1.json'
PROTO=BASE/'docs/MAINLINE_EXP_REUSE_PREFLIGHT_V1_1_PROTOCOL.md'

def freeze():
    if OUT.exists():raise FileExistsError('one prospective synthetic trial, no retry')
    cfg=read(PLAN);p=ROOT/cfg['parent'];m=read(p);verify(m['bindings'],m['external'])
    files=[p,PLAN,PROTO,*sorted(Path(__file__).parent.glob('*.py')),BASE/'research/mainline_exp_reuse_bootstrap_v1_1.py']
    e=dict(bindings={**m['bindings'],**{v.relative_to(ROOT).as_posix():sha(v) for v in files}},external=m['external'],
        stage='SYNTHETIC_NUMERIC_PREFLIGHT_ONLY',authorization='2026-10-11 用户：继续推进打通整体可靠纠错的工作',
        research_checkpoint_reads=0,research_solver_calls=0,old_trials_resumed=False)
    write_at(OUT,'entry.json',e);return cfg,e

def limits(end):
    c=read(PLAN)
    if monotonic()>=end:raise TimeoutError('fixed synthetic time budget')
    if working_set(os.getpid())>c['memory_bytes']:raise MemoryError('synthetic RSS cap')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>c['output_bytes']:raise MemoryError('synthetic output cap')

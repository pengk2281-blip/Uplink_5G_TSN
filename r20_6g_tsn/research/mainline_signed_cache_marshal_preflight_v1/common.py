import os
from pathlib import Path
from ..mainline_zero_guard_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,seal,manifest
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set

OUT=BASE/'artifacts/mainline_signed_cache_marshal_preflight_v1'
PLAN=BASE/'configs/mainline_signed_cache_marshal_preflight_v1.json'
PROTO=BASE/'docs/MAINLINE_SIGNED_CACHE_MARSHAL_PREFLIGHT_V1_PROTOCOL.md'

def freeze():
    if OUT.exists():raise FileExistsError('one prospective registration, no retry')
    cfg=read(PLAN);p=ROOT/cfg['parent'];m=read(p);verify(m['bindings'],m['external'])
    if read(BASE/'artifacts/mainline_exp_reuse_cost_audit_v1/decision.json')['status']!='READ_ONLY_POST_EXP_REUSE_COST_AUDIT_PASSED':
        raise PermissionError('reviewed cost and stop parent required')
    files=[p,PLAN,PROTO,*sorted(Path(__file__).parent.glob('*.py'))]
    e=dict(bindings={**m['bindings'],**{v.relative_to(ROOT).as_posix():sha(v) for v in files}},external=m['external'],
        authorization='2026-10-11 用户：继续推进打通整体可靠纠错的工作',
        stage='SYNTHETIC_FULL_CACHE_SERIALIZATION_ONLY',research_checkpoint_reads=0,
        research_solves=0,old_trials_resumed=False,new_compiler_attempts=0)
    write_at(OUT,'entry.json',e);return cfg,e

def limits(end):
    from time import monotonic
    cfg=read(PLAN)
    if monotonic()>=end:raise TimeoutError('prospective stage cap')
    if working_set(os.getpid())>cfg['memory_bytes']:raise MemoryError('RSS cap')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>cfg['output_bytes']:raise MemoryError('output cap')

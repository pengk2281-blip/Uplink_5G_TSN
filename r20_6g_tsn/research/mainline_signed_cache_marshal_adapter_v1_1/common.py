from pathlib import Path
from ..mainline_zero_guard_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,settings,cells,deadline,manifest,PROXY_PATH

OUT=BASE/'artifacts/mainline_signed_cache_marshal_adapter_v1_1'
PLAN=BASE/'configs/mainline_signed_cache_marshal_adapter_v1_1.json'
PROTO=BASE/'docs/MAINLINE_SIGNED_CACHE_MARSHAL_ADAPTER_V1_1_PROTOCOL.md'
MARSHAL=BASE/'artifacts/mainline_marshal_abi_guard_preflight_v1_1'
BACKEND=BASE/'artifacts/mainline_zero_guard_adapter_v1'


def freeze():
    if OUT.exists():raise FileExistsError('one prospective synthetic registration; no overwrite/retry')
    cfg=read(PLAN);bindings={};external={};parents=[]
    for name in cfg['parents']:
        p=ROOT/name;m=read(p);verify(m['bindings'],m['external'])
        for dst,src in ((bindings,m['bindings']),(external,m['external'])):
            for key,value in src.items():
                if key in dst and dst[key]!=value:raise ValueError('parent binding conflict: '+key)
                dst[key]=value
        parents.append(p)
    cost=read(BASE/'artifacts/mainline_signed_cache_marshal_preflight_v1/decision.json')
    if not cost['constructor_integration_preflight_allowed']:raise PermissionError('new cache cost preflight required')
    closed=read(BASE/'artifacts/mainline_exp_reuse_plan_review_v1/decision.json')
    if not closed['full_source_and_numeric_review_closed']:raise PermissionError('complete old forensic closure required')
    d=read(BASE/'artifacts/mainline_exp_reuse_preflight_v1_1/decision.json')
    if d['status']!='EXP_REUSE_SYNTHETIC_PREFLIGHT_PASSED' or not d['constructor_integration_preflight_allowed']:
        raise PermissionError('reviewed exact exp and cost parent required')
    d=read(MARSHAL/'decision.json')
    if d['status']!='MARSHAL_CAPACITY_SYNTHETIC_PREFLIGHT_PASSED' or not d['constructor_integration_preflight_allowed']:
        raise PermissionError('reviewed byte/ABI/cost parent required')
    if read(BACKEND/'decision.json')['status']!='ZERO_GUARD_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED':
        raise PermissionError('reviewed guarded backend adapter required')
    files=[PLAN,PROTO,*parents,*sorted(Path(__file__).parent.glob('*.py')),BASE/'research/mainline_signed_cache_marshal_adapter_bootstrap_v1_1.py']
    bindings.update({p.relative_to(ROOT).as_posix():sha(p) for p in files})
    entry=dict(bindings=bindings,external=external,stage='SYNTHETIC_PREFLIGHT_ONLY',scientific_settings=settings(),
        authorization='2026-10-11 用户：继续修复传递链',research_registered=False,old_trials_resumed=False,
        inherited_checks_explicit=True,compiler_attempts=0)
    write_at(OUT,'entry.json',entry);return cfg,entry


def limits(end):
    import os
    from ..mainline_behavior_repair_trial_v1.resource_guard import working_set
    cfg=read(PLAN);deadline(end)
    if working_set(os.getpid())>cfg['worker_memory_bytes']:raise MemoryError('synthetic adapter memory cap')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>cfg['preflight_output_bytes']:
        raise MemoryError('synthetic adapter output cap')

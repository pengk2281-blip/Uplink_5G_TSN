from pathlib import Path
from ..mainline_zero_guard_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,deadline,seal,manifest,settings,cells
ADAPTER=BASE/'artifacts/mainline_signed_cache_marshal_adapter_v1_1'
PREP=BASE/'artifacts/mainline_signed_cache_marshal_trial_entrance_v1'
RUN=BASE/'artifacts/mainline_signed_cache_marshal_trial_v1'
PLAN=BASE/'configs/mainline_signed_cache_marshal_trial_v1.json'
PROTO=BASE/'docs/MAINLINE_SIGNED_CACHE_MARSHAL_TRIAL_V1_PROTOCOL.md'
ENTRANCE='SIGNED_CACHE_MARSHAL_FINITE_ENTRANCE_PASSED'
PARENT_STATUS='SIGNED_CACHE_MARSHAL_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED'

def configuration():
    c=read(PLAN);s=settings()
    for key in ('solver_seconds','cell_seconds','execution_seconds_including_preparation','review_seconds','worker_memory_bytes','output_bytes',
        'max_parameter_evaluations','max_jacobian_evaluations','maxiter','ftol','scientific_attempts','automatic_retries'):
        if c[key]!=s[key]:raise ValueError('original budget changed: '+key)
    if c['expected_cells']!=18 or c['states']!=7680 or c['parameters']!=2305:raise ValueError('original scope changed')
    if c['variants']!=s['variants'] or c['seeds']!=s['seeds'] or c['checkpoints']!=s['checkpoints']:
        raise ValueError('original methods/seeds/checkpoints changed')
    return c

def freeze():
    if PREP.exists() or RUN.exists():raise FileExistsError('one new registration; no retry/overwrite/resume')
    configuration();p=ADAPTER/'delivery_manifest.json';m=read(p);verify(m['bindings'],m['external'])
    if read(ADAPTER/'decision.json')['status']!=PARENT_STATUS:raise PermissionError('reviewed integration preflight required')
    if not read(ADAPTER/'decision.json')['finite_original18_trial_registration_allowed']:raise PermissionError('new compute preflight required')
    files=[PLAN,PROTO,p,BASE/'research/mainline_signed_cache_marshal_trial_bootstrap_v1.py',*sorted(Path(__file__).parent.glob('*.py')),
        BASE/'research/mainline_zero_guard_trial_v1/telemetry.py']
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        stage='SYNTHETIC_PREFLIGHT_ONLY',scientific_settings=settings())
    write_at(PREP,'entry.json',e);return e

def entry():
    from . import bridge
    e=read(RUN/'entry.json');configuration();bridge.admission(RUN,cells()[0],e,False)
    if e['entrance_preflight_hash']!=sha(PREP/'delivery_manifest.json'):raise ValueError('entrance changed')
    if read(PREP/'decision.json')['status']!=ENTRANCE:raise PermissionError('entrance not passed')
    return e

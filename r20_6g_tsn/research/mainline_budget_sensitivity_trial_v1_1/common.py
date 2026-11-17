from pathlib import Path
from ..mainline_zero_guard_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,deadline,seal,manifest,cells
ADAPTER=BASE/'artifacts/mainline_signed_cache_marshal_adapter_v1_1'
PARENT=BASE/'artifacts/mainline_signed_cache_marshal_cost_audit_v1'
PREP=BASE/'artifacts/mainline_budget_sensitivity_entrance_v1_1'
RUN=BASE/'artifacts/mainline_budget_sensitivity_trial_v1_1'
PLAN=BASE/'configs/mainline_budget_sensitivity_trial_v1_1.json'
SCIENTIFIC=BASE/'configs/mainline_budget_sensitivity_scientific_v1.json'
ORIGINAL=BASE/'configs/mainline_behavior_repair_trial_v1.json'
PROTO=BASE/'docs/MAINLINE_BUDGET_SENSITIVITY_TRIAL_V1_1_PROTOCOL.md'
ENTRANCE='BUDGET_SENSITIVITY_ENTRANCE_PASSED'
PARENT_STATUS='SIGNED_CACHE_MARSHAL_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED'

def settings():return read(SCIENTIFIC)

def configuration():
    c=read(PLAN);s=settings();old=read(ORIGINAL)
    differences={k for k in set(old)|set(s) if old.get(k)!=s.get(k)}
    assert differences=={'solver_seconds','stop_on_integrity_resource_or_timeout'}
    assert s['solver_seconds']==180 and s['stop_on_integrity_resource_or_timeout'] is False
    for key in ('solver_seconds','cell_seconds','execution_seconds_including_preparation','review_seconds','worker_memory_bytes','output_bytes',
        'max_parameter_evaluations','max_jacobian_evaluations','maxiter','ftol','scientific_attempts','automatic_retries','variants','seeds','checkpoints'):
        assert c[key]==s[key],key
    assert c['expected_cells']==18 and c['states']==7680 and c['parameters']==2305
    assert c['diagnostic_cutoff_seconds']==120 and c['continue_isolated_timeouts'] and c['resource_integrity_errors_abort_batch']
    return c

def freeze():
    if PREP.exists() or RUN.exists():raise FileExistsError('one prospective attempt; no resume/overwrite/retry')
    configuration();p=PARENT/'delivery_manifest.json';m=read(p);verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['status']=='READ_ONLY_POST_CACHE_MARSHAL_COST_AUDIT_PASSED'
    assert read(ADAPTER/'decision.json')['status']==PARENT_STATUS
    closure=BASE/'artifacts/mainline_budget_sensitivity_setup_closure_v1/delivery_manifest.json'
    cm=read(closure);verify(cm['bindings'],cm['external']);m['bindings'].update(cm['bindings'])
    files=[closure,PLAN,SCIENTIFIC,PROTO,p,BASE/'research/mainline_budget_sensitivity_bootstrap_v1_1.py',*sorted(Path(__file__).parent.glob('*.py'))]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        stage='SYNTHETIC_PREFLIGHT_ONLY',scientific_settings=settings(),authorization='2026-10-11 用户：按你的建议进行下一轮')
    write_at(PREP,'entry.json',e);return e

def entry():
    from . import bridge
    e=read(RUN/'entry.json');configuration();bridge.admission(RUN,cells()[0],e,False)
    return e

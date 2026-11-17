from pathlib import Path
from ..mainline_zero_guard_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,deadline,seal,manifest,cells
ADAPTER=BASE/'artifacts/mainline_signed_cache_marshal_adapter_v1_1'
PARENT=BASE/'artifacts/mainline_budget_boundary_audit_v1_1'
PREP=BASE/'artifacts/mainline_full_coverage_entrance_v1'
RUN=BASE/'artifacts/mainline_full_coverage_trial_v1'
PLAN=BASE/'configs/mainline_full_coverage_trial_v1.json'
SCIENTIFIC=BASE/'configs/mainline_full_coverage_scientific_v1.json'
ORIGINAL=BASE/'configs/mainline_behavior_repair_trial_v1.json'
PROTO=BASE/'docs/MAINLINE_FULL_COVERAGE_TRIAL_V1_PROTOCOL.md'
ENTRANCE='FULL_COVERAGE_DIAGNOSTIC_ENTRANCE_PASSED'
PARENT_STATUS='SIGNED_CACHE_MARSHAL_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED'

def settings():return read(SCIENTIFIC)

def configuration():
    c=read(PLAN);s=settings();old=read(ORIGINAL)
    differences={k for k in set(old)|set(s) if old.get(k)!=s.get(k)}
    assert differences=={'solver_seconds','stop_on_integrity_resource_or_timeout','execution_seconds_including_preparation','output_bytes'}
    assert s['solver_seconds']==180 and s['cell_seconds']==300 and s['execution_seconds_including_preparation']==7200
    assert s['output_bytes']==536870912 and s['worker_memory_bytes']==2147483648 and s['review_seconds']==5400
    assert (s['maxiter'],s['max_parameter_evaluations'],s['max_jacobian_evaluations'])==(20,64,24)
    assert s['stop_on_integrity_resource_or_timeout'] is False
    for k in ('solver_seconds','cell_seconds','execution_seconds_including_preparation','review_seconds','worker_memory_bytes','output_bytes',
        'max_parameter_evaluations','max_jacobian_evaluations','maxiter','ftol','scientific_attempts','automatic_retries','variants','seeds','checkpoints'):
        assert c[k]==s[k],k
    assert c['expected_cells']==18 and c['states']==7680 and c['parameters']==2305
    assert c['continue_parameter_and_J_limits'] and c['continue_isolated_timeouts']
    return c

def freeze():
    if PREP.exists() or RUN.exists():raise FileExistsError('one prospective coverage trial; no overwrite/resume/retry')
    configuration();p=PARENT/'delivery_manifest.json';m=read(p);verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['status']=='READ_ONLY_BUDGET_BOUNDARY_AUDIT_PASSED'
    assert read(ADAPTER/'decision.json')['status']==PARENT_STATUS
    files=[PLAN,SCIENTIFIC,PROTO,p,BASE/'research/mainline_full_coverage_bootstrap_v1.py',*sorted(Path(__file__).parent.glob('*.py'))]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        stage='SYNTHETIC_PREFLIGHT_ONLY',scientific_settings=settings(),
        authorization='2026-10-11 用户：按建议来做完整覆盖诊断，这次必须测完全部边界')
    write_at(PREP,'entry.json',e);return e

def entry():
    from . import bridge
    e=read(RUN/'entry.json');configuration();bridge.admission(RUN,cells()[0],e,False);return e

from pathlib import Path
from ..mainline_safe_witness_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,deadline,settings

PARENT=BASE/'artifacts/mainline_radius_compatibility_design_v1'
OUT=BASE/'artifacts/mainline_radius_compatibility_trial_v1_1'
PREP=BASE/'artifacts/mainline_radius_compatibility_controls_v1_1'
CONTROL=BASE/'artifacts/mainline_radius_compatibility_control_v1_1'
OLD_RUN=BASE/'artifacts/mainline_safe_witness_trial_v1'
PROTO=BASE/'docs/MAINLINE_RADIUS_COMPATIBILITY_TRIAL_V1_1_PROTOCOL.md'
CELLS=['B4_seed7_cp3','B5_seed42_cp3','B5_seed7_cp3']

def registration():
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['numeric_executed'] is False
    failure=BASE/'artifacts/mainline_radius_compatibility_trial_v1'
    fm=read(failure/'delivery_manifest.json');verify(fm['bindings'],fm['external'])
    stop=read(failure/'supervision/B4_seed7_cp3.json')
    assert stop['stop_reason']=='STATUS_INTEGRITY_ERROR' and stop['owned_process_exited']
    assert stop['last_phase']['counts']['parameter_evaluations']==stop['last_phase']['counts']['jacobian_evaluations']==0
    assert not (failure/'basis').exists() and not (failure/'diagnostic_arrays').exists()
    files=[PROTO,PARENT/'delivery_manifest.json',failure/'delivery_manifest.json',*sorted(Path(__file__).parent.glob('*.py'))]
    m=dict(bindings={**m['bindings'],**fm['bindings']},external={**m['external'],**fm['external']})
    return dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        cells=CELLS,scientific_settings=settings(),original_acceptance_changed=False,training_permission=False,
        automatic_retries=0,direct_user_authorization='用户在已交付三点扩大位移范围诊断设计后回复：继续',
        original_actual_certificate_retained=True)

def entry():
    e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    assert e['scientific_settings']==settings() and e['cells']==CELLS
    assert sha(PREP/'delivery_manifest.json')==e['preflight_hash']
    assert read(PREP/'decision.json')['passed']
    return e

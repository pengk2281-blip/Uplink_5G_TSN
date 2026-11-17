from pathlib import Path
from ..mainline_safe_witness_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,deadline,settings
PARENT=BASE/'artifacts/mainline_current_origin_interpretation_v1'
MINIMUM=BASE/'artifacts/mainline_minimum_displacement_trial_v1'
OUT=BASE/'artifacts/mainline_continuous_correction_trial_v1'
PREP=BASE/'artifacts/mainline_continuous_correction_controls_v1'
CONTROL=BASE/'artifacts/mainline_continuous_correction_control_v1'
PROTO=BASE/'docs/MAINLINE_CONTINUOUS_CORRECTION_TRIAL_V1_PROTOCOL.md'
CELLS=['B4_seed7_cp3','B5_seed42_cp3','B5_seed7_cp3']
MAX_STEPS=16

def registration():
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['coverage']==3
    files=[PROTO,PARENT/'delivery_manifest.json',*sorted(Path(__file__).parent.glob('*.py'))]
    return dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        cells=CELLS,scientific_settings=settings(),max_steps=MAX_STEPS,shared_iterations_per_chain=200,
        stage='CONTINUOUS_PROGRESS_PREFLIGHT',training_permission=False,original_acceptance_changed=False,
        direct_user_authorization='用户：分析如何继续修复打通连续安全纠错的功能并执行')

def entry():
    e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    assert e['scientific_settings']==settings() and e['cells']==CELLS and e['max_steps']==MAX_STEPS
    assert sha(PREP/'delivery_manifest.json')==e['preflight_hash'] and read(PREP/'decision.json')['passed']
    return e

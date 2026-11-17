from pathlib import Path
from ..mainline_safe_witness_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,deadline,settings

PARENT=BASE/'artifacts/mainline_radius_compatibility_trial_v1_1'
OUT=BASE/'artifacts/mainline_minimum_displacement_trial_v1'
PREP=BASE/'artifacts/mainline_minimum_displacement_controls_v1'
CONTROL=BASE/'artifacts/mainline_minimum_displacement_control_v1'
OLD_RUN=BASE/'artifacts/mainline_safe_witness_trial_v1'
PROTO=BASE/'docs/MAINLINE_MINIMUM_DISPLACEMENT_TRIAL_V1_PROTOCOL.md'
CELLS=['B4_seed7_cp3','B5_seed42_cp3','B5_seed7_cp3']

def registration():
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['expanded_other_safe_witnesses']==3 and read(PARENT/'review.json')['passed']
    interpretation=BASE/'artifacts/mainline_radius_compatibility_interpretation_v1/delivery_manifest.json'
    fm=read(interpretation);verify(fm['bindings'],fm['external'])
    files=[PROTO,PARENT/'delivery_manifest.json',interpretation,*sorted(Path(__file__).parent.glob('*.py'))]
    m=dict(bindings={**m['bindings'],**fm['bindings']},external={**m['external'],**fm['external']})
    return dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        cells=CELLS,scientific_settings=settings(),original_acceptance_changed=False,training_permission=False,
        automatic_retries=0,direct_user_authorization='用户在已交付三点诊断及优先研究最小安全位移建议后回复：继续',
        original_actual_certificate_retained=True)

def entry():
    e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    assert e['scientific_settings']==settings() and e['cells']==CELLS
    assert sha(PREP/'delivery_manifest.json')==e['preflight_hash']
    assert read(PREP/'decision.json')['passed']
    return e

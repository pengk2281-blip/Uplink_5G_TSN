from pathlib import Path
from ..mainline_safe_witness_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,deadline,settings

PARENT=BASE/'artifacts/mainline_current_origin_chain_v1_1'
FAILED=BASE/'artifacts/mainline_current_origin_chain_v1'
MINIMUM=BASE/'artifacts/mainline_minimum_displacement_trial_v1'
WIDE=BASE/'artifacts/mainline_radius_compatibility_trial_v1_1'
OUT=BASE/'artifacts/mainline_current_origin_chain_v1_2'
PREP=BASE/'artifacts/mainline_current_origin_controls_v1_2'
CONTROL=BASE/'artifacts/mainline_current_origin_control_v1_2'
PROTO=BASE/'docs/MAINLINE_CURRENT_ORIGIN_CHAIN_V1_2_PROTOCOL.md'
CELLS=['B4_seed7_cp3','B5_seed42_cp3','B5_seed7_cp3']
SEGMENTS=16

def registration():
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(PARENT/'failure.json')['stage']=='execute'
    assert read(PARENT/'supervision/B4_seed7_cp3.json')['stop_reason']=='STATUS_INTEGRITY_ERROR'
    assert read(PARENT/'supervision/B4_seed7_cp3.json')['exit_code']==0
    files=[PROTO,PARENT/'delivery_manifest.json',*sorted(Path(__file__).parent.glob('*.py'))]
    return dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        cells=CELLS,scientific_settings=settings(),stage='ORIGIN_BINDING_PREFLIGHT',training_permission=False,
        live_publication_permission=False,original_acceptance_changed=False,automatic_retries=0,
        direct_user_authorization='用户：继续排查修复（连续更新比较基准及有限步影子诊断）')

def entry():
    e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    assert e['scientific_settings']==settings() and e['cells']==CELLS and e['segments']==16
    assert sha(PREP/'delivery_manifest.json')==e['preflight_hash'] and read(PREP/'decision.json')['passed']
    return e

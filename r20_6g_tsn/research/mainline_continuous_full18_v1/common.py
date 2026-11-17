"""Prospective full coverage using the sealed current-issued public API."""
from pathlib import Path
from ..mainline_continuous_correction_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,deadline,settings,MAX_STEPS
from ..mainline_full_coverage_trial_v1.common import cells
PARENT=BASE/'artifacts/mainline_continuous_correction_close_v1'
OUT=BASE/'artifacts/mainline_continuous_full18_v1'
PREP=BASE/'artifacts/mainline_continuous_full18_controls_v1'
CONTROL=BASE/'artifacts/mainline_continuous_full18_control_v1'
PROTO=BASE/'docs/MAINLINE_CONTINUOUS_FULL18_V1_PROTOCOL.md'
CELLS=cells()

def registration():
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['status']=='CONTINUOUS_SAFE_CORRECTION_FEATURE_DIAGNOSTIC_CLOSED'
    files=[PROTO,PARENT/'delivery_manifest.json',*sorted(Path(__file__).parent.glob('*.py'))]
    return dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        cells=CELLS,scientific_settings=settings(),max_steps=MAX_STEPS,shared_iterations_per_chain=200,
        target_search='one original-position derivative scan, deterministic minimum score then global index',
        new_full18_attempt=True,old12_spliced=False,synthetic_only=True,training_permission=False,
        original_single_step_acceptance_changed=False,direct_user_authorization='用户：继续推进连续安全纠错；按已交付下一步执行全18验证')

def entry():
    e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    assert e['scientific_settings']==settings() and e['cells']==CELLS and e['max_steps']==MAX_STEPS
    assert sha(PREP/'delivery_manifest.json')==e['preflight_hash'] and read(PREP/'decision.json')['passed']
    return e

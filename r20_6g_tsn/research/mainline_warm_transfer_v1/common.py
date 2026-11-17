from pathlib import Path
from ..mainline_batch_warm_seed_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,deadline,settings,MAX_STEPS
OUT=BASE/'artifacts/mainline_warm_transfer_v1'
PREP=BASE/'artifacts/mainline_warm_transfer_controls_v1'
CONTROL=BASE/'artifacts/mainline_warm_transfer_control_v1'
PARENT=BASE/'artifacts/mainline_batch_warm_seed_close_v1'
PROTO=BASE/'docs/MAINLINE_WARM_TRANSFER_V1_PROTOCOL.md'
CELLS=['B4_seed7_cp3','B6_seed19_cp3']
EPOCHS=(0,1,2)

def registration():
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['new_B5_two_batch_success']
    files=[PROTO,PARENT/'delivery_manifest.json',*sorted(Path(__file__).parent.glob('*.py'))]
    return dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        cells=CELLS,epochs=list(EPOCHS),shared_iterations_per_window=200,max_steps_per_window=16,
        inherited_window_preflight_checks=28,inherited_warm_seed_checks=12,historical_replay_only=True,
        training_permission=False,automatic_retries=0,G8_original=False,G8_claims_closure=True)

def entry():
    e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    assert e['cells']==CELLS and e['epochs']==list(EPOCHS) and e['shared_iterations_per_window']==200
    assert sha(PREP/'delivery_manifest.json')==e['preflight_hash'] and read(PREP/'decision.json')['passed']
    return e

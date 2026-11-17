from pathlib import Path
from ..mainline_continuous_full18_v1_1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,deadline,settings
PARENT=BASE/'artifacts/mainline_continuous_full18_close_v1_1'
OUT=BASE/'artifacts/mainline_batch_window_v1'
PREP=BASE/'artifacts/mainline_batch_window_controls_v1'
CONTROL=BASE/'artifacts/mainline_batch_window_control_v1'
PROTO=BASE/'docs/MAINLINE_BATCH_WINDOW_V1_PROTOCOL.md'
CELLS=['B4_seed42_cp3','B5_seed19_cp3','B6_seed42_cp3']
MAX_STEPS=16

def registration():
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    files=[PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))]
    return dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        cells=CELLS,batches_per_window=2,shared_iterations_per_window=200,max_steps_per_window=MAX_STEPS,
        historical_replay_only=True,new_trajectory_collection=False,teacher_scope=7680,
        batch0='original frozen batch and oldlogp',batch1='odd-position subset, B4 current-anchor oldlogp',
        advantages_and_value_targets='frozen historical values, not new on-policy estimates',
        original_acceptance_changed=False,training_permission=False,automatic_retries=0)

def entry():
    e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    assert e['cells']==CELLS and e['shared_iterations_per_window']==200
    assert sha(PREP/'delivery_manifest.json')==e['preflight_hash'] and read(PREP/'decision.json')['passed']
    return e

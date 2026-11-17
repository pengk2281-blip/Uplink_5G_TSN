from pathlib import Path
from ..mainline_batch_window_v1_3.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,deadline,settings,MAX_STEPS
OUT=BASE/'artifacts/mainline_batch_warm_seed_v1'
PREP=BASE/'artifacts/mainline_batch_warm_seed_controls_v1'
CONTROL=BASE/'artifacts/mainline_batch_warm_seed_control_v1'
PROBE=BASE/'artifacts/mainline_batch_seed_probe_v1_5'
PROTO=BASE/'docs/MAINLINE_BATCH_WARM_SEED_V1_PROTOCOL.md'
CELLS=['B5_seed19_cp3']

def registration():
    m=read(PROBE/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(PROBE/'analysis.json')['all_six_better_both_scales'] and read(PROBE/'decision.json')['passed']
    files=[PROTO,PROBE/'delivery_manifest.json',*sorted(Path(__file__).parent.glob('*.py'))]
    return dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        cells=CELLS,shared_iterations_per_window=200,max_steps_per_window=16,historical_replay_only=True,
        inherited_window_preflight_checks=28,training_permission=False,automatic_retries=0)

def entry():
    e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    assert e['cells']==CELLS and e['shared_iterations_per_window']==200
    assert sha(PREP/'delivery_manifest.json')==e['preflight_hash'] and read(PREP/'decision.json')['passed']
    return e

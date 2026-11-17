from pathlib import Path
from ..mainline_batch_window_v1_2.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,deadline,settings,CELLS,MAX_STEPS
OLD=BASE/'artifacts/mainline_batch_window_v1_2'
OUT=BASE/'artifacts/mainline_batch_window_v1_3'
PREP=BASE/'artifacts/mainline_batch_window_controls_v1_3'
CONTROL=BASE/'artifacts/mainline_batch_window_control_v1_3'
PROTO=BASE/'docs/MAINLINE_BATCH_WINDOW_V1_3_PROTOCOL.md'

def registration():
    m=read(OLD/'delivery_manifest.json');verify(m['bindings'],m['external'])
    files=[OLD/'delivery_manifest.json',PROTO,BASE/'artifacts/mainline_batch_window_control_v1_1/intentional_selection_counter_repair_stop.json',
           BASE/'artifacts/mainline_batch_window_control_v1_1/selection_counter_counterexample.json',*sorted(Path(__file__).parent.glob('*.py'))]
    return dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],cells=CELLS,
        batches_per_window=2,shared_iterations_per_window=200,max_steps_per_window=MAX_STEPS,
        historical_replay_only=True,teacher_scope=7680,continuous_window_clock=True,monotonic_selection_totals=True,telemetry_global_counter_identity=True,
        old_prefix_not_spliced=True,automatic_retries=0,training_permission=False)

def entry():
    e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    assert e['cells']==CELLS and e['shared_iterations_per_window']==200
    assert sha(PREP/'delivery_manifest.json')==e['preflight_hash'] and read(PREP/'decision.json')['passed']
    return e

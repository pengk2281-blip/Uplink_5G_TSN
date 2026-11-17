from pathlib import Path
from ..mainline_continuous_full18_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,deadline,settings,MAX_STEPS,CELLS
OLD=BASE/'artifacts/mainline_continuous_full18_v1'
CERT=BASE/'artifacts/mainline_early_terminal_certification_v1'
OUT=BASE/'artifacts/mainline_continuous_full18_v1_1'
PREP=BASE/'artifacts/mainline_continuous_full18_controls_v1_1'
CONTROL=BASE/'artifacts/mainline_continuous_full18_control_v1_1'
PROTO=BASE/'docs/MAINLINE_CONTINUOUS_FULL18_V1_1_PROTOCOL.md'
RECOVERED=CELLS[:3]

def registration():
    bindings={};external={}
    for parent in [OLD,CERT,BASE/'artifacts/mainline_continuous_zero_gap_probe_v1']:
        p=parent/'delivery_manifest.json';m=read(p)
        for k in bindings.keys()&m['bindings'].keys():assert bindings[k]==m['bindings'][k]
        bindings.update(m['bindings']);bindings[p.relative_to(ROOT).as_posix()]=sha(p)
        for k in external.keys()&m['external'].keys():assert external[k]==m['external'][k]
        external.update(m['external'])
    assert read(CERT/'decision.json')['all_three_current_safe_terminal']
    stop=BASE/'artifacts/mainline_continuous_full18_control_v1/intentional_early_terminal_stop_v1.json'
    files=[PROTO,stop,*sorted(Path(__file__).parent.glob('*.py'))]
    bindings.update({p.relative_to(ROOT).as_posix():sha(p) for p in files});verify(bindings,external)
    return dict(bindings=bindings,external=external,cells=CELLS,recovered=RECOVERED,
        scientific_settings=settings(),max_steps=MAX_STEPS,shared_iterations_per_chain=200,
        intentional_old_orchestration_abort_preserved=True,recovered_common_prefixes_not_reoptimized=True,
        remaining15_first_execution=True,old12_spliced=False,training_permission=False,
        original_single_step_acceptance_changed=False)

def entry():
    e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    assert e['scientific_settings']==settings() and e['cells']==CELLS and e['recovered']==RECOVERED
    assert sha(PREP/'delivery_manifest.json')==e['preflight_hash'] and read(PREP/'decision.json')['passed']
    return e

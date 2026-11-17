from pathlib import Path
from ..mainline_continuous_correction_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,settings,CELLS
SOURCE=BASE/'artifacts/mainline_continuous_correction_trial_v1'
PROBE=BASE/'artifacts/mainline_current_proof_mismatch_probe_v1'
PREP=BASE/'artifacts/mainline_continuous_proof_guard_controls_v1'
OUT=BASE/'artifacts/mainline_continuous_proof_guard_replay_v1'
PROTO=BASE/'docs/MAINLINE_CONTINUOUS_PROOF_GUARD_V1_PROTOCOL.md'

def registration():
    parent=BASE/'artifacts/mainline_continuous_correction_controls_v1/delivery_manifest.json'
    m=read(parent);verify(m['bindings'],m['external'])
    assert read(PROBE/'counterexample.json')['accepted_mispaired_parameters']
    files=[PROTO,parent,*sorted(Path(__file__).parent.glob('*.py')),*sorted(p for p in PROBE.rglob('*') if p.is_file())]
    return dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        synthetic_only=True,original_acceptance_changed=False,training_permission=False)

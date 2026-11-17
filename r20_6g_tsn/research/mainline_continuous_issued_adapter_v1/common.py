from pathlib import Path
from ..mainline_continuous_proof_guard_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,settings
PARENT=BASE/'artifacts/mainline_continuous_proof_guard_controls_v1/delivery_manifest.json'
PREP=BASE/'artifacts/mainline_continuous_issued_adapter_controls_v1'
PROTO=BASE/'docs/MAINLINE_CONTINUOUS_ISSUED_ADAPTER_V1_PROTOCOL.md'

def registration():
    m=read(PARENT);verify(m['bindings'],m['external'])
    assert read(PARENT.parent/'decision.json')['passed']
    files=[PARENT,PROTO,*sorted(Path(__file__).parent.glob('*.py'))]
    return dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        synthetic_only=True,new_real_solver_calls=0,training_permission=False,original_acceptance_changed=False)

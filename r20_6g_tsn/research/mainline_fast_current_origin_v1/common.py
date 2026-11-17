from pathlib import Path
from ..mainline_continuous_issued_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,seal,settings
PARENT=BASE/'artifacts/mainline_continuous_issued_adapter_controls_v1/delivery_manifest.json'
PREP=BASE/'artifacts/mainline_fast_current_origin_controls_v1'
OUT=BASE/'artifacts/mainline_fast_current_origin_replay_v1'
CONTROL=BASE/'artifacts/mainline_fast_current_origin_replay_control_v1'
PROTO=BASE/'docs/MAINLINE_FAST_CURRENT_ORIGIN_V1_PROTOCOL.md'

def registration():
    m=read(PARENT);verify(m['bindings'],m['external'])
    assert read(PARENT.parent/'decision.json')['passed']
    files=[PARENT,PROTO,*sorted(Path(__file__).parent.glob('*.py'))]
    return dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        all_current_packet_bytes_checked_each_callback=True,hash_check_cached_or_skipped=False,
        old_token_and_packet_hash_preserved=True,synthetic_preflight=True,original_acceptance_changed=False)

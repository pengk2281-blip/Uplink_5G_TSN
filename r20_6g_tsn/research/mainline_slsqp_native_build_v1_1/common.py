from pathlib import Path
from ..mainline_slsqp_backend_audit_v1.common import ROOT,BASE,read,sha,write_at,verify_until

PLAN=BASE/'configs/mainline_slsqp_native_build_v1_1.json'
PROTO=BASE/'docs/MAINLINE_SLSQP_NATIVE_BUILD_V1_1_PROTOCOL.md'
OUT=BASE/'artifacts/mainline_slsqp_native_build_v1_1'
TOOLS=BASE/'research_runtime/winlibs_16_2_0_ucrt_r2'


def seal(entry):
    files=sorted(p for p in OUT.rglob('*') if p.is_file())
    write_at(OUT,'delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
               external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))

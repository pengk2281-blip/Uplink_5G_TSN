from pathlib import Path
from ..mainline_native_guidance_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,deadline,settings,cells,manifest,seal
PLAN=BASE/'configs/mainline_native_guidance_recovery_v1.json'
PROTO=BASE/'docs/MAINLINE_NATIVE_GUIDANCE_RECOVERY_V1_PROTOCOL.md'
OLD=BASE/'artifacts/mainline_native_guidance_preflight_v1'
PREP=BASE/'artifacts/mainline_native_guidance_recovery_preflight_v1'
RUN=BASE/'artifacts/mainline_native_guidance_recovery_trial_v1'

def own_files():return [PLAN,PROTO,*sorted(Path(__file__).parent.glob('*.py'))]

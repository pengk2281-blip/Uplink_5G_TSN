import argparse
import sys
from time import monotonic
from unittest.mock import patch
import torch
from .common import *
from ..mainline_constraint_representation_adapter_v1 import checks as primary
from ..mainline_binding_guard_repair_v1_1 import checks as binding,bridge as binding_bridge
from ..mainline_binding_guard_repair_v1_1.constructor import BindingConstructor
from ..mainline_behavior_repair_append_log_v1.supervision import bounded

def main():
    begin=monotonic();cfg,entry=freeze();end=begin+cfg['preflight_seconds'];torch.set_num_threads(1)
    with patch.object(primary,'enter',lambda:(cfg,entry)),patch.object(primary,'OUT',PREP),patch.object(primary,'RUN',RUN),\
         patch.object(primary,'RepresentationConstructor',BindingConstructor),patch.object(primary.bridge,'worker_context',binding_bridge.worker_context),\
         patch.object(binding_bridge,'PREP',PREP),patch.object(binding_bridge,'RUN',RUN):primary.main()
    with patch.object(binding,'PREP',PREP):binding.binding_controls(entry,end)
    left=end-monotonic();deadline(end)
    s=bounded([sys.executable,'-m','r20_6g_tsn.research.mainline_native_guidance_adapter_v1.synthetic'],
        PREP/'native_context','native_fixture',min(settings()['cell_seconds'],left),'B5_seed42_cp0')
    write_at(PREP,'native_supervision.json',s)
    if s['exit_code'] or s['stop_reason']:raise RuntimeError('single native integration control stopped')
    assert read(PREP/'native_synthetic.json')['passed']
    verify(entry['bindings'],entry['external']);deadline(end)
    manifest(PREP,entry,'repair_primary_manifest.json')
    print(dict(primary_passed=True,checks=read(PREP/'implementation_checks.json')['checks']+read(PREP/'binding_controls.json')['checks'],
        actual_native_synthetic_solves=1,seconds=monotonic()-begin),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        if (PREP/'entry.json').exists():write_at(PREP,'failure.json',dict(stage='primary',type=type(e).__name__,error=str(e)))
        raise

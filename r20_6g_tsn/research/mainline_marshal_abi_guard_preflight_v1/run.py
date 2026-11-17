import subprocess
import sys
import tracemalloc
from contextlib import ExitStack
from pathlib import Path
from time import monotonic
from unittest.mock import patch
from .common import ROOT,OUT,PARENT,PLAN,PROTO,PYROOT,read,sha,settings
from .abi import validate
from .build import build
from .loader import load
from .guard_controls import main as guard_controls
from ..mainline_marshal_capacity_preflight_v1 import common as io,run as original
from ..mainline_marshal_capacity_recovery_v1.run import overflow_control


def context():
    stack=ExitStack()
    for module in (io,original):
        for name,value in [('OUT',OUT),('PLAN',PLAN),('PROTO',PROTO),('PARENT',PARENT)]:
            if hasattr(module,name):stack.enter_context(patch.object(module,name,value))
    real_run=subprocess.run
    def child(args,*a,**kw):
        revised=list(args);old='r20_6g_tsn.research.mainline_marshal_capacity_preflight_v1.hook_probe'
        if old in revised:revised[revised.index(old)]='r20_6g_tsn.research.mainline_marshal_abi_guard_preflight_v1.hook_probe'
        return real_run(revised,*a,**kw)
    stack.enter_context(patch.object(subprocess,'run',child))
    return stack


def main():
    if OUT.exists():raise FileExistsError('one ABI repair preflight; no resume/overwrite')
    begin=monotonic();cfg=settings();end=begin+cfg['primary_seconds']
    with context():
        parent=read(PARENT/'delivery_manifest.json');io.verify(parent,end)
        assert read(PARENT/'decision.json')['ABI_guard_design_eligible']
        files=[PLAN,PROTO,PARENT/'delivery_manifest.json',*Path(__file__).parent.glob('*.py')]
        dependencies=[*sorted((PYROOT/'include').rglob('*.h')),PYROOT/'libs/python310.lib',PYROOT/'python310.dll',Path(sys.executable)]
        entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
            external={**parent['external'],**{str(p):sha(p) for p in dependencies}},
            stage='SYNTHETIC_MARSHAL_64BIT_ABI_REPAIR_PREFLIGHT',authorization='2026-10-11用户：继续修复传递链',
            original_digest_not_patched=True,old_failed_registration_not_resumed=True)
        io.write('entry.json',entry)
        try:
            build(cfg,entry,end);native=load();original.torch.set_num_threads(1)
            io.write('abi_signature.json',dict(passed=True,signature=validate(native),guard_before_serialization=True))
            io.write('abi_controls.json',guard_controls());io.check(end)
            tests=original.controls(native,cfg,end);overflow_control(native,cfg,end)
            io.write('controls.json',tests)
            timing=original.costs(native,cfg,end);io.verify(read(OUT/'build_manifest.json'),end);io.check(end)
            io.write('primary.json',dict(controls=tests,costs=timing,cost_benefit=all(r['cost_gate_passed'] for r in timing),
                seconds=monotonic()-begin,original_digest_unchanged=True,Python=sys.version,
                research_forward_calls=0,research_parameter_points=0,research_solver_calls=0,training_updates=0))
            io.seal(read(OUT/'build_manifest.json'),'primary_manifest.json')
            print(dict(primary_completed=True,ABI_passed=True,cost_benefit=all(r['cost_gate_passed'] for r in timing),
                ratios=[r['ratios'] for r in timing]),flush=True)
        except BaseException as error:
            if tracemalloc.is_tracing():tracemalloc.stop()
            io.write('failure.json',dict(phase='primary',error=repr(error),no_retry=True));raise


if __name__=='__main__':main()

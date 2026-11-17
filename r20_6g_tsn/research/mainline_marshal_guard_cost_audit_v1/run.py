"""Same sealed tree accounting, applied once to the new reviewed observations."""
import ast
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from .common import *
from ..mainline_zero_guard_cost_audit_v1 import run as inherited


def source_findings():
    targets=[('complete_binding','mainline_marshal_guard_adapter_v1/constructor.py',('basis_hash','marshal_check')),
        ('initial_builtin_control','mainline_marshal_guard_trial_v1/constructor.py',('basis_hash',)),
        ('baseline_risk_cache','mainline_baseline_risk_cache_v1/constructor.py',('signed_values',)),
        ('signed_risk','mainline_signed_risk_adapter_v1/constructor.py',('bound','signed_J')),
        ('native_guard','mainline_zero_guard_adapter_v1/backend.py',('check',))]
    records=[]
    for label,relative,names in targets:
        path=BASE/'research'/relative;code=path.read_text(encoding='utf-8');tree=ast.parse(code)
        locations={v.name:dict(start=v.lineno,end=v.end_lineno) for v in ast.walk(tree) if isinstance(v,ast.FunctionDef) and v.name in names}
        assert set(locations)==set(names)
        records.append(dict(label=label,path=path.relative_to(ROOT).as_posix(),sha256=sha(path),locations=locations))
    code=(BASE/'research/mainline_marshal_guard_adapter_v1/constructor.py').read_text(encoding='utf-8')
    assert 'self.marshal_writer(full_fields(self))' in code and 'hashlib.sha256(PREFIX+payload)' in code
    return dict(sources=records,observations=[
        'binary_binding includes complete token construction, the sealed capacity writer, original prefix concatenation and SHA256; no internal component clock',
        '17 ABI and method identity checks precede the observed binary_binding stage; their time is included in outer callback residuals',
        'initial_builtin_control occurs once in preparation and is excluded from the solver-window ledger',
        'signed_risk_values includes the current complete risk interval and coefficients; no independent subcomponent timer',
        'other binding_guard time includes baseline/cache validation and instrumentation; it is not pure hashing',
        'returned calls ending after the supervisor observation boundary are excluded from this conservative window, without inventing their clipped duration'
    ],new_optimization_selected=False,old_prefix_candidate_NoGo_preserved=True,
       old_rejected_candidate_not_remeasured=True,real_timeout_resolved=False,global_feasibility='UNKNOWN')


def main():
    def registered_write(name,value):
        if name=='entry.json':value=dict(value,authorization='2026-10-11 用户：继续修复传递链；只读已封存日志')
        write(name,value)
    with ExitStack() as stack:
        for name,value in [('OUT',OUT),('RUN',RUN),('PLAN',PLAN),('PROTO',PROTO),('__file__',__file__),
            ('read',read),('sha',sha),('check',check),('verify',verify),('write',registered_write),('events',events),('source_findings',source_findings)]:
            stack.enter_context(patch.object(inherited,name,value))
        inherited.main()


if __name__=='__main__':main()

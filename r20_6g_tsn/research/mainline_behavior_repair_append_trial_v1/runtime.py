"""Context-only redirection; original scientific worker and reviewer remain unmodified."""
import sys
from unittest.mock import patch
from .common import *
from .audit import audit_cell
from ..mainline_behavior_repair_append_log_v1.transport import AppendOnlySink
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder
from ..mainline_behavior_repair_timed_trial_v1.constructor import TimedConstructor


def runtime_entry():
    entry=read(RUN/'entry.json');verify(entry['bindings'],entry['external'])
    if not isinstance(entry.get('direct_user_authorization'),str) or not entry['direct_user_authorization'].strip():
        raise PermissionError('direct user instruction missing')
    assert entry['frozen_design_hash']==sha(DESIGN/'delivery_manifest.json')
    assert entry['scientific_settings']==settings()
    return entry


def cell_main(cell):
    assert cell in cells();entry=runtime_entry()
    import torch
    from ..mainline_behavior_repair_trial_v1 import worker as old
    sink=AppendOnlySink(cell,RUN,read(PLAN)['record_limit_bytes']);recorder=Recorder(sink)
    def factory(*a,**k):return TimedConstructor(*a,observer=recorder,**k)
    def phase(c,name,counts):
        assert c==cell;recorder.external_phase(name,counts)
    def blocked(*a,**k):raise AssertionError('live training/checkpoint saving forbidden')
    source_publish=old.publish
    def rejected_publish(*a,**k):
        if k.get('certified') is not False:raise AssertionError('live publication prohibited')
        return source_publish(*a,**k)
    try:
        with patch.object(old,'OUT',RUN),patch.object(old,'write',lambda n,v:write_at(RUN,n,v)),\
             patch.object(old,'save',lambda n,a:save_at(RUN,n,a)),patch.object(old,'phase',phase),\
             patch.object(old,'Constructor',factory),patch.object(old,'publish',rejected_publish),\
             patch.object(old.Learner,'update',blocked),patch.object(torch.optim.Adam,'step',blocked),patch.object(torch,'save',blocked):
            old.main(cell)
        write_at(RUN,'timing/'+cell+'.json',recorder.summary())
        verify(entry['bindings'],entry['external'])
    finally:sink.close()


def review_main():
    entry=runtime_entry()
    from ..mainline_behavior_repair_trial_v1 import review as old
    with patch.object(old,'OUT',RUN),patch.object(old,'write',lambda n,v:write_at(RUN,n,v)),\
         patch.object(old,'check_bindings',lambda bindings:verify(bindings,entry['external'])):
        old.main()
    execution=read(RUN/'execution.json');completed=set(execution['completed']);audit=[]
    for path in sorted((RUN/'telemetry').glob('*.jsonl')):
        cell=path.stem;assert cell in cells()
        if cell in completed:
            s=read(RUN/'supervision'/f'{cell}.json')
            assert s['exit_code']==0 and s['stop_reason'] is None
        audit.append(audit_cell(RUN,cell,cell in completed))
    assert completed=={a['cell'] for a in audit if a['normal_return']}
    write_at(RUN,'telemetry_review.json',dict(passed=True,cells=audit,new_solver_calls=0,
        independent_status_event_linkage=True,backend_internal_subprogram_observed=False,
        partial_counts_are_lower_bounds=True))
    verify(entry['bindings'],entry['external'])


if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='review':review_main()
    else:cell_main(sys.argv[1])

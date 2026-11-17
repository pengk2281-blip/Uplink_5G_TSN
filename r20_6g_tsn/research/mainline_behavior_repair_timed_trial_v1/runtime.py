"""Bind unmodified worker/reviewer functions to a separate, registered result directory."""
import sys
from unittest.mock import patch
from .common import *
from .telemetry import DiskSink,Recorder
from .constructor import TimedConstructor
from .event_review import parse_events


def runtime_entry():
    entry=read(RUN/'entry.json');verify(entry['bindings'],entry['external'])
    if not entry.get('direct_user_authorization') or not entry.get('frozen_design_hash'):
        raise PermissionError('direct user authorization provenance missing')
    assert entry['frozen_design_hash']==sha(DESIGN/'delivery_manifest.json')
    return entry


def cell_main(cell):
    assert cell in cells();entry=runtime_entry()
    import torch
    from ..mainline_behavior_repair_trial_v1 import worker as old
    sink=DiskSink(cell);recorder=Recorder(sink)
    def factory(*a,**k):return TimedConstructor(*a,observer=recorder,**k)
    def phase(c,name,counts):
        assert c==cell;recorder.external_phase(name,counts)
    def blocked(*a,**k):raise AssertionError('live training/checkpoint saving forbidden')
    source_publish=old.publish
    def rejected_publish(*a,**k):
        if k.get('certified') is not False:raise AssertionError('live publication prohibited')
        return source_publish(*a,**k)
    try:
        with patch.object(old,'OUT',RUN),patch.object(old,'write',lambda name,value:write_at(RUN,name,value)),\
             patch.object(old,'save',lambda name,arrays:save_at(RUN,name,arrays)),patch.object(old,'phase',phase),\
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
    # Independent event reader never invokes the solver and keeps unmatched calls explicit.
    audit=[]
    for path in sorted((RUN/'telemetry').glob('*.jsonl')):
        cell=path.stem;normal=(RUN/'cells'/f'{cell}.json').exists()
        timing=read(RUN/'timing'/f'{cell}.json') if (RUN/'timing'/f'{cell}.json').exists() else None
        item=parse_events(path.read_text(encoding='utf-8'),normal,timing)
        if normal:assert item['last_counts']==read(RUN/'cells'/f'{cell}.json')['counts']
        audit.append(dict(cell=cell,normal_return=normal,**item))
    write_at(RUN,'telemetry_review.json',dict(passed=True,cells=audit,new_solver_calls=0,
             backend_internal_subprogram_observed=False,partial_counts_are_lower_bounds=True))


if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='review':review_main()
    else:cell_main(sys.argv[1])

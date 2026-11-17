import sys
from unittest.mock import patch
from .common import *
from . import bridge
from ..mainline_binding_guard_repair_v1_1 import runtime as prior
from ..mainline_behavior_repair_trial_v1 import worker

def entry():
    value=read(RUN/'entry.json');bridge.admission(RUN,cells()[0],value,False);return value

def cell_main(cell):
    if cell not in cells():raise ValueError('outside registered order')
    value=entry()
    with bridge.worker_context(RUN,cell,value):worker.main(cell)
    verify(value['bindings'],value['external'])

def review_main():
    value=entry()
    with patch.object(prior,'RUN',RUN),patch.object(prior,'entry',entry):prior.review_main()
    e=read(RUN/'execution.json');rows=[]
    for cell in e['completed']:
        k=read(RUN/'native'/f'{cell}.json');p=read(RUN/'representation'/f'{cell}.json');c=read(RUN/'cells'/f'{cell}.json')
        assert k['normal_return'] and k['compiled_calls']>0 and k['variant']=='batched' and k['pointer_arity']==36
        assert p['native_backend']==c['setup']['native_backend'] and k['library_sha256']==p['native_backend']['library_sha256']
        rows.append(dict(cell=cell,compiled_calls=k['compiled_calls'],native_backend_verified=True))
    verify(value['bindings'],value['external'])
    write_at(RUN,'native_review.json',dict(passed=True,completed=rows,new_solver_calls=0,
        interrupted_native_call_count_is_lower_bound=True,not_stable_runtime_speedup_evidence=True))

if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='review':review_main()
    else:cell_main(sys.argv[1])

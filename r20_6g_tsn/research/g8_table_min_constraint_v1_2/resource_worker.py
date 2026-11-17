import sys,json,time
from pathlib import Path
import numpy as np
import torch
import scipy
from ..g8_table_min_constraint_v1_1.winmemory import info
from ..g8_table_min_constraint_v1.data import pool,positions
from ..g8_relation_table_v1_1.model import Policy,Value
from ..g8_table_derivative_v1.math_core import jacobian
from ..g8_table_derivative_v1.run import flatten
from ..mainline_behavior_repair_trial_v1.constructor import workspace_bytes
from ..mainline_zero_guard_adapter_v1.backend import kernel,check

def main():
    out=Path(sys.argv[1]);plan=json.loads((out/'resource_plan.json').read_text(encoding='utf-8'));torch.set_num_threads(1)
    data,meta=pool();p=Policy();v=Value();parameters=positions(p,v);theta=flatten(p,{k:x.numpy() for k,x in parameters['diagnostic'].items()})
    backend=kernel();check(backend,full_files=True)
    bytes_=workspace_bytes(4530,plan['maximum_represented_rows']);assert bytes_==plan['bytes']
    begin=time.monotonic();before=info();print(dict(stage='before_allocation',memory=before),flush=True)
    w=np.empty(bytes_['workspace']//8,dtype=np.float64);J=np.empty((plan['maximum_represented_rows'],4531),dtype=np.float64)
    w.fill(0.);J.fill(0.)
    block={k:x[:16] for k,x in data.items()}
    with torch.no_grad():action_J=jacobian(p,theta,block);z=p(block);value=v(block)
    assert torch.isfinite(action_J).all() and torch.isfinite(z[block['mask']]).all() and torch.isfinite(value).all()
    assert float(w[::4096].sum())==0 and float(J[::128].sum())==0
    memory=info();working=memory['PeakWorkingSetSize'];private=memory['PeakPagefileUsage']
    passed=working<=3221225472 and private<=3221225472
    record=dict(passed=passed,maximum_represented_rows=plan['maximum_represented_rows'],workspace_allocated=w.nbytes,jacobian_allocated=J.nbytes,
        memory_before=before,memory_after=memory,peak_working_set=working,peak_private_commit=private,seconds=time.monotonic()-begin,
        simultaneous_full_pool_models_backend_and_16_state_J=True,native_calls=backend.calls,new_solver_calls=0,actual_complete_callback_peak_verified=False)
    (out/'resource_result.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8');print(record,flush=True)
    if not passed:raise MemoryError('registered whole worker memory limit')

if __name__=='__main__':main()

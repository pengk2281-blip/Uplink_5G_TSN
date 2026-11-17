from time import monotonic
from unittest.mock import patch
from scipy.optimize import OptimizeResult
import torch
from .common import *
from . import bridge
from ..mainline_constraint_representation_adapter_v1.fixtures import make
from ..mainline_constraint_representation_adapter_v1.checks import hooks
from ..mainline_behavior_repair_trial_v1 import worker as worker,constructor as original
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,clone

def initialization():
    names=['main','OUT','write','save','phase','Constructor','certificate','publish','Learner.update','Adam.step','torch.save','minimize','slsqp','pack','normals']
    before=hooks();rng=torch.random.get_rng_state().clone()
    make('B5','zero',read(ROOT/read(PLAN)['learning_config']),4)
    after=hooks();changed=[name for name,a,b in zip(names,before,after) if a is not b]
    assert changed==['Adam.step'] and torch.equal(rng,torch.random.get_rng_state())
    return dict(changed_hooks=changed,global_rng_unchanged=True,numeric_calls=0,
        cause='first Optimizer construction wraps Adam.step; baseline must be after construction')

def main(entry,end):
    names=[];rows=[];f=read(PLAN)['native_fixture'];cell='B5_seed42_cp0'
    for mode in ('nonconvergence','exception'):
        l,b,meta,t,d,z,loss=make(f['variant'],f['head'],read(ROOT/read(PLAN)['learning_config']),4)
        with torch.no_grad():
            at=0
            for p in l.policy.parameters():p.copy_(t[at:at+p.numel()].reshape(p.shape));at+=p.numel()
        baseline=hooks();rng=torch.random.get_rng_state().clone();before=snapshot(l).fingerprint();shadow=clone(l)
        out=PREP/'initialized_context'/mode;cnt=worker.initial_counts();obj=None
        def simulated(fun,x0,*a,**k):
            if mode=='exception':raise RuntimeError('controlled nonnumeric exception')
            return OptimizeResult(x=x0.copy(),success=False,status=9,message='SYNTHETIC_NONNUMERIC_NONCONVERGENCE',nit=1,nfev=0,njev=0,fun=0.)
        with patch.object(original,'minimize',simulated):
            try:
                with bridge.worker_context(out,cell,entry,synthetic_only=True):
                    worker.phase(cell,'preparation',cnt)
                    obj=worker.Constructor(shadow,b,meta,t,d,z,loss,settings(),cnt,end)
                    cnt['solver_calls']=1;worker.phase(cell,'solver',cnt);r=obj.solve()
                    assert not r.success and obj.screen['full_proxy_status']=='NOT_RUN_NORMAL_NONCONVERGENCE'
                    worker.phase(cell,'complete',cnt)
            except RuntimeError as e:
                if mode!='exception' or str(e)!='controlled nonnumeric exception':raise
            else:
                if mode=='exception':raise AssertionError('exception swallowed')
        assert obj.native.calls-obj.native_calls_before==0
        assert hooks()==baseline and torch.equal(rng,torch.random.get_rng_state()) and snapshot(l).fingerprint()==before
        names.extend([mode+'_initialized_hooks_restored',mode+'_complete_live_and_global_rng_preserved',mode+'_no_native_numeric_call'])
        rows.append(dict(mode=mode,checks=3,native_calls=0,synthetic_simulation_only=True))
    write_at(PREP,'initialized_controls.json',dict(passed=True,checks=len(names),names=names,cases=rows,
        research_solver_calls=0,new_compiled_solver_calls=0,not_new_numerical_evidence=True))

"""Real layered constructors with synthetic data, before research execution."""
from copy import deepcopy
from time import monotonic
from unittest.mock import patch
from fractions import Fraction as F
import numpy as np
import torch
from .common import *
from .constructor import NormReserveConstructor,roundoff_proof
from .norm_review import verify_proof
from .counters import initial_counts
from .runtime import context
from ..mainline_joint_correction_adapter_v1.constructor import JointConstructor
from ..mainline_joint_correction_adapter_v1 import bridge
from ..mainline_constraint_representation_adapter_v1.fixtures import make
from ..mainline_behavior_repair_trial_v1 import worker,constructor as original
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_behavior_repair_trial_v1.transaction import snapshot


def denied(*a,**k):raise AssertionError('research or solver call in synthetic norm controls')


def main(e):
    end=monotonic()+240;torch.set_num_threads(1);names=[];cases=[]
    with patch('torch.load',side_effect=denied),patch('torch.save',side_effect=denied),patch.object(original,'minimize',side_effect=denied):
        for v in ('B4','B5','B6'):
            for head in ('zero','nonzero'):
                l,b,m,t,d,z,loss=make(v,head,read(BASE/'configs/stage8c4n.json'),9)
                kw=dict(observer=Recorder(MemorySink()),cell=v+'_seed42_cp0',synthetic_only=True,proxy_source_hash=e['bindings'][PROXY])
                ref=JointConstructor(l,b,m,t,d,z,loss,settings(),initial_counts(),end,**kw)
                kw['observer']=Recorder(MemorySink())
                obj=NormReserveConstructor(l,b,m,t,d,z,loss,settings(),initial_counts(),end,**kw)
                p=obj.plan['norm_reserve'];proof=verify_proof(t.numpy(),d.numpy(),p,settings()['ftol'])
                row=p['represented_row'];label=v+'_'+head
                for factor in (1.,.5,1.+1e-11):
                    u=ref.start.copy()*factor
                    assert ref.values(u)['constraints'].tobytes()==obj.values(u)['constraints'].tobytes()
                    assert ref.jacobian(u).tobytes()==obj.jacobian(u).tobytes()
                    assert ref.signed_values(u)['vector'].tobytes()==obj.signed_values(u)['vector'].tobytes()
                    a=ref.represented_values(u,lambda x:ref.values(x)['constraints'])
                    c=obj.represented_values(u,lambda x:obj.values(x)['constraints'])
                    unchanged=[i for i in range(len(a)) if i!=row]
                    assert a[unchanged].tobytes()==c[unchanged].tobytes()
                    expected=np.nextafter(a[row]-p['guard'],-np.inf)
                    assert c[row]==expected
                    assert ref.represented_J(u,ref.jacobian).tobytes()==obj.represented_J(u,obj.jacobian).tobytes()
                    before=c.copy();counts=dict(obj.counts)
                    assert obj.represented_values(u,lambda x:obj.values(x)['constraints']).tobytes()==before.tobytes()
                    assert obj.counts==counts
                    names.extend(label+'_'+str(factor)+'_'+s for s in ('raw_full_proxy_unchanged','raw_J_all2305_unchanged',
                        'signed_full_unchanged','only_upper_norm_shifted_once','represented_J_unchanged','cache_not_shifted_twice'))
                saved=deepcopy(obj.plan['norm_reserve']);obj.plan['norm_reserve']['guard']*=2
                try:obj.bound()
                except ValueError:pass
                else:raise AssertionError('modified norm plan passed')
                obj.plan['norm_reserve']=saved;obj.bound();names.append(label+'_norm_plan_mutation_rejected')
                assert obj.counts['solver_calls']==0
                cases.append(dict(variant=v,head=head,proof=proof,plan=p,solver_calls=0))
        # A valid binary64 input with huge theta relative to radius must reject
        # rather than pretend the same reserve guarantees storage accuracy.
        try:roundoff_proof(np.array([1e20]),np.array([1.]),1.,1e-9)
        except ValueError:pass
        else:raise AssertionError('insufficient fixed storage reserve admitted')
        names.append('insufficient_storage_margin_rejected')
        l,b,m,t,d,z,loss=make('B4','nonzero',read(BASE/'configs/stage8c4n.json'),9)
        oldfactory=worker.Constructor;before=snapshot(l).fingerprint();out=RUN/'synthetic_factory'
        def synthetic_admission(path,cell,entry,synthetic):
            assert path==out and synthetic and cell=='B4_seed42_cp0' and entry==e
            assert read(RUN/'entry.json')==e
        with patch.object(bridge,'admission',synthetic_admission),context(out,'B4_seed42_cp0',e,synthetic_only=True) as holder:
            obj=worker.Constructor(l,b,m,t,d,z,loss,settings(),initial_counts(),end)
            assert type(obj) is NormReserveConstructor and holder['constructor'] is obj
        assert worker.Constructor is oldfactory and snapshot(l).fingerprint()==before and obj.counts['solver_calls']==0
        names.extend(('production_factory_reaches_norm_reserve','production_factory_restored','synthetic_learner_unchanged'))
    write_at(RUN,'norm_checks.json',dict(passed=True,checks=len(names),names=names,cases=cases,
        research_executed=False,final_gate_unchanged=True,all_raw_and_J_unchanged=True))

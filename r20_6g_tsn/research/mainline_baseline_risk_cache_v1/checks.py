from time import monotonic
from unittest.mock import patch
import json
import numpy as np
import torch
from .common import *
from .numeric import Baseline,BaselineTable
from .constructor import CachedInteriorConstructor
from ..mainline_signed_risk_difference_v1.core import difference,replace_risk_rows
from ..mainline_signed_risk_adapter_v1.constructor import SignedConstructor
from ..mainline_interior_guard_v1.constructor import inward
from ..mainline_constraint_representation_adapter_v1.fixtures import make
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_signed_risk_adapter_v1.bridge import original
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_signed_risk_trial_v1.oracle import layout

def forbidden(*a,**kw):raise AssertionError('checkpoint/solve/update/save forbidden in preflight')

def math_cases():
    return [
        dict(name='common_shift',old=[0.,0.],new=[2.,2.],g=['1','0'],mask=[True,True]),
        dict(name='tiny_improvement',old=[0.,0.],new=[1e-16,0.],g=['1','0'],mask=[True,True]),
        dict(name='tiny_increase',old=[0.,0.],new=[-1e-16,0.],g=['1','0'],mask=[True,True]),
        dict(name='precision160_unresolved',old=[0.,0.],new=[1e-300,0.],g=['1','0'],mask=[True,True]),
        dict(name='all_teacher_ties',old=[0.,1.],new=[1.,0.],g=['1','1'],mask=[True,True]),
        dict(name='single_legal_idle',old=[0.,-np.inf],new=[2.,-np.inf],g=['0','1'],mask=[True,False]),
        dict(name='exact_high_threshold',old=[0.,0.,0.],new=[0.,1.,-1.],g=['1','19/20','9/10'],mask=[True]*3),
        dict(name='constant_high',old=[0.,0.],new=[0.,1.],g=['1','99/100'],mask=[True,True]),
        dict(name='large_relative_logits',old=[1000.,0.,-1000.],new=[999.,0.,-999.],g=['1','0','1/2'],mask=[True]*3)]

def main():
    begin=monotonic();cfg=read(PLAN);end=begin+cfg['preflight_seconds'];e=freeze();names=[];controls=[];fixtures=[];results=[]
    torch.set_num_threads(1);rng=torch.random.get_rng_state().clone()
    try:
        for c in math_cases():
            base=Baseline.prepare(c['old'],c['g'],c['mask']);a=base.difference(c['new']);b=difference(c['old'],c['new'],c['g'],c['mask'])
            assert a==b
            if c['name']=='precision160_unresolved':assert all(v['status']=='UNRESOLVED_REJECT' and v['precision']==160 for v in a.values())
            controls.append(dict(**c,result=a));names.append(c['name']+'_all_endpoint_details')
        base=Baseline.prepare([0.,-np.inf],['1','0'],[True,False])
        for new in ([np.nan,-np.inf],[0.,0.],[np.inf,-np.inf],[0.]):
            try:base.difference(new)
            except ValueError:pass
            else:raise AssertionError('invalid logit accepted')
            names.append('invalid_domain_'+str(new))
        with patch('torch.load',side_effect=forbidden),patch('torch.save',side_effect=forbidden),patch.object(torch.optim.Adam,'step',side_effect=forbidden),patch.object(worker.Learner,'update',side_effect=forbidden):
            for variant in cfg['variants']:
                for head in cfg['head_modes']:
                    resources(end)
                    l,b,m,t,d,z,loss=make(variant,head,read(ROOT/cfg['learning_config']),cfg['fixture_states']);snap=snapshot(l).fingerprint()
                    args=(l,b,m,t,d,z,loss,settings())
                    kw=dict(end=end,observer=Recorder(MemorySink()),cell=variant+'_seed42_cp0',proxy_source_hash=e['bindings'][original.PROXY_PATH],synthetic_only=True)
                    obj=CachedInteriorConstructor(*args,counts=worker.initial_counts(),**kw)
                    parent=SignedConstructor(*args,counts=worker.initial_counts(),**{**kw,'observer':Recorder(MemorySink())})
                    for point,u in enumerate((obj.start.copy(),obj.start.copy()*.5)):
                        actual=obj.signed_values(u);reference=parent.signed_values(u)
                        assert actual['vector'].tobytes()==reference['vector'].tobytes() and actual['detail']==reference['detail']
                        for k in ('theta','logits','weights','coefficients'):
                            a=actual[k].numpy() if isinstance(actual[k],torch.Tensor) else actual[k]
                            r=reference[k].numpy() if isinstance(reference[k],torch.Tensor) else reference[k]
                            assert a.tobytes()==r.tobytes()
                        j=obj.represented_J(u,obj.jacobian);pj=parent.signed_J(u,parent.jacobian)[obj.ids]
                        assert j.shape==(len(obj.ids),2305) and j.tobytes()==pj.tobytes()
                        guarded=obj.represented_values(u,lambda q:obj.values(q)['constraints'])
                        assert guarded.tobytes()==inward(reference['vector'][obj.ids],obj.interior_ids,obj.interior_guard).tobytes()
                        counts=dict(obj.counts);extra=dict(obj.signed_counts)
                        assert obj.signed_values(u) is actual and counts==obj.counts and extra==obj.signed_counts
                        name=f'{variant}_{head}_{point}.npz';save_at(OUT,name,dict(full=actual['vector'],reference=reference['vector'],J=j,parentJ=pj))
                        fixtures.append(dict(variant=variant,head=head,point=point,file=name,parameters=2305))
                        names.extend(name+'_'+k for k in ('full_values_and_details_bitwise','theta_logits_weights_coefficients_bitwise','all2305_J_columns_bitwise','guard_unchanged','cache_no_new_forward'))
                    i,entry=obj.baseline_table.entries[0];saved=obj.baseline_table.lookup[i];obj.baseline_table.lookup[i]=None
                    try:obj.bound()
                    except ValueError:pass
                    else:raise AssertionError('table lookup tamper accepted')
                    obj.baseline_table.lookup[i]=saved;obj.bound()
                    assert snapshot(l).fingerprint()==snap and obj.native.calls==obj.native_calls_before==parent.native_calls_before
                    names.extend(variant+'_'+head+'_'+k for k in ('baseline_tampering_rejected','live_unchanged_zero_solver'))
            meta,_=load_metadata()
            for folder,cell in points():
                resources(end)
                with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as a:old=a['logits_before'].copy()
                with np.load(folder/'signed'/f'{cell}.npz',allow_pickle=False) as a:new=a['logits'].copy();full=a['full_signed'].copy()
                lay=layout(meta,old);start=monotonic();table=BaselineTable(lay,meta,old);prepare=monotonic()-start
                start=monotonic();out,detail=table.replace(full,new);cached=monotonic()-start
                start=monotonic();ref,refdetail=replace_risk_rows(full,lay,meta,old,new);uncached=monotonic()-start
                assert out.tobytes()==ref.tobytes()==full.tobytes() and detail==refdetail;table.verify()
                label=folder.name+'/'+cell
                results.append(dict(point=label,risk_rows=len(detail),table_states=len(table.entries),table_hash=table.hash,
                    full_hash=__import__('hashlib').sha256(out.tobytes()).hexdigest(),prepare_seconds=prepare,cached_seconds=cached,uncached_seconds=uncached,
                    details_hash=__import__('hashlib').sha256(json.dumps(detail,sort_keys=True,separators=(',',':')).encode()).hexdigest()))
                names.append(label+'_all_rows_and_details_unchanged')
        assert len(results)==20 and sum(v['risk_rows'] for v in results)==56460
        assert torch.equal(rng,torch.random.get_rng_state());names.append('RNG_unchanged')
        resources(end);verify(e['bindings'],e['external'])
        write_at(OUT,'checks.json',dict(passed=True,names=names,checks=len(names),controls=controls,fixtures=fixtures,sealed_points=results,
            risk_rows=56460,seconds=monotonic()-begin,new_research_forward_calls=0,new_research_parameter_points=0,new_solver_calls=0,training_updates=0,
            timing_is_single_sequential_not_stable_speedup=True,inherited_J_not_independently_redifferentiated=True))
        print(dict(passed=True,checks=len(names),sealed_points=20,risk_rows=56460),flush=True)
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),seconds=monotonic()-begin,no_retry=True));raise

if __name__=='__main__':main()

"""Different fixtures, full autograd graph and independently ranked target bounds."""
from fractions import Fraction as F
from time import monotonic
from unittest.mock import patch
import math
import numpy as np
import torch
from .common import *
from .constructor import JointConstructor
from ..mainline_behavior_repair_trial_v1 import worker,constructor as original
from ..mainline_behavior_repair_trial_v1.transaction import digest,snapshot
from ..mainline_behavior_repair_stream_v1.review import independent_fixture,independent_forward,loss
from ..mainline_constraint_representation_adapter_v1.review import own_map,annotate_own
from ..mainline_signed_risk_adapter_v1.review import graph,independent_layout,check_endpoint
from ..mainline_interior_guard_v1.review import own
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_zero_guard_adapter_v1.backend import kernel
from .checks import denied
from ..mainline_signed_cache_marshal_adapter_v1_1.controls import independent_controls


def own_selection(l,b,m,t,z,radius,margin):
    ranked=[];candidate_rows=[]
    for i,meta in enumerate(m):
        legal=[j for j,ok in enumerate(meta['mask']) if ok]
        g={j:F(meta['guidance'][j]) for j in legal};top=max(g.values())
        def pick(domain):
            largest=max(float(z[i,j]) for j in domain)
            equal=[j for j in domain if float(z[i,j])==largest]
            return sorted(equal,key=lambda j:(meta['deadlines'].get(meta['actions'][j],10**30),meta['actions'][j]))[0]
        a=pick(legal)
        if g[a]==top:continue
        good=[j for j in legal if g[j]==top];bad=[j for j in legal if g[j]!=top];q=pick(good)
        values=[]
        for j in bad:
            theta=t.detach().clone().requires_grad_(True)
            out=independent_forward(l,theta,b['dx'][i:i+1],b['dp'][i:i+1],b['dm'][i:i+1])[0]
            derivative=torch.autograd.grad(out[q]-out[j],theta)[0]
            den=float(torch.sqrt(torch.sum(derivative*derivative)))*radius
            gap=F(float(z[i,q]))-F(float(z[i,j]));need=F(margin)-gap
            required=0. if need<=0 else math.inf if den==0 else float(need)/den
            values.append(required)
        score=max(values);ranked.append((score,i,q,bad));candidate_rows.append(dict(index=i,score=None if math.isinf(score) else score))
    return sorted(ranked,key=lambda r:(r[0],r[1]))[0] if ranked else None,candidate_rows


def main(cfg,e):
    begin=monotonic();end=begin+cfg['review_seconds'];names=[];cases=[];maximum=0.
    primary=read(OUT/'primary_manifest.json');verify(primary['bindings'],primary['external'])
    checks=read(OUT/'implementation_checks.json');assert checks['passed'];rng=torch.random.get_rng_state().clone()
    for case in checks['cases']:
        for point in case['points']:
            limits(end)
            with np.load(OUT/point['file'],allow_pickle=False) as f:a={k:f[k] for k in f.files}
            assert {k:digest(v) for k,v in a.items()}==point['hashes']
            for old,new in [('parent_values','joint_values'),('parent_J','joint_J'),('parent_signed','joint_signed'),('parent_signed_J','joint_signed_J')]:
                assert a[old].tobytes()==a[new][a['old_map']].tobytes()
            for old,new in [('parent_represented','joint_represented'),('parent_represented_J','joint_represented_J')]:
                assert a[old].tobytes()==a[new][a['old_represented_positions']].tobytes()
            # The sealed plan provides complete represented guard IDs, including risks.
            guardids=np.asarray(case['plan']['interior_guard']['represented_ids'],dtype=np.int64)
            guarded,margin=own(a['joint_signed'][a['new_ids']],guardids,settings()['ftol'])
            assert guarded.tobytes()==a['joint_represented'].tobytes() and margin==case['target_record']['positive_margin']
            assert a['joint_represented_J'].tobytes()==a['joint_signed_J'][a['new_ids']].tobytes()
            names.extend(point['file']+'_'+k for k in ('all_saved_arrays_hashed','old_row_and_all2305_column_mapping','guard_once_on_target_slack'))
    with patch('torch.load',side_effect=denied),patch('torch.save',side_effect=denied),\
         patch.object(torch.optim.Adam,'step',side_effect=denied),patch.object(worker.Learner,'update',side_effect=denied),\
         patch.object(original,'minimize',side_effect=denied):
        for v in cfg['variants']:
            for head in cfg['heads']:
                limits(end);l,b,m,t,d,z,oldloss=independent_fixture(v,head,read(BASE/'configs/stage8c4n.json'));annotate_own(b,m)
                snap=snapshot(l).fingerprint();obj=JointConstructor(l,b,m,t,d,z,oldloss,settings(),worker.initial_counts(),end,
                    observer=Recorder(MemorySink()),cell=v+'_seed42_cp0',proxy_source_hash=e['bindings'][PROXY],synthetic_only=True)
                chosen,ranking=own_selection(l,b,m,t,z,obj.radius,obj.target_margin)
                if chosen:
                    score,i,q,bad=chosen;target=obj.selected_target
                    assert (i,q,bad)==(target['global_index'],target['q'],target['bad'])
                    assert (math.isinf(score) and target['infinite_score']) or np.isclose(score,target['score'],rtol=1e-10,atol=2e-13)
                else:assert obj.selected_target is None
                full,keep,relations=own_map(m,z);nw,_,_=independent_layout(m,z)
                shift=lambda n:n if n<nw else n+obj.target_row_count
                expected=sorted([shift(n) for n in keep]+list(range(nw,nw+obj.target_row_count)))
                assert obj.ids.tolist()==expected and obj.original_row_count==full
                for r in relations:r['expected_row']=shift(r['expected_row']);r['retained_high_row']=shift(r['retained_high_row'])
                assert obj.plan['relations']==relations
                errors=[]
                for n,u in enumerate((torch.from_numpy(obj.start.copy()),torch.from_numpy(obj.start.copy())*.5)):
                    def fn(position):
                        old=graph(l,b,m,t,obj.radius,position,oldloss,z)
                        if obj.selected_target is None:return old
                        target=obj.selected_target;i=target['global_index'];new=independent_forward(l,t+obj.radius*position,b['dx'],b['dp'],b['dm'])
                        explicit=torch.stack([new[i,target['q']]-new[i,j]-obj.target_margin for j in target['bad']])
                        return torch.cat((old[:nw],explicit,old[nw:]))
                    reference=fn(u).detach();rJ=torch.autograd.functional.jacobian(fn,u)
                    actual=torch.from_numpy(obj.signed_values(u.numpy())['vector'].copy())
                    j=torch.from_numpy(obj.signed_J(u.numpy(),obj.jacobian).copy())
                    assert torch.allclose(reference,actual,atol=cfg['independent_derivative_atol'],rtol=cfg['independent_derivative_rtol'])
                    assert torch.allclose(rJ,j,atol=cfg['independent_derivative_atol'],rtol=cfg['independent_derivative_rtol'])
                    error=float(torch.max(torch.abs(rJ-j)));maximum=max(maximum,error);errors.append(error)
                    check_endpoint(obj,u.numpy(),names,v+head+str(n))
                    names.extend(v+head+str(n)+'_'+s for s in ('independent_joint_full_graph','all2305_columns_autograd','independent_risk_endpoints'))
                assert snapshot(l).fingerprint()==snap and obj.native.calls==obj.native_calls_before
                independent_controls(obj,names,v+head)
                names.extend(v+head+'_'+s for s in ('independent_selection_ranking','independent_row_and_implication_map','live_state_preserved'))
                cases.append(dict(variant=v,head=head,target=obj.selected_target,ranking=ranking,J_errors=errors,states=4))
        # No error targets: retain the complete old constraint problem.
        l,b,m,t,d,z,oldloss=independent_fixture('B6','zero',read(BASE/'configs/stage8c4n.json'))
        for i,meta in enumerate(m):
            legal=[j for j,ok in enumerate(meta['mask']) if ok]
            a=sorted(legal,key=lambda j:(-z[i,j],meta['deadlines'][meta['actions'][j]],meta['actions'][j]))[0]
            meta['guidance']=['1' if j==a else '0' for j in range(9)];b['dt'][i]=a;b['t'][i]=a
        annotate_own(b,m);oldloss=float(loss(l,t,b))
        obj=JointConstructor(l,b,m,t,d,z,oldloss,settings(),worker.initial_counts(),end,observer=Recorder(MemorySink()),
                             cell='B6_seed42_cp0',proxy_source_hash=e['bindings'][PROXY],synthetic_only=True)
        assert not obj.entry_errors and obj.target_row_count==0 and obj.selected_target is None
        assert obj.check_stored_target(z,m)['status']=='PRESERVATION_ONLY_NA';names.append('no_entry_error_preserves_problem_without_fake_target')
        # Identical action inputs make positive strict margins impossible for this fixed witness.
        l,b,m,t,d,z,oldloss=independent_fixture('B6','zero',read(BASE/'configs/stage8c4n.json'))
        b['dx'].zero_();b['x'].zero_();annotate_own(b,m)
        obj=JointConstructor(l,b,m,t,d,z,oldloss,settings(),worker.initial_counts(),end,observer=Recorder(MemorySink()),
                             cell='B6_seed42_cp0',proxy_source_hash=e['bindings'][PROXY],synthetic_only=True)
        assert obj.selected_target['infinite_score'] and obj.check_stored_target(z,m)['status']=='REJECT_STORED_TARGET'
        names.append('identical_inputs_zero_derivative_does_not_fake_feasibility')
    assert kernel().calls==0 and torch.equal(rng,torch.random.get_rng_state())
    names.extend(('zero_compiled_calls','global_RNG_preserved','all_original_final_gates_remain_inherited'))
    verify(primary['bindings'],primary['external']);limits(end)
    write_at(OUT,'review.json',dict(passed=True,checks=len(names),names=names,cases=cases,maximum_independent_J_error=maximum,
                                  independent_full_graph_and_selection=True,all_parameter_columns=2305,
                                  shared_Decimal_exp_kernel=True,synthetic_only=True,research_executed=False,seconds=monotonic()-begin))

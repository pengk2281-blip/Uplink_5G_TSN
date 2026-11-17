"""Own layout oracle and frozen independent graph; no primary fixtures/layout import."""
import hashlib
import json
from fractions import Fraction as F
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
import scipy.optimize as optimize
import scipy.optimize._slsqp_py as py
from .common import *
from .constructor import RepresentationConstructor
from . import bridge
from ..mainline_behavior_repair_trial_v1 import constructor as original
from ..mainline_behavior_repair_trial_v1 import worker as old
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_behavior_repair_stream_v1.review import independent_fixture, graph
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder, MemorySink
from ..mainline_behavior_repair_timed_trial_v1.event_review import parse_events
from ..mainline_behavior_repair_append_trial_v1.audit import audit_cell


def denied(*a, **k): raise AssertionError('real optimizer/backend/checkpoint/update forbidden')


def own_map(meta, baseline):
    n_w = 0; es = []; hs = []; single = {}; descriptions = []
    for i,m in enumerate(meta):
        legal = [j for j,v in enumerate(m['mask']) if v]
        score = {j:F(m['guidance'][j]) for j in legal}; top = max(score.values())
        regret = {j:top-score[j] for j in legal}
        if max(regret.values()) == min(regret.values()): continue
        winner = sorted(legal,key=lambda j:(-float(baseline[i,j]),m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))[0]
        n_w += sum(regret[j] > regret[winner] for j in legal)
        if m['critical']:
            es.append(i)
            if max(regret.values())>F(1,20) and min(regret.values())<=F(1,20):hs.append(i)
        positive = [(j,r) for j,r in regret.items() if r != 0]
        if i in hs and len(positive)==1:single[i]=positive[0]
        descriptions.append(i)
    ei={i:n_w+j for j,i in enumerate(es)};hi={i:n_w+len(es)+j for j,i in enumerate(hs)}
    rows=n_w+len(es)+len(hs)+3;relations=[]
    for i in descriptions:
        if i not in single:continue
        action,r=single[i];m=meta[i]
        relations.append(dict(global_index=i,config=m['config'],record_index=m['record_index'],input_hash=m['input_hash'],
                         expected_row=ei[i],retained_high_row=hi[i],bad_action=action,exact_regret=str(r),rule='single_bad_implication'))
    omitted={r['expected_row'] for r in relations}
    return rows,sorted(set(range(rows))-omitted),relations


def annotate_own(b, meta):
    for i,m in enumerate(meta):
        value=dict(features=b['dx'][i].tolist(),mask=m['mask'],target=int(b['dt'][i]),weight=float(b['dw'][i]))
        token=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        m.update(global_index=i,config='independent-synthetic-only',record_index=i,input_hash=token,synthetic_only=True,
                 features=value['features'],h_mask=m['mask'],last=False,retry=False,region='synthetic')


def main():
    start=monotonic();cfg=read(PLAN);end=start+cfg['review_seconds'];entry=read(OUT/'entry.json')
    primary=read(OUT/'primary_manifest.json');verify(primary['bindings'],primary['external'])
    actual=read(OUT/'implementation_checks.json');assert actual['passed'] and not (OUT/'implementation_failure.json').exists()
    names=[];records=[];max_error=0.;rng=torch.random.get_rng_state().clone();torch.set_num_threads(1)
    with patch.object(optimize,'minimize',side_effect=denied) as solver,patch.object(original,'minimize',side_effect=denied),\
         patch.object(py,'slsqp',side_effect=denied) as backend,patch('torch.load',side_effect=denied) as load,\
         patch.object(torch.optim.Adam,'step',side_effect=denied),patch.object(old.Learner,'update',side_effect=denied),patch('torch.save',side_effect=denied):
        for variant in cfg['variants']:
            for head in cfg['head_modes']:
                deadline(end)
                l,b,meta,theta,delta,baseline,loss=independent_fixture(variant,head,read(ROOT/cfg['learning_config']))
                annotate_own(b,meta);before=snapshot(l).fingerprint();cnt=old.initial_counts();obs=Recorder(MemorySink())
                obj=RepresentationConstructor(l,b,meta,theta,delta,baseline,loss,settings(),cnt,end,observer=obs,
                        cell=f'{variant}_seed42_cp0',proxy_source_hash=entry['bindings'][bridge.PROXY_PATH],synthetic_only=True)
                rows,ids,relations=own_map(meta,baseline)
                assert rows==obj.m and ids==obj.plan['retained_row_ids'] and relations==obj.plan['relations']
                label=variant+'_'+head;names.append(label+'_all_rows_and_relations_independently_rebuilt')
                points=[torch.tensor(obj.start.copy()),torch.tensor(obj.start.copy())*.5];points[1][100]=.007
                errors=[]
                for at,p in enumerate(points):
                    fn=lambda u:graph(l,b,meta,theta,obj.radius,u,loss,baseline)
                    expected=fn(p).detach();calculated=torch.tensor(obj.values(p.numpy())['constraints'])
                    assert torch.allclose(expected,calculated,atol=cfg['independent_derivative_atol'],rtol=cfg['independent_derivative_rtol'])
                    J=torch.autograd.functional.jacobian(fn,p);computed=torch.tensor(obj.jacobian(p.numpy()))
                    assert torch.allclose(J,computed,atol=cfg['independent_derivative_atol'],rtol=cfg['independent_derivative_rtol'])
                    e=float(torch.max(torch.abs(J-computed)));max_error=max(max_error,e);errors.append(e)
                    projected_v=obj.represented_values(p.numpy(),lambda u:obj.values(u)['constraints'])
                    projected_J=obj.represented_J(p.numpy(),obj.jacobian)
                    assert projected_v.tobytes()==calculated.numpy()[ids].tobytes()
                    assert projected_J.tobytes()==computed.numpy()[ids].tobytes()
                    for suffix in ['full_values_independent_graph','all_full_J_autograd','represented_exact_slice_all_columns']:
                        names.append(label+'_point'+str(at)+'_'+suffix)
                assert snapshot(l).fingerprint()==before;names.append(label+'_full_payload_unchanged')
                original_basis=obj.source_binding;b['dw'][0]+=1
                try:obj.represented_values(obj.start,lambda u:obj.values(u)['constraints'])
                except ValueError:pass
                else:raise AssertionError('independent batch mutation accepted')
                b['dw'][0]-=1;assert obj.basis_hash()==original_basis
                names.append(label+'_batch_change_rejected_before_callback')
                # A bad exact tie cannot be certified merely by a zero witness margin.
                if variant=='B4' and head=='zero':
                    from ..mainline_behavior_repair_design_v1.numeric_spec import greedy
                    a,r=greedy([0.,0.],['1','0'],[True,True],[(2,'a'),(1,'b')])
                    assert a==1 and r==1;names.append('exact_tie_deadline_rule_can_choose_bad_action_full_certificate_required')
                records.append(dict(variant=variant,head=head,states=len(meta),full_rows=rows,represented_rows=len(ids),
                                    independently_rebuilt_relations=relations,J_errors=errors))
        assert solver.call_count==backend.call_count==load.call_count==0
    names.append('real_solver_backend_checkpoint_blocked')
    # Reconstruct every stored primary context journal with the frozen independent event/state parser.
    for context in actual['contexts']:
        mode=context['mode'];out=OUT/'synthetic_context'/mode;normal=mode not in ('integrity','backend_exception')
        reviewed=audit_cell(out,'B4_seed42_cp0',normal)
        if normal:
            c=read(out/'cells/B4_seed42_cp0.json');s=read(out/'screen/B4_seed42_cp0.json')
            assert c['representation_screen']==s
            if mode=='reject':assert s['raw_solver']['success'] and not c['solver']['success'] and c['finite'] is None
            if mode=='pass':assert c['finite']['states']==4 and c['eligibility_before_independent_review']=='REJECT_FULL_CERTIFICATE'
            if mode=='nonconvergence':assert not s['raw_solver']['success'] and c['finite'] is None
            if mode!='nonconvergence':
                with np.load(out/'screen/B4_seed42_cp0.npz',allow_pickle=False) as archive:
                    full=archive['full_proxy'];x=archive['raw_final_x']
                wanted='FULL_PROXY_PASS' if np.all(full>=0) else 'REJECT_FULL_PROXY'
                assert wanted==s['full_proxy_status'] and len(x)==2305
            names.extend([mode+'_raw_solver_and_proposal_gate_separate',mode+'_original_certificate_scope_and_screen_archive'])
        else:assert reviewed['counts_are_lower_bounds'] and not (out/'cells/B4_seed42_cp0.json').exists()
        names.append(mode+'_whole_journal_independently_linked')
    for case in actual['cases']:
        p=case['plan'];m=p['original_rows'];ids=p['retained_row_ids'];omitted={r['expected_row'] for r in p['relations']}
        assert ids==sorted(set(range(m))-omitted)
        assert len(ids)==p['represented_rows'] and all(k in ids for k in range(m-3,m))
        for r in p['relations']:assert r['retained_high_row'] in ids and F(r['exact_regret'])>F(1,20)
        names.append(case['variant']+'_'+case['head']+'_saved_primary_mapping_and_final_rows')
    assert torch.equal(rng,torch.random.get_rng_state());names.append('global_torch_RNG_preserved')
    assert not RUN.exists();names.append('no_research_run_registered')
    verify(primary['bindings'],primary['external']);deadline(end)
    result=dict(passed=True,checks=len(names),names=names,cases=records,maximum_independent_J_error=max_error,
                own_fixture_and_layout=True,independent_full_J_autograd=True,research_solver_calls=0,research_checkpoint_reads=0,
                research_parameter_points=0,research_updates=0,seconds=monotonic()-start,
                limitations='Synthetic arrays/controlled fake optimizer branches only; no actual finite research certificate or runtime gain')
    write_at(OUT,'independent_review.json',result)
    print(dict(passed=True,checks=len(names),maximum_independent_J_error=max_error,research_solver_calls=0))


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write_at(OUT,'review_failure.json',dict(type=type(e).__name__,error=str(e)));raise

"""Independent fixture/graph and scalar endpoint checks; no primary math reuse."""
from collections import Counter
from decimal import Context,Decimal,ROUND_FLOOR,ROUND_CEILING
from fractions import Fraction as F
from time import monotonic
from unittest.mock import patch
import math
import numpy as np
import torch
from .common import *
from .constructor import SignedConstructor
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_behavior_repair_stream_v1.review import independent_fixture,graph as original_graph,independent_forward
from ..mainline_constraint_representation_adapter_v1.review import own_map,annotate_own
from ..mainline_behavior_repair_trial_v1.review import directions,intervals,scalar
from ..mainline_boundary_attribution.run import calculate as independent_objective
from ..mainline_behavior_repair_append_trial_v1.audit import audit_cell
from ..mainline_stored_risk_diagnostic_v1.common import rows
from .checks import denied

def independent_layout(meta,baseline):
    witnesses=0;expected=[];high=[]
    for i,m in enumerate(meta):
        legal=[j for j,v in enumerate(m['mask']) if v];g={j:F(m['guidance'][j]) for j in legal};top=max(g.values());rr={j:top-g[j] for j in legal}
        if len(set(rr.values()))<2:continue
        a=min(legal,key=lambda j:(-float(baseline[i,j]),m['deadlines'][m['actions'][j]],m['actions'][j]))
        witnesses+=sum(rr[j]>rr[a] for j in legal)
        if m['critical']:
            expected.append(i)
            if min(rr.values())<=F(1,20)<max(rr.values()):high.append(i)
    return witnesses,expected,high

def graph(l,b,m,t,r,u,oldloss,baseline):
    original=original_graph(l,b,m,t,r,u,oldloss,baseline);nw,es,hs=independent_layout(m,baseline)
    z=independent_forward(l,t+r*u,b['dx'],b['dp'],b['dm']);p=z.softmax(-1);p0=torch.tensor(baseline).softmax(-1)
    values=[]
    for kind,ids in [('expected',es),('high',hs)]:
        for i in ids:
            legal=[j for j,ok in enumerate(m[i]['mask']) if ok];gg={j:F(m[i]['guidance'][j]) for j in legal};top=max(gg.values())
            a=torch.tensor([float(top-gg[j]) if kind=='expected' else float(top-gg[j]>F(1,20)) for j in legal],dtype=torch.float64)
            values.append((p0[i,legal]*a).sum()-(p[i,legal]*a).sum())
    return torch.cat((original[:nw],torch.stack(values),original[-3:]))

def check_endpoint(obj,u,names,label):
    payload=obj.signed_values(u);lower=obj.signed_layout;data=payload['detail'];expected=[];at=len(lower['witness'])
    cache={}
    for kind in ('expected','high'):
        for i,k in lower[kind]:
            m=obj.meta[i];d=data[at-len(lower['witness'])]
            if i not in cache:cache[i]=directions(obj.old[i],payload['logits'][i],m)
            own=cache[i][kind];assert own==d['status']
            if own=='IDENTITY':lo=hi=Decimal(0)
            else:
                precision=d['precision'];b=intervals(obj.old[i],m,precision)[kind];a=intervals(payload['logits'][i],m,precision)[kind]
                lo=Context(prec=precision,rounding=ROUND_FLOOR).subtract(b[0],a[1]);hi=Context(prec=precision,rounding=ROUND_CEILING).subtract(b[1],a[0])
            x=float(lo)
            if F(x)>F(lo):x=math.nextafter(x,-math.inf)
            assert F(d['lower'])==F(lo) and F(d['upper'])==F(hi) and d['value']==x==payload['vector'][at]
            if own=='CERTIFIED_INCREASE':assert x<0
            at+=1
    assert at+3==obj.m;names.append(label+'_signed_endpoint_all_probability_rows')

def review_context(mode,names):
    out=OUT/'synthetic_context'/mode;cell=cells()[0];j=audit_cell(out,cell,mode!='exception')
    if mode=='exception':
        assert not (out/'cells'/f'{cell}.json').exists();names.append(mode+'_partial_journal_not_full_certificate');return
    r=read(out/'cells'/f'{cell}.json');screen=r['representation_screen'];sg=r['signed_risk_screen'];native=read(out/'signed'/f'{cell}.json')
    assert native['native_calls']==0 and r['original_live_hash_before']==r['original_live_hash_after']
    if mode=='signed_reject':assert screen['raw_solver']['success'] and screen['full_proxy_status']=='FULL_PROXY_PASS' and sg['status']=='REJECT_SIGNED_FULL' and not r['solver']['success'] and r['finite'] is None
    if mode=='old_reject':assert screen['full_proxy_status']=='REJECT_FULL_PROXY' and r['finite'] is None
    if mode=='nonconvergence':assert not screen['raw_solver']['success'] and r['finite'] is None
    if mode=='pass':
        with np.load(out/'context_inputs.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
        source=read(out/'context_metadata.json');meta=source['metadata'];finite=r['finite'];assert finite['states']==len(meta)==4
        with np.load(out/'signed'/f'{cell}.npz',allow_pickle=False) as z:p={k:z[k].copy() for k in z.files}
        with torch.random.fork_rng():l=worker.Learner('B4',42,source['learning_config'])
        b={k:torch.tensor(v) for k,v in a.items() if k not in ('theta','delta','baseline','lam')};b['lam']=float(a['lam'])
        old=a['baseline'];new=p['logits'];bw=torch.tensor(old).softmax(-1).numpy();aw=p['weights'];rows_read=rows(out/'states'/f'{cell}.jsonl.gz')
        assert len(rows_read)==4;tot=Counter();gb=ga=bb=ba=F(0)
        ctxlo=Context(prec=160,rounding=ROUND_FLOOR);ctxhi=Context(prec=160,rounding=ROUND_CEILING);ol=ou=nl=nu=Decimal(0)
        for i,(m,row) in enumerate(zip(meta,rows_read)):
            ab,rb,eb,hb=scalar(old[i],bw[i],m);aa,ra,ea,ha=scalar(new[i],aw[i],m);dd=directions(old[i],new[i],m)
            assert (ab,aa,str(rb),str(ra))==(row['before_action'],row['after_action'],row['before_regret'],row['after_regret'])
            assert all(dd[k]==row['sampling'][k]['status'] for k in dd)
            assert row['binary_before']==dict(expected=str(eb),high=str(hb)) and row['binary_after']==dict(expected=str(ea),high=str(ha))
            tot['greedy_regression']+=ra>rb;tot['corrected']+=rb>0 and ra==0
            tot['mask_errors']+=not m['mask'][aa];tot['H_errors']+=not m['h_mask'][aa];tot['last_errors']+=bool(m['last']) and not m['h_mask'][aa];tot['retry_errors']+=bool(m['retry']) and not m['h_mask'][aa]
            if m['critical']:
                tot['expected_increase']+=dd['expected']=='CERTIFIED_INCREASE';tot['high_increase']+=dd['high']=='CERTIFIED_INCREASE';tot['unresolved']+=any(v=='UNRESOLVED_REJECT' for v in dd.values())
                tot['binary_expected_increase']+=ea>eb;tot['binary_high_increase']+=ha>hb
            if rb>0:
                gb+=rb;ga+=ra;bb+=eb;ba+=ea;biv=intervals(old[i],m,160)['expected'];aiv=intervals(new[i],m,160)['expected']
                ol=ctxlo.add(ol,biv[0]);ou=ctxhi.add(ou,biv[1]);nl=ctxlo.add(nl,aiv[0]);nu=ctxhi.add(nu,aiv[1])
        for k,v in finite['counts'].items():assert tot[k]==v
        assert str(gb)==finite['entry_greedy_regret_before'] and str(ga)==finite['entry_greedy_regret_after']
        assert str(bb)==finite['entry_binary_expected_before'] and str(ba)==finite['entry_binary_expected_after']
        assert [[str(ol),str(ou)],[str(nl),str(nu)]]==finite['entry_ideal_expected']['160']
        actual2=sum(((F(float(x))-F(float(y)))**2 for x,y in zip(p['stored_parameters'],a['theta'])),F(0));original2=sum((F(float(x))**2 for x in a['delta']),F(0))
        assert (original2/400<=actual2<=original2)==finite['norm_safe']
        with torch.no_grad():
            before=float(independent_objective(l,b,'B4',l.config,torch.tensor(a['theta']))['total'])
            after=float(independent_objective(l,b,'B4',l.config,torch.tensor(p['stored_parameters']))['total'])
        assert before==finite['policy_objective_before'] and after==finite['policy_objective_after'] and (before>=after)==finite['objectives_safe']
        unsafe=any(tot[k] for k in ('greedy_regression','mask_errors','H_errors','last_errors','retry_errors','expected_increase','high_increase','binary_expected_increase','binary_high_increase'))
        status='UNSAFE' if unsafe or not finite['norm_safe'] or before<after else 'UNRESOLVED' if tot['unresolved'] else 'SAFE_NO_PROGRESS' if not(nu<ol and ba<bb) else 'SAFE_CORRECTION' if tot['corrected'] and ga<gb else 'SAFE_PROGRESS'
        assert status==r['status']==finite['status'];names.append('four_state_actual_certificate_independently_recomputed_not_7680')
    names.extend(mode+'_'+x for x in ('dual_gate_order_and_zero_backend','full_journal_and_live_snapshot'))

def main(dry=False):
    start=monotonic();cfg=read(PLAN);end=start+cfg['review_seconds'];torch.set_num_threads(1)
    entry=read(ROOT/cfg['parent']) if dry else read(OUT/'entry.json');names=[];rng=torch.random.get_rng_state().clone();records=[];maximum=0.
    if not dry:
        primary=read(OUT/'primary_manifest.json');verify(primary['bindings'],primary['external']);assert read(OUT/'implementation_checks.json')['passed']
    with patch('torch.load',side_effect=denied),patch('torch.save',side_effect=denied),patch.object(torch.optim.Adam,'step',side_effect=denied),patch.object(worker.Learner,'update',side_effect=denied):
        for v in cfg['variants']:
            for h in cfg['head_modes']:
                l,b,m,t,d,z,loss=independent_fixture(v,h,read(ROOT/cfg['learning_config']));annotate_own(b,m);before=snapshot(l).fingerprint()
                obs=Recorder(MemorySink());count=worker.initial_counts();obj=SignedConstructor(l,b,m,t,d,z,loss,settings(),count,end,observer=obs,cell=f'{v}_seed42_cp0',
                    proxy_source_hash=entry['bindings']['r20_6g_tsn/research/mainline_behavior_repair_trial_v1/constructor.py'],synthetic_only=True)
                nw,es,hs=independent_layout(m,z);full,ids,relations=own_map(m,z)
                assert obj.m==full and obj.ids.tolist()==ids and obj.plan['relations']==relations;names.append(v+h+'_independent_layout')
                pp=[torch.tensor(obj.start.copy()),torch.tensor(obj.start.copy())*.5];pp[1][100]=.007;errors=[]
                for n,u in enumerate(pp):
                    f=lambda x:graph(l,b,m,t,obj.radius,x,loss,z);reference=f(u).detach();expectedJ=torch.autograd.functional.jacobian(f,u)
                    computedJ=torch.tensor(obj.signed_J(u.numpy(),obj.jacobian).copy());values=torch.tensor(obj.signed_values(u.numpy())['vector'].copy())
                    assert torch.allclose(reference,values,atol=cfg['independent_derivative_atol'],rtol=cfg['independent_derivative_rtol'])
                    assert torch.allclose(expectedJ,computedJ,atol=cfg['independent_derivative_atol'],rtol=cfg['independent_derivative_rtol'])
                    error=float(torch.max(torch.abs(expectedJ-computedJ)));errors.append(error);maximum=max(maximum,error)
                    check_endpoint(obj,u.numpy(),names,v+h+str(n))
                    names.extend(v+h+str(n)+'_'+x for x in ('all_full_rows_independent_graph','all2305_columns_autograd'))
                assert snapshot(l).fingerprint()==before and obj.native.calls==obj.native_calls_before
                names.append(v+h+'_payload_preserved_zero_numeric_backend');records.append(dict(variant=v,head=h,states=len(m),parameters=2305,full_rows=full,J_errors=errors))
        if not dry:
            for mode in ('nonconvergence','old_reject','signed_reject','pass','exception'):review_context(mode,names)
    assert torch.equal(rng,torch.random.get_rng_state());names.append('global_RNG_preserved');assert not RUN.exists();names.append('no_research_trial_registered')
    result=dict(passed=True,checks=len(names),names=names,cases=records,maximum_independent_J_error=maximum,
        independent_fixture_graph_autograd_and_endpoint=True,shared_Decimal_exp_kernel=True,reused_independent_certificate_scalar=True,
        research_solver_calls=0,compiled_numeric_calls=0,research_checkpoint_reads=0,research_forwards=0,research_parameter_points=0,
        synthetic_only=True,seconds=monotonic()-start,reliable_correction_verified=False)
    if not dry:
        check_limits(end);verify(primary['bindings'],primary['external']);deadline(end);write_at(OUT,'independent_review.json',result)
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--dry',action='store_true');a=p.parse_args();r=main(a.dry);print(dict(passed=True,checks=r['checks'],maximum_J_error=r['maximum_independent_J_error'],seconds=r['seconds']))

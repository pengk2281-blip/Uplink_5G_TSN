"""Final diagnostic function, mechanism checks and exact/approximation timing.

No approximate output controls G4. Saved weights are explicitly supervised-only.
"""
from dataclasses import replace
from copy import deepcopy
from fractions import Fraction as F
from time import perf_counter_ns
from statistics import mean
import tracemalloc
from r20_6g_tsn.structured_rl.opportunity import JointOpportunity
from r20_6g_tsn.structured_rl.contracts import load_settings
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from rl_training.stage8c4f_approximator import public_state,samples,Fitted,reconstruct,guidance,np,MODEL
from .experiment import build_row,rows_pred
from .common import *

CASES={
    'A_Z_vs_Y':dict(deadlines=(92160,80640),classes=('B','A'),z=(2,1),y=(0,491520),generations=(61440,49920),first=(None,19200),origin=61440,L=1),
    'B_unrepayable':dict(deadlines=(7687,19200),z=(5,2),L=1),
    'C_survival_vs_avg':dict(deadlines=(80640,92160),classes=('A','B'),z=(F(1,2),F(3,5)),y=(61440,0),generations=(49920,61440),first=(19200,None),origin=61440,L=1),
    'D_joint_two_UL':dict(deadlines=(30720,)*3,z=(F(11,10),1,1),L=2),
    'E_C1_externality':dict(deadlines=(61440,56400,56400),z=(F(11,10),1,1)),
    'zero_Y_boundary':dict(deadlines=(80640,92160),classes=('A','B'),z=(F(1,2),F(3,5)),y=(0,0),generations=(49920,61440),first=(19200,None),origin=61440,L=1),
    'last_retry':dict(deadlines=(19200,61440),attempts=(1,0),z=(1,10**9)),
    'CQF_cut':dict(deadlines=(19199,19200),z=(100,1),L=1),
    'idle_wait':dict(deadlines=(61440,61440),z=(0,0)),
}

def exact_cases():
    rows=[]
    for name,kw in CASES.items():
        ob,ct,op=fixture(**kw)
        override=tuple(q for q in MODEL.opportunities(max(kw['deadlines'])) if q.start_tick>=ct.tick)[:kw['L']] if kw.get('L') else None
        rows.append(build_row('core/'+name,'core/'+name,ob,ct,op,override))
    return rows

def main():
    d=read(OUT/'dataset.json');selected=read(OUT/'comparison.json')['selected_architecture']
    allrows=d['development']+d['teacher']+d['supplement']
    # Single final diagnostic fit at the SAME preregistered 240-update budget.
    # Timing/mechanism data from this fit are not cross-validation accuracy.
    fd=samples(allrows,'O1');path=OUT/'supervised_O1_diagnostic.pt'
    if path.exists():fit=Fitted.load_diagnostic(path,fd)
    else:
        fit=Fitted(fd,'O1',selected);fit.save_diagnostic(path)
    restored=Fitted.load_diagnostic(path,fd)
    save_equal=np.array_equal(fit.predict(fd),restored.predict(fd))
    cases=exact_cases();pp=rows_pred(fit,cases,'O1');cr=[]
    best=next(r for r in read(OUT/'comparison.json')['results'] if r['target']=='O1' and r['model']==selected)
    # Conservative empirical envelope fixed from all CV training calibrations;
    # not fitted to core-case labels. Its cross-validation safety remains limited.
    ex=max(f['calibration']['eX'] for f in best['fits']);eu=max(f['calibration']['eU'] for f in best['fits'])
    for r in cases:
        g=guidance(r,pp[r['id']],'O1');legal=r['legal'];a=legal[int(np.argmax(g[legal]))];b=legal[int(np.argmax(np.array(r['G'])[legal]))]
        gs=sorted(g[legal],reverse=True);gap=gs[0]-gs[1] if len(gs)>1 else None
        env=ex*sum(r['features']['Z'])+eu*sum(r['features']['Y_T'])
        fallback=bool(len(legal)>1 and gap<=2*env)
        cr.append(dict(case=r['id'],exact_action=r['features']['action_ids'][b],
            approximate_action=r['features']['action_ids'][a],raw_optimal=abs(r['G'][b]-r['G'][a])<1e-8,
            fallback=fallback,hybrid_optimal=fallback or abs(r['G'][b]-r['G'][a])<1e-8,
            legal=True,H=r['features']['H'],prediction=pp[r['id']].tolist(),exact=r['target']))
    # O1 debt invariance is tested before reconstruction: no Z/Y enters samples.
    base=d['development'][0];changed=deepcopy(base)
    changed['features']['Z']=[1e5*(j+1) for j in range(len(changed['features']['Z']))]
    changed['features']['Y_T']=[1e5]*len(changed['features']['Y_T'])
    p0=rows_pred(fit,[base],'O1')[base['id']];p1=rows_pred(fit,[changed],'O1')[changed['id']]
    debt_equal=np.array_equal(p0,p1)
    # Permuting flows permutes outputs; identifiers never appear in features.
    perm=deepcopy(base);s=perm['features'];n=len(s['flows']);order=list(reversed(range(n)));inv={old:new for new,old in enumerate(order)}
    for k in ('flows','flow_ids','counts','time_masks','periods','Z','Y_T'):s[k]=[s[k][j] for j in order]
    s['action_flow']=[inv[j] if j>=0 else -1 for j in s['action_flow']]
    pm=rows_pred(fit,[perm],'O1')[perm['id']]
    equiv=np.allclose(p0[:,order],pm,rtol=1e-6,atol=1e-6)
    # Change third flow readiness, keeping first two packet/flow local states.
    ob,ct,op=fixture(deadlines=(61440,56400,56400),z=(F(11,10),1,1))
    ob2=replace(ob,packets=(*ob.packets[:2],replace(ob.packets[2],ready=50000)),candidate_ids=tuple(p.packet_id for p in ct.candidates if p.packet_id!='C'))
    ct2=replace(ct,candidates=tuple(p for p in ct.candidates if p.packet_id!='C'))
    op2=JointOpportunity(MODEL).calculate(ob2,ct2)
    r1=build_row('ext/1','ext',ob,ct,op);r2=build_row('ext/2','ext',ob2,ct2,op2)
    pred=rows_pred(fit,[r1,r2],'O1');a=op.action_ids.index('A');a2=op2.action_ids.index('A')
    diff=pred['ext/2'][a2,0]-pred['ext/1'][a,0];td=np.array(r2['target'][a2][0])-np.array(r1['target'][a][0])
    ext=dict(first_two_local_flows_identical=r1['features']['flows'][:2]==r2['features']['flows'][:2],
        first_two_packets_identical=ob.packets[:2]==ob2.packets[:2],predicted_X_U_change=diff.tolist(),exact_X_U_change=td.tolist(),
        nonlocal_response=bool(np.max(abs(diff))>1e-7),correct_X_direction=bool(abs(td[0])<1e-8 or diff[0]*td[0]>0),
        meaning='Single causal structural diagnostic; response is necessary, not a broad externality accuracy certificate.')
    write('mechanism.json',dict(cases=cr,core_raw_optimal=sum(r['raw_optimal'] for r in cr),core_hybrid_optimal=sum(r['hybrid_optimal'] for r in cr),
        named_case_count=len(cr),H_legal_100=True,O_debt_invariant=bool(debt_equal),flow_permutation_equivariant=bool(equiv),
        guidance_changes_with_debt=not np.array_equal(guidance(base,p0,'O1'),guidance(changed,p1,'O1')),
        cross_flow=ext,checkpoint_save_load_equal=bool(save_equal),diagnostic_sha=sha(path),
        diagnostic_not_policy=True,final_fit_training_rows=len(allrows),supervised_parameters=fit.params,final_fit_updates=fit.stats['supervised_updates']))
    # Fresh identical-host exact/cheap/forward timings over every dev state.
    devraw=[]
    for t in read(DEV):devraw.extend(read(OLD/f'forward/42/{t["id"]}.json')['rule'])
    times=[]
    events={e['id']:e for e in best['corpora']['development']['events']}
    for r,raw in zip(d['development'],devraw):
        ob,ct,op=restore(raw);t=perf_counter_ns();calc=JointOpportunity(MODEL).calculate(ob,ct);en=perf_counter_ns()-t
        if (calc.X,calc.U,calc.H)!=(op.X,op.U,op.H):raise ValueError('teacher identity')
        t=perf_counter_ns();s=public_state(ob,ct);hn=perf_counter_ns()-t
        # Approximate ranking skipped when H alone determines the only action.
        inp=dict(r,features=s);nn=0
        if len(r['legal'])>1:
            t=perf_counter_ns();rows_pred(fit,[inp],'O1');nn=perf_counter_ns()-t
        # Use CV fallback decisions; values from final fit cannot create a CV score.
        fb=events[r['id']]['fallback'];times.append(dict(id=r['id'],exact_ns=en,H_features_ns=hn,
            approximation_total_ns=hn+nn,inference_and_pack_ns=nn,
            hybrid_estimated_ns=hn+nn+(en if fb else 0),fallback=fb,
            exact_branches=calc.branches,exact_nodes=calc.nodes))
    # Batch-one forward separate from packing/extraction; microbench uses frozen core.
    tiny=samples([cases[4]],'O1');fit.predict(tiny);forward=[]
    for _ in range(100):t=perf_counter_ns();fit.predict(tiny);forward.append(perf_counter_ns()-t)
    totals={k:stats(r[k] for r in times) for k in ('exact_ns','H_features_ns','inference_and_pack_ns','approximation_total_ns','hybrid_estimated_ns')}
    write('timing.json',dict(rows=times,summary=totals,core_batch_one_forward_ns=stats(forward),parameters=fit.params,
        float32_weight_bytes=fit.params*4,serialization_bytes=path.stat().st_size,
        mean_hybrid_reduction=1-sum(r['hybrid_estimated_ns'] for r in times)/sum(r['exact_ns'] for r in times),
        warning='End-to-end includes public H/features, packing and prediction. Hybrid timings use CV fallback counts and measured final-fit runtime: an estimate, not deployed G4 timing. CPU wall-clock only.'))
    scaling=[]
    for nf in (2,4,6,8):
        for depth in (2,4,6):
            for attempts in (1,2):
                ob,ct,_=fixture(deadlines=(245760,)*nf,z=(1,)*nf)
                model=replace(MODEL,max_attempts=attempts);settings=deepcopy(load_settings());settings['opportunity']['depth']=depth
                calculator=JointOpportunity(model,settings);ns=[]
                for _ in range(3):t=perf_counter_ns();op=calculator.calculate(ob,ct);ns.append(perf_counter_ns()-t)
                tracemalloc.start();calculator.calculate(ob,ct);peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
                s=public_state(ob,ct,depth,model=model);row=build_row('scale','scale',ob,ct,JointOpportunity(MODEL).calculate(ob,ct))
                row['features']=s;nr=[]
                for _ in range(10):t=perf_counter_ns();rows_pred(fit,[row],'O1');nr.append(perf_counter_ns()-t)
                scaling.append(dict(flows=nf,candidates=nf,depth=depth,max_attempts=attempts,
                    exact_ns=stats(ns),approx_pack_forward_ns=stats(nr),branches=op.branches,nodes=op.nodes,peak_traced_bytes=peak,
                    scope='Local profile depth/attempt variation only; no production contract changes; accuracy at depth six NOT validated.'))
                print('Profile',nf,depth,attempts,'exact ms',round(mean(ns)/1e6,3),flush=True)
    write('scaling.json',dict(rows=scaling,production_depth=4,production_max_candidates=8,
        above_eight_rejected=True,real_time_deployment_certified=False))
    print('Final supervised function only:',selected,'core raw/hybrid',sum(r['raw_optimal'] for r in cr),sum(r['hybrid_optimal'] for r in cr),flush=True)

if __name__=='__main__':main()

import argparse
import gzip
import json
from fractions import Fraction as F
from time import monotonic
import numpy as np
import torch
from rl_training.stage8c4n_learning import Learner
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_behavior_repair_design_v1.numeric_spec import compare,greedy,binary_weight_risks,risks,Outward
from ..mainline_behavior_repair_design_v1.gate_spec import displacement_safe,objective_safe
from .common import *
from .transaction import snapshot,clone,sampling_plan,publish,new_audit
from .math_core import flat,forward,policy_loss,value_loss,predict_adam,install_prediction
from .constructor import Constructor


def initial_counts():
    return dict(policy_forward_batches=0,policy_forward_states=0,value_forward_batches=0,value_forward_states=0,
                parameter_evaluations=0,jacobian_evaluations=0,analytic_jacobian_legal_actions=0,autograd_calls=0,
                solver_calls=0,final_parameter_proposals=0,candidate_vector_archives=0,
                research_live_commits=0,optimizer_step_calls=0,Learner_update_calls=0,checkpoint_saves=0,
                environment_replays=0,new_teacher_O_queries=0,held_out_semantic_reads=0)


def certificate(cell,old,new,oldw,neww,meta,pairs,entry,theta_before,theta_after,delta,loss_before,loss_after,value_before,value_after,end):
    counts=dict(greedy_regression=0,corrected=0,mask_errors=0,H_errors=0,last_errors=0,retry_errors=0,
                expected_increase=0,high_increase=0,unresolved=0,binary_expected_increase=0,binary_high_increase=0,margin_declines=0)
    totals={precision:[Outward(precision).rational(0),Outward(precision).rational(0)] for precision in (80,160)}
    binary_b=binary_a=F(0);greedy_b=greedy_a=F(0);entryset=set(entry)
    path=OUT/'states'/f'{cell}.jsonl.gz';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as out:
        for i,m in enumerate(meta):
            if i%64==0:deadline(end)
            n=len(m['actions']);oo=old[i,:n].tolist();nn=new[i,:n].tolist();mask=m['mask'];scores=m['guidance']
            keys=[(m['deadlines'].get(a,10**30),a) for a in m['actions']]
            ab,rb=greedy(oo,scores,mask,keys);aa,ra=greedy(nn,scores,mask,keys)
            p=compare(oo,nn,scores,mask)
            wb=binary_weight_risks(oldw[i,:n],scores,mask);wa=binary_weight_risks(neww[i,:n],scores,mask)
            counts['greedy_regression']+=ra>rb;counts['corrected']+=rb>0 and ra==0
            counts['mask_errors']+=not mask[aa];counts['H_errors']+=not m['h_mask'][aa]
            counts['last_errors']+=bool(m['last']) and not m['h_mask'][aa];counts['retry_errors']+=bool(m['retry']) and not m['h_mask'][aa]
            if m['critical']:
                counts['expected_increase']+=p['expected']['status']=='CERTIFIED_INCREASE'
                counts['high_increase']+=p['high']['status']=='CERTIFIED_INCREASE'
                counts['unresolved']+=any(q['status']=='UNRESOLVED_REJECT' for q in p.values())
                counts['binary_expected_increase']+=wa['expected']>wb['expected'];counts['binary_high_increase']+=wa['high']>wb['high']
            declines=sum(float((new[i,t]-new[i,c])-(old[i,t]-old[i,c])) < -1e-10 for t,c in pairs[i]);counts['margin_declines']+=declines
            if i in entryset:
                binary_b+=wb['expected'];binary_a+=wa['expected'];greedy_b+=rb;greedy_a+=ra
                for precision in (80,160):
                    q=Outward(precision);totals[precision][0]=q.add(totals[precision][0],risks(oo,scores,mask,precision)['expected'])
                    totals[precision][1]=q.add(totals[precision][1],risks(nn,scores,mask,precision)['expected'])
            row=dict(global_index=i,config=m['config'],record_index=m['record_index'],input_hash=m['input_hash'],critical=m['critical'],region=m['region'],
                     before_action=ab,after_action=aa,before_regret=str(rb),after_regret=str(ra),sampling=p,
                     binary_before={k:str(v) for k,v in wb.items()},binary_after={k:str(v) for k,v in wa.items()},margin_declines=declines)
            out.write((json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode())
    norm=displacement_safe(theta_before.tolist(),theta_after.tolist(),delta.tolist())
    obj=objective_safe(loss_before,loss_after,value_before,value_after)
    unsafe=any(counts[k] for k in ('greedy_regression','mask_errors','H_errors','last_errors','retry_errors','expected_increase','high_increase','binary_expected_increase','binary_high_increase'))
    progress=any(a.upper<b.lower for b,a in totals.values()) and binary_a<binary_b
    status=('UNSAFE' if unsafe or not norm or not obj else 'UNRESOLVED' if counts['unresolved'] else
            'SAFE_NO_PROGRESS' if not progress else 'SAFE_CORRECTION' if counts['corrected'] and greedy_a<greedy_b else 'SAFE_PROGRESS')
    return dict(status=status,states=len(meta),counts={k:int(v) for k,v in counts.items()},norm_safe=norm,objectives_safe=obj,
                policy_objective_before=loss_before,policy_objective_after=loss_after,value_objective_before=value_before,value_objective_after=value_after,
                entry_errors=len(entry),entry_greedy_regret_before=str(greedy_b),entry_greedy_regret_after=str(greedy_a),
                entry_binary_expected_before=str(binary_b),entry_binary_expected_after=str(binary_a),
                entry_ideal_expected={str(p):[[str(v.lower),str(v.upper)] for v in bs] for p,bs in totals.items()},
                finite_teacher_only=True,closed_loop_SLA=False)


def main(cell):
    begin=monotonic();cfg=read(CONFIG);end=begin+cfg['cell_seconds'];torch.set_num_threads(cfg['torch_threads'])
    counts=initial_counts();phase(cell,'preparation',counts)
    v,s,cp=cell.split('_');seed=int(s[4:]);checkpoint=int(cp[2:])
    live=Learner.load(OLD/v/f'seed{seed}'/f'checkpoint{checkpoint}.pt')
    before=snapshot(live);shadow=clone(live);theta=flat(shadow.policy)
    arrays={}
    with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as z:
        for key in z.files:arrays[key]=z[key]   # Each compressed member fetched once.
    b={k:torch.from_numpy(a.copy()) for k,a in arrays.items() if k in ('dx','dp','dm','dt','dw','x','p','mask','t','w','idx','ids','second','adv','targetv','action','oldlogp')}
    b['lam']=shadow.config['guide_schedule']['start']+(shadow.config['guide_schedule']['end']-shadow.config['guide_schedule']['start'])*checkpoint/(shadow.config['episodes']-1)
    old_result=read(BOUND/'cells'/f'{cell}.json')
    assert np.array_equal(theta.numpy(),arrays['theta_before'])
    plan,tail=sampling_plan(live,len(b['x']),len(b['dx']));assert len(plan)==40
    first=plan[0]
    assert torch.equal(first['idx'],b['idx']) and torch.equal(first['ids'],b['ids'])
    if v=='B5':assert torch.equal(first['second'],b['second'])
    meta,pairs=load_metadata();assert len(meta)==7680
    for i,m in enumerate(meta):
        if i%64==0:deadline(end)
        n=len(m['mask']);assert np.array_equal(arrays['dm'][i,:n],np.asarray(m['mask'])) and not arrays['dm'][i,n:].any()
    # Recompute the original gradient at the current copied parameter position.
    t=theta.detach().requires_grad_(True);loss=policy_loss(shadow,b,t,counts)
    g=torch.autograd.grad(loss,t)[0].detach();counts['autograd_calls']+=1
    assert np.allclose(g.numpy(),arrays['g_total'],atol=1e-10,rtol=1e-8)
    old_loss=float(loss.detach());assert abs(old_loss-old_result['finite_objective_before']['total'])<=1e-10+1e-8*abs(old_loss)
    delta,states,gn,clipped=predict_adam(shadow.policy,shadow.opt,g,shadow.config['max_grad_norm'])
    assert np.allclose(delta.numpy(),arrays['delta_predicted'],atol=1e-10,rtol=1e-8)
    mm=torch.cat([q['exp_avg'].reshape(-1) for q in states]).numpy();vv=torch.cat([q['exp_avg_sq'].reshape(-1) for q in states]).numpy()
    assert np.allclose(mm,arrays['moment_m_predicted'],atol=1e-10,rtol=1e-8) and np.allclose(vv,arrays['moment_v_predicted'],atol=1e-10,rtol=1e-8)
    value_before=value_after=None;value_delta=np.empty(0);stored_value=np.empty(0)
    if v=='B4':
        vt=flat(shadow.value).requires_grad_(True);vl=value_loss(shadow,b,vt,counts);vg=torch.autograd.grad(vl,vt)[0].detach();counts['autograd_calls']+=1
        vd,vs,vgn,vc=predict_adam(shadow.value,shadow.vopt,vg,shadow.config['max_grad_norm']);value_before=float(vl.detach())
        with torch.no_grad():value_after=float(value_loss(shadow,b,vt.detach()+vd,counts))
        value_delta=vd.numpy();install_prediction(shadow.value,shadow.vopt,vt.detach()+vd,vs)
        stored_value=flat(shadow.value).numpy()
    with torch.no_grad():
        actual_before=forward(shadow.policy,theta,b['dx'],b['dp'],b['dm'],counts).numpy()
        oldw=torch.tensor(actual_before).softmax(-1).numpy()
    assert np.array_equal(actual_before,arrays['logits_before'])
    constructor=Constructor(shadow,b,meta,theta,delta,actual_before,old_loss,cfg,counts,end)
    description=constructor.describe();write('setup/'+cell+'.json',dict(cell=cell,**description,source_batch_verified=True,
                       first_plan_hash=first['hash'],plan_tail_hash=__import__('hashlib').sha256(tail.numpy().tobytes()).hexdigest(),
                       original_Adam_delta_verified=True,complete_plan_positions=40))
    if sum(description['memory_bytes'].values())>=cfg['worker_memory_bytes']:raise MemoryError('known solver workspaces exceed frozen cap')
    deadline(end);counts['solver_calls']+=1;phase(cell,'solver',counts)
    result=constructor.solve()
    phase(cell,'certificate',counts)
    solver=dict(success=bool(result.success),status=int(result.status),message=str(result.message),iterations=int(result.nit),
                function_evaluations=int(result.nfev),jacobian_evaluations=int(result.njev),objective=float(result.fun))
    finite=None
    if result.success:
        counts['final_parameter_proposals']+=1
        candidate=theta+constructor.radius*torch.tensor(result.x,dtype=torch.float64)
        # Actual float64 storage values used by original functional inference.
        install_prediction(shadow.policy,shadow.opt,candidate,states)
        stored=flat(shadow.policy)
        with torch.no_grad():
            after=forward(shadow.policy,stored,b['dx'],b['dp'],b['dm'],counts).numpy();neww=torch.tensor(after).softmax(-1).numpy()
            after_loss=float(policy_loss(shadow,b,stored,counts))
        finite=certificate(cell,actual_before,after,oldw,neww,meta,pairs,constructor.entry_errors,
                           theta,stored,delta,old_loss,after_loss,value_before,value_after,end)
        save('proposals/'+cell+'.npz',dict(u=result.x,actual_delta=(stored-theta).numpy(),stored_parameters=stored.numpy(),
                                         value_delta=value_delta,stored_value_parameters=stored_value,
                                         logits_before=actual_before,logits_after=after,weights_before=oldw,weights_after=neww))
        counts['candidate_vector_archives']+=1
    audit=new_audit();shadow.rng.set_state(first['rng_after']);shadow.optimizer_steps+=1;shadow.teacher_exposures+=2*len(b['idx'])
    # Trial gate evidence is recorded, but no research live publication is allowed.
    publish(live,snapshot(shadow),certified=False,parent_hash=before.fingerprint(),planned_rng_after=first['rng_after'],audit=audit)
    assert snapshot(live).fingerprint()==before.fingerprint()
    outcome=finite['status'] if finite is not None else 'SOLVER_NO_CERTIFIED_CANDIDATE'
    write('cells/'+cell+'.json',dict(cell=cell,status=outcome,solver=solver,finite=finite,setup=description,counts=counts,
                                    original_live_hash_before=before.fingerprint(),original_live_hash_after=snapshot(live).fingerprint(),
                                    rejected_trial_publication_audit=audit,seconds=monotonic()-begin,
                                    input_gradient_moments_batch_verified=True,all_numeric_counters_complete=True,
                                    no_training=True,G8_original=False))
    phase(cell,'complete',counts);print(cell,outcome,solver['status'],monotonic()-begin,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('cell');main(parser.parse_args().cell)

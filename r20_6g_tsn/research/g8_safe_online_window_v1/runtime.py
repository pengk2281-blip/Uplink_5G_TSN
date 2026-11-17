from pathlib import Path
from copy import deepcopy
from fractions import Fraction as F
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from .common import *
from .data import pool,learner,first_batch,metadata
from .origin import Origin,Step
from .constructor import OnlineConstructor
from ..g8_online_lineage_admission_v1.model import COUNTS as FORWARDS,pack,fingerprint
from ..g8_online_lineage_admission_v1.collector import Collector
from ..g8_public_relation_stress_v2.encoder import encode
from ..stage8c4.common import public_scenario,canonical
from ..stage8c4h.runtime import LeanReportedSimulator
from ..stage8c4g.exact import ExactOpportunity
from ...structured_rl.opportunity import JointOpportunity
from ...model.config import load_model_config
from rl_training.stage8c4n_learning import labels
from rl_training.stage8c4_runtime import gae
from ..mainline_behavior_repair_trial_v1.math_core import flat,policy_loss,value_loss,forward
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,digest
from ..mainline_explicit_correction_target_audit_v1.spec import state,margins
from ..mainline_behavior_repair_append_log_v1.transport import AppendOnlySink
from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder
from ..g8_public_state_intervention_v1.run import MATCH,serialize

def next_batch(l,meta):
    scenario=read(BASE/'artifacts/g8_online_lineage_admission_v1/new_development_scenarios.json')[1]
    model=load_model_config(require_verified_gates=False);contracts,packets=public_scenario(scenario)
    sim=LeanReportedSimulator(model,contracts,scenario['private_TB_outcomes'],horizon=scenario['horizon_ticks'])
    sim.scheduler=Collector(sim.observer,model,l.policy,'relation_priority',0,'G8-SAFE-ONLINE-v1/rollout1')
    sim.scheduler.rng=l.action_rng;sim.add_trace(packets);sim.run();records=sim.scheduler.records
    assert len(records)==32 and sim.transitions.transitions[-1]['terminal'] and sim.tail_accounting_tick>=scenario['horizon_ticks']
    optimized=ExactOpportunity(model);reference=JointOpportunity(model);own=[];archive=[]
    for index,r in enumerate(records):
        o=optimized.calculate(r['obs'],r['ctx']);ref=reference.calculate(r['obs'],r['ctx']);assert all(getattr(o,k)==getattr(ref,k) for k in MATCH)
        g=[str(sum(v.Z*x-(v.Y*u/v.contract.period**2 if v.Y is not None else 0) for v,x,u in zip(r['obs'].flows,dx,du))) for dx,du in zip(o.delta_X,o.delta_U)]
        view=r['view'];m=metadata(r['features'],r['mask'],g,view.actions,{p.packet_id:p.deadline_tick for p in r['ctx'].candidates},
            view.H,view.h_mask,view.critical,'paired_current_rollout1',len(meta));meta.append(m);own.append(m['global_index'])
        r.update(target=m['target'],weight=m['weight'])
        archive.append(dict(index=index,features=r['features'],mask=r['mask'],action=r['action'],action_index=r['action_index'],oldlogp=r['logp'],
            policy_hash=r['policy_hash'],generation=r['generation'],guidance=g,global_index=m['global_index']))
    x,p,mask=pack(records);dx,dp,dm=pack(meta);reward,z,y,time=labels(sim,records);signal=reward-z.mean(1)-y[:,time].mean(1)
    with torch.no_grad():oldv=l.value(x,p)
    adv,targetv=gae(signal,oldv,.99,.95);adv=(adv-adv.mean())/max(float(adv.std(unbiased=False)),1e-8)
    b=dict(x=x,p=p,mask=mask,action=torch.tensor([r['action_index'] for r in records]),oldlogp=torch.tensor([r['logp'] for r in records],dtype=torch.float64),
        adv=adv,targetv=targetv,t=torch.tensor([r['target'] for r in records]),w=torch.tensor([r['weight'] for r in records],dtype=torch.float64),
        dx=dx,dp=dp,dm=dm,dt=torch.tensor([m['target'] for m in meta]),dw=torch.tensor([m['weight'] for m in meta],dtype=torch.float64),
        idx=torch.arange(16),ids=torch.randint(len(meta),(16,),generator=l.rng),lam=1.,rollout_theta=flat(l.policy),rollout_value=flat(l.value),
        rollout_generation=1,rollout_policy_hash=fingerprint(l.policy),rollout_value_hash=fingerprint(l.value))
    write_at(OUT,'next_rollout.json',dict(records=archive,transitions=serialize(sim.transitions.transitions),signal=signal.tolist(),
        oldvalue=oldv.tolist(),adv=adv.tolist(),targetv=targetv.tolist(),full_FLUSH=True,
        new_optimized_O_queries=32,new_reference_O_queries=32,current_parameter_generation=l.generation))
    return b,own

def main():
    e=read(OUT/'entry.json');verify(e['bindings'],e['external']);torch.set_num_threads(1);begin=monotonic();end=begin+7500
    counts=dict(parameter_evaluations=0,jacobian_evaluations=0,analytic_jacobian_legal_actions=0,autograd_calls=0,
        solver_calls=0,continuous_iterations=0,scalar_objective_calls=0,target_selection_analytic_actions=0,
        final_parameter_proposals=0,new_adoptions=0,policy_forward_batches=0,policy_forward_states=0,value_forward_batches=0,value_forward_states=0)
    sink=AppendOnlySink(CELL,OUT,65536);observer=GuardRecorder(sink);observer.external_phase('preparation',counts)
    attempted=[];adopted=[];batches=[];retained=[];stop=None;frame=None
    try:
        meta=pool();l=learner();initial_policy=flat(l.policy).numpy().copy();initial_value=flat(l.value).numpy().copy()
        b,own=first_batch(l,meta)
        save_at(OUT,'initial.npz',dict(theta=initial_policy,value=initial_value))
        observer.external_phase('solver',counts);frame=observer.begin('solver')
        for epoch in (0,1):
            if epoch==1:b,own=next_batch(l,meta)
            write_at(OUT,f'batch{epoch:02d}/metadata.json',meta)
            save_at(OUT,f'batch{epoch:02d}/batch.npz',{k:v.detach().numpy() if isinstance(v,torch.Tensor) else np.array(v) for k,v in b.items()})
            selected=None;success=False;roles=[]
            for n in range(16-len(attempted)):
                if counts['continuous_iterations']>=200:stop='SHARED_ITERATION_CAP';break
                if monotonic()>=end:raise TimeoutError('worker total clock')
                origin=Origin(l,b,meta,counts);before=origin.before_hash
                if epoch==0 and n==0:
                    controls=[]
                    def rejection(name,mutate,undo):
                        mutate()
                        try:origin.verify()
                        except ValueError:controls.append(name)
                        else:raise AssertionError('wrong current source accepted: '+name)
                        finally:undo()
                        origin.verify()
                    saved=b['oldlogp'][0].clone()
                    rejection('changed_oldlogp',lambda:b['oldlogp'].__setitem__(0,saved+1),lambda:b['oldlogp'].__setitem__(0,saved))
                    saved_dx=b['dx'][0,0,0].clone()
                    rejection('changed_full_input',lambda:b['dx'].__setitem__((0,0,0),saved_dx+1),lambda:b['dx'].__setitem__((0,0,0),saved_dx))
                    generation=l.generation
                    rejection('wrong_current_generation',lambda:setattr(l,'generation',generation+1),lambda:setattr(l,'generation',generation))
                    saved_delta=origin.packet['delta'][0].copy()
                    rejection('changed_Adam_proposal',lambda:origin.packet['delta'].__setitem__(0,saved_delta+1),lambda:origin.packet['delta'].__setitem__(0,saved_delta))
                    fake=dict(finite=dict(status='SAFE_CORRECTION'),permission=True)
                    try:origin.issue(fake)
                    except ValueError:controls.append('fabricated_finite_certificate_rejected')
                    else:raise AssertionError('fabricated certificate issued')
                    write_at(OUT,'source_controls.json',dict(passed=True,checks=controls,new_adoptions=0))
                leaf=OUT/f'batch{epoch:02d}/step{n:02d}';packet=origin.packet
                save_at(leaf,'origin.npz',{k:v for k,v in packet.items() if isinstance(v,np.ndarray)})
                save_at(leaf,'predicted_moments.npz',{f'{kind}_{at}_{key}':v.detach().numpy() for kind,states in
                    (('policy',packet['states']),('value',packet['value_states'])) for at,s in enumerate(states) for key,v in s.items()})
                theta=torch.tensor(packet['theta']);delta=torch.tensor(packet['delta'])
                con=OnlineConstructor(l,b,meta,theta,delta,packet['old_logits'],packet['loss'],settings(),counts,end,observer,own,retained,leaf,fixed_target=selected)
                con.origin=origin
                if selected is None:selected=con.target
                if con.target is None:
                    success=True;write_at(leaf,'hold.json',dict(actual_no_own_greedy_error=True,parameter_and_moments_unchanged=True));break
                if selected!=con.target:raise ValueError('fixed original target not retained')
                try:u,permission=con.solve()
                except TimeoutError as exc:
                    stop=str(exc);write_at(leaf,'budget_stop.json',dict(reason=stop,counts=dict(counts)));break
                result=con.values(u);after=result['theta'].detach().numpy().copy();value_after=packet['predicted_value'].copy()
                counts['final_parameter_proposals']+=1;attempted.append(str(leaf.relative_to(OUT)));roles.append(str(leaf.relative_to(OUT)))
                pairs=[]
                for m in meta:
                    g=list(map(F,m['guidance']));legal=[j for j,v in enumerate(m['mask']) if v];top=max(g[j] for j in legal)
                    pairs.append([(q,j) for q in legal if g[q]==top for j in legal if g[j]<top])
                errors=[i for i,m in enumerate(meta) if F(state(packet['old_logits'][i],m)['regret'])>0]
                payload=origin.certify(con,u,leaf,pairs,errors,end);certificate=payload['finite']
                target_ok=margins(result['logits'][selected['global_index']],selected,con.target_margin)['satisfied'] and F(state(result['logits'][selected['global_index']],meta[selected['global_index']])['regret'])==0
                retained_ok=all(margins(result['logits'][t['global_index']],t,con.target_margin)['satisfied'] for t in retained)
                permit=payload['permission'] and retained_ok
                write_at(leaf,'record.json',dict(origin_token=origin.token,generation=l.generation,rollout_generation=b['rollout_generation'],
                    rollout_policy_hash=b['rollout_policy_hash'],current_policy_hash=fingerprint(l.policy),finite=certificate,
                    solver_permission=permission,adoption_permission=permit,target_reached=target_ok,retained_goals=retained_ok,counts=dict(counts)))
                if not permit:stop='SOLVER_OR_FULL_FINITE_GATE_REJECT';assert snapshot(l).fingerprint()==before;break
                step=origin.issue(payload)
                try:origin.adopt(Step(deepcopy(step.payload),step.fingerprint))
                except ValueError:pass
                else:raise AssertionError('repackaged step adopted')
                try:origin.adopt(step,fault_after='policy')
                except RuntimeError:pass
                else:raise AssertionError('rollback control did not fault')
                assert snapshot(l).fingerprint()==before
                after_hash=origin.adopt(step);counts['new_adoptions']+=1;adopted.append(str(leaf.relative_to(OUT)))
                try:origin.adopt(step)
                except ValueError:pass
                else:raise AssertionError('consumed origin reused')
                write_at(leaf,'adoption.json',dict(passed=True,step_fingerprint=step.fingerprint,before_hash=before,after_hash=after_hash,
                    repackaged_rejected=True,partial_install_rolled_back=True,reuse_rejected=True,generation=l.generation))
                print(dict(epoch=epoch,step=n,status=certificate['status'],target=target_ok,adoptions=counts['new_adoptions'],iterations=counts['continuous_iterations']),flush=True)
                if target_ok:success=True;retained.append(selected);break
            batches.append(dict(epoch=epoch,success=success,roles=roles,goal=selected,stop=stop,counts=dict(counts),parameter_generation=l.generation))
            if not success:break
        observer.end(frame);frame=None;observer.external_phase('certificate',counts)
        save_at(OUT,'final.npz',dict(theta=flat(l.policy).numpy(),value=flat(l.value).numpy()))
        counts.update({k:FORWARDS[k] for k in ('policy_forward_batches','policy_forward_states','value_forward_batches','value_forward_states')})
        write_at(OUT,'result.json',dict(batches=batches,attempted=attempted,adopted=adopted,stop=stop,
            window_success=len(batches)==2 and all(v['success'] for v in batches),registered_batches=2,executed_batches=len(batches),
            unexecuted_batches=2-len(batches),current_parameter_generation=l.generation,counts=counts,
            new_simulation_rollouts=1 if len(batches)==2 else 0,new_shadow_learning_updates=len(adopted),
            new_optimized_O_queries=32 if len(batches)==2 else 0,new_reference_O_queries=32 if len(batches)==2 else 0,
            production_model_publications=0,formal_training_checkpoints=0,G8_original=False,seconds=monotonic()-begin))
        observer.external_phase('complete',counts)
        print(read(OUT/'result.json'),flush=True)
    except BaseException as exc:
        if frame is not None and observer.stack and observer.stack[-1] is frame:observer.end(frame,type(exc).__name__)
        write_at(OUT,'worker_failure.json',dict(error=repr(exc),attempted=attempted,adopted=adopted,counts=dict(counts),seconds=monotonic()-begin));raise
    finally:sink.close()

if __name__=='__main__':main()

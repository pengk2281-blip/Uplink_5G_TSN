from copy import deepcopy
from dataclasses import asdict
from fractions import Fraction as F
from time import monotonic
from pathlib import Path
import sys
import numpy as np
import torch
from ..g8_table_online_window_v1.origin import Origin,Step
from ..g8_table_online_window_v1.constructor import Constructor
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at
from .fixture import load,certificate_metadata,SOURCE
from ..g8_table_constructor_v1_1.constructor import counts
from ..g8_table_source_admission_v1.interface import Collector
from ..g8_table_source_admission_v1.run import targets
from ..g8_relation_table_v1_1.model import pack,fingerprint,COUNTS
from ..g8_online_lineage_admission_v1.run import independent_costs
from ..g8_online_lineage_admission_v1.review import gae_series
from ..g8_public_state_intervention_v1.run import MATCH,serialize
from ..stage8c4.common import public_scenario
from ..stage8c4h.runtime import LeanReportedSimulator
from ..stage8c4g.exact import ExactOpportunity
from ...structured_rl.opportunity import JointOpportunity
from ...model.config import load_model_config
from rl_training.stage8c4n_learning import labels
from rl_training.stage8c4_runtime import gae
from ..mainline_behavior_repair_trial_v1.math_core import flat
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,digest
from ..mainline_explicit_correction_target_audit_v1.spec import state,margins

OUT=BASE/'artifacts/g8_nonzero_online_window_v1'

def collect_next(l,old_b,meta,cm):
    scenario=read(BASE/'artifacts/g8_online_lineage_admission_v1/new_development_scenarios.json')[1];model=load_model_config(require_verified_gates=False);contracts,packets=public_scenario(scenario)
    sim=LeanReportedSimulator(model,contracts,scenario['private_TB_outcomes'],horizon=scenario['horizon_ticks']);sim.scheduler=Collector(sim.observer,model,l);online_queries=0;previous=sys.getprofile()
    def profile(frame,event,arg):
        nonlocal online_queries
        if event=='call' and frame.f_code in (ExactOpportunity.calculate.__code__,JointOpportunity.calculate.__code__):online_queries+=1
    sys.setprofile(profile)
    try:sim.add_trace(packets);sim.run()
    finally:sys.setprofile(previous)
    records=sim.scheduler.records;assert online_queries==0
    assert len(records)==32 and sim.transitions.transitions[-1]['terminal'] and sim.tail_accounting_tick>=scenario['horizon_ticks']
    archive=[];own_meta=[];new_cm=[];optimized=ExactOpportunity(model);reference=JointOpportunity(model)
    for i,r in enumerate(records):
        o=optimized.calculate(r['obs'],r['ctx']);ref=reference.calculate(r['obs'],r['ctx']);assert all(getattr(o,k)==getattr(ref,k) for k in MATCH)
        g=[str(sum(v.Z*x-(v.Y*u/v.contract.period**2 if v.Y is not None else 0) for v,x,u in zip(r['obs'].flows,dx,du))) for dx,du in zip(o.delta_X,o.delta_U)]
        v=r['view'];m=dict(mask=list(v.mask),guidance=g,actions=list(v.actions),critical=v.critical,deadlines={p.packet_id:p.deadline_tick for p in r['ctx'].candidates},family='current_table_rollout1',source_index=i);own_meta.append(m)
        new_cm.append(dict(h_mask=list(v.h_mask),H=[list(x) for x in v.H],last=any(n>0 and sk==0 for n,sk in v.H[:-1]),retry=not any(n>0 and sk==0 for n,sk in v.H[:-1]) and any(n==2 and sk<2 for n,sk in v.H[:-1]),config=m['family'],record_index=i,input_hash=digest(r['table'])))
        archive.append(serialize(dict(observation=asdict(r['obs']),context=asdict(r['ctx']),safety=asdict(v),action_index=r['action_index'],oldlogp=r['logp'],weights=r['weights'].tolist(),policy_hash=r['policy_hash'],generation=r['generation'],guidance=g)))
    own=pack([r['table'] for r in records]);guard={k:torch.cat((old_b['guard'][k],own[k]),0) for k in own};old_n=len(meta);meta.extend(own_meta);targets(meta)
    for m,extra in zip(own_meta,new_cm):cm.append(dict(**m,**extra,region='critical' if m['critical'] else 'high-confidence' if m['weight']==1. else 'free'))
    reward,z,y,time=labels(sim,records);ir,iz,iy,it=independent_costs(sim,records);assert np.array_equal(ir,reward.numpy()) and np.array_equal(iz,z.numpy()) and np.array_equal(iy,y.numpy()) and np.array_equal(it,time.numpy())
    signal=reward-z.mean(1)-y[:,time].mean(1)
    with torch.no_grad():oldv=l.value(own)
    advantage,targetv=gae(signal,oldv,.99,.95);ia,iv=gae_series(signal.numpy(),oldv.numpy());normalized=(advantage-advantage.mean())/max(float(advantage.std(unbiased=False)),1e-8)
    assert np.max(np.abs(targetv.numpy()-iv))<=1e-10 and np.max(np.abs(normalized.numpy()-(ia-ia.mean())/max(float(ia.std()),1e-8)))<=1e-10
    b=dict(own=own,guard=guard,action=torch.tensor([r['action_index'] for r in records]),oldlogp=torch.tensor([r['logp'] for r in records],dtype=torch.float64),adv=normalized,targetv=targetv,idx=torch.arange(16),ids=torch.randint(len(meta),(16,),generator=l.rng),
        target=torch.tensor([m['target'] for m in own_meta]),weight=torch.tensor([m['weight'] for m in own_meta],dtype=torch.float64),dt=torch.tensor([m['target'] for m in meta]),dw=torch.tensor([m['weight'] for m in meta],dtype=torch.float64),lam=1.,rollout_theta=flat(l.policy),rollout_value=flat(l.value),rollout_generation=l.generation,rollout_policy_hash=fingerprint(l.policy),rollout_value_hash=fingerprint(l.value))
    write_at(OUT,'next_rollout.json',dict(records=archive,transitions=serialize(sim.transitions.transitions),signal=signal.tolist(),oldvalue=oldv.tolist(),advantage=advantage.tolist(),normalized=normalized.tolist(),targetv=targetv.tolist(),full_FLUSH=True,collection_generation=l.generation,offline_O_queries_each=32,exact_online_O_queries=online_queries,classification='reused development scenario, fresh actual current-policy trajectory'))
    return b,list(range(old_n,len(meta))),sha(OUT/'next_rollout.json')

def main():
    entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external']);torch.set_num_threads(1);start=monotonic();end=start+7500;c=counts();batches=[];attempts=[];adoptions=[];retained=[];shared=None;stopped=None
    l,b,meta,oldorigin=load();c['autograd_calls']=2;cm=certificate_metadata(meta,b['guard']);del oldorigin;own=list(range(7021,7053));collection_hash=sha(SOURCE/'rollout.json')
    save_at(OUT,'initial.npz',dict(theta=flat(l.policy).numpy(),value=flat(l.value).numpy()))
    try:
        for epoch in (0,1):
            if epoch==1:b,own,collection_hash=collect_next(l,b,meta,cm)
            write_at(OUT,f'batch{epoch}/metadata.json',meta);save_at(OUT,f'batch{epoch}/batch.npz',{**{'own_'+k:v.numpy() for k,v in b['own'].items()},**{'guard_'+k:v.numpy() for k,v in b['guard'].items()},**{k:v.numpy() for k,v in b.items() if isinstance(v,torch.Tensor)}})
            fixed=None;success=False;status=None
            for at in range(16-len(attempts)):
                if c['continuous_iterations']>=200:status='SHARED_ITERATION_CAP';break
                if shared is not None and monotonic()-shared>=7200:status='SHARED_SOLVER_TIME_CAP';break
                origin=Origin(l,b,meta,collection_hash,c);leaf=OUT/f'batch{epoch}/step{at}';leaf.mkdir(parents=True,exist_ok=True)
                if epoch==0 and at==0:
                    assert origin.packet_hash==read(SOURCE/'source_anchor.json')['packet_hash']
                    checks=[]
                    def reject(label,change,undo):
                        change()
                        try:origin.verify()
                        except ValueError:checks.append(label)
                        else:raise AssertionError('changed window source accepted: '+label)
                        finally:undo()
                        origin.verify()
                    for key in ('oldlogp','adv','targetv'):
                        saved=b[key][0].clone();reject('changed_'+key,lambda key=key,saved=saved:b[key].__setitem__(0,saved+1),lambda key=key,saved=saved:b[key].__setitem__(0,saved))
                    generation=l.generation;reject('changed_current_generation',lambda:setattr(l,'generation',generation+1),lambda:setattr(l,'generation',generation))
                    fake=dict(permission=True,finite=dict(status='SAFE_CORRECTION'))
                    try:origin.issue(fake)
                    except ValueError:checks.append('fabricated_certificate_rejected')
                    else:raise AssertionError('fabricated window certificate issued')
                    write_at(OUT,'source_controls.json',dict(passed=True,initial_packet_matches_frozen_source=True,checks=checks))
                save_at(leaf,'origin.npz',{k:v.numpy() for k,v in origin.packet.items() if isinstance(v,torch.Tensor)});save_at(leaf,'moments.npz',{kind+'_'+str(i)+'_'+k:v.numpy() for kind,states in [('policy',origin.packet['states']),('value',origin.packet['value_states'])] for i,s in enumerate(states) for k,v in s.items()})
                if shared is None:shared=monotonic();write_at(OUT,'shared_solver_clock.json',dict(since=shared,maximum_seconds=7200))
                con=Constructor(origin,own,retained,c,end,leaf,fixed_target=fixed,shared_since=shared)
                if fixed is None:fixed=con.target
                write_at(leaf,'plan.json',dict(target=con.target,states=len(meta),rows=con.m,parameters=4529,source_token=origin.token,rollout_generation=b['rollout_generation'],current_generation=l.generation,norm_proof=con.norm_proof))
                if con.target is None:success=True;status='ACTUAL_NO_ERROR_HOLD';write_at(leaf,'hold.json',dict(no_greedy_error=True,no_update=True));break
                attempts.append(str(leaf.relative_to(OUT)));before=origin.before
                print(dict(event='solve_start',epoch=epoch,step=at,target=con.target['global_index'],rows=con.m,shared_iterations=c['continuous_iterations']),flush=True)
                try:u,permission=con.solve()
                except TimeoutError as exc:status=str(exc);write_at(leaf,'budget_stop.json',dict(reason=status,counts=c));break
                payload=origin.certify(con,u,permission,cm,leaf,end);write_at(leaf,'certificate.json',dict(finite=payload['finite'],permission=payload['permission'],before_gap=payload['before_gap'],after_gap=payload['after_gap']))
                if not payload['permission']:status='FULL_SOLVER_OR_FINITE_REJECT';assert snapshot(l).fingerprint()==before;break
                fake=deepcopy(payload)
                try:origin.issue(fake)
                except ValueError:pass
                else:raise AssertionError('copied approval issued')
                step=origin.issue(payload)
                try:origin.adopt(Step(deepcopy(step.payload),step.fingerprint))
                except ValueError:pass
                else:raise AssertionError('repackaged step adopted')
                try:origin.adopt(step,fault_after='policy')
                except RuntimeError:pass
                else:raise AssertionError('partial publication control did not fail')
                assert snapshot(l).fingerprint()==before;after=origin.adopt(step);c['certified_adoptions']+=1;adoptions.append(str(leaf.relative_to(OUT)))
                try:origin.adopt(step)
                except ValueError:pass
                else:raise AssertionError('consumed source reused')
                with np.load(leaf/'candidate.npz',allow_pickle=False) as h:target_ok=margins(h['logits'][fixed['global_index']],fixed,con.target_margin)['satisfied']
                write_at(leaf,'adoption.json',dict(before=before,after=after,generation=l.generation,fake_approval_rejected=True,repackaged_rejected=True,rollback_checked=True,reuse_rejected=True,target_reached=target_ok))
                print(dict(event='adopted',epoch=epoch,step=at,generation=l.generation,target_reached=target_ok,iterations=c['continuous_iterations']),flush=True)
                if target_ok:retained.append(fixed);success=True;status='TARGET_REACHED';break
            if not success and status is None:status='SHARED_ATTEMPT_CAP'
            batches.append(dict(epoch=epoch,success=success,status=status,goal=fixed,generation=l.generation,states=len(meta),counts=dict(c)))
            # Full diagnostic trajectory coverage continues even if the first update fails.
        save_at(OUT,'final.npz',dict(theta=flat(l.policy).numpy(),value=flat(l.value).numpy()))
        write_at(OUT,'result.json',dict(batches=batches,attempts=attempts,adoptions=adoptions,registered_batches=2,executed_batches=len(batches),window_success=len(batches)==2 and all(v['success'] for v in batches),retained=retained,counts=c,forward_counters=COUNTS,new_environment_rollouts=1 if len(batches)==2 else 0,new_offline_O_queries_each=32 if len(batches)==2 else 0,new_formal_checkpoints=0,G8_original=False,seconds=monotonic()-start))
    except BaseException as exc:write_at(OUT,'worker_failure.json',dict(error=repr(exc),batches=batches,attempts=attempts,adoptions=adoptions,counts=c,seconds=monotonic()-start));raise

if __name__=='__main__':main()

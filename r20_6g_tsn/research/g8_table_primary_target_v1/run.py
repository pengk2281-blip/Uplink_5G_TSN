from dataclasses import asdict
from fractions import Fraction as F
from pathlib import Path
from itertools import product
from copy import deepcopy
from time import monotonic
import numpy as np
import torch
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal
from ..g8_relation_table_v1.run import state as old_state
from ..g8_relation_table_v1.encoder import encode
from ..g8_relation_table_v1_1.model import Policy,pack,COUNTS
from ..g8_public_relation_stress_v2.encoder import encode as old_encode
from ..g8_public_state_intervention_v1.run import MATCH,serialize
from ..stage8c4n.structure import safety
from ..stage8c4g.exact import ExactOpportunity,calendar_after
from ...structured_rl.opportunity import JointOpportunity
from ...structured_rl.observer import CausalObserver,PublicPacket
from ...structured_rl.receiver import ReceiverMonitor
from ...structured_rl.contracts import make_contract
from ...baselines.base_scheduler import Candidate,Context,FeedbackObservation
from ...model.config import load_model_config

OUT=BASE/'artifacts/g8_table_primary_target_v1'
PARENT=BASE/'artifacts/g8_table_derivative_v1'
PROTO=BASE/'docs/G8_TABLE_PRIMARY_TARGET_V1_PROTOCOL.md'
COUNTER=BASE/'artifacts/g8_relation_table_counterexample_v1'

def history(model,kind,counts=None):
    contracts=[make_contract(fid,kind) for fid in ('X','Y')];r=ReceiverMonitor(contracts);o=CausalObserver(contracts,model);events=[];services=[];feedback=[]
    specs=[('X',0,False)]+[('Y',k,True) for k in range(9)] if kind=='A' else [(fid,0,False) for fid,n in zip(('X','Y'),counts) for _ in range(n)]
    for i,(fid,k,success) in enumerate(specs):
        gen=k*model.calendar_period_ticks;p=PublicPacket('past'+str(i),fid,gen,gen+30720,gen+model.preparation_ticks);r.register(p);o.register_generated(p,gen)
        events.append((p.deadline,1,p.packet_id))
        if success:
            op=next(calendar_after(model,gen,gen+model.calendar_period_ticks));d=model.optimistic_delivery(op.end_tick);events.append((d,0,p.packet_id))
            services.append((p.packet_id,op.start_tick,op.opportunity_id));feedback.append(FeedbackObservation(p.packet_id,op.end_tick+model.decode_ticks+model.feedback_ticks,1,True))
    generation=(10 if kind=='A' else 4)*model.calendar_period_ticks;op=next(calendar_after(model,generation,generation+model.calendar_period_ticks));now=op.start_tick
    cycle=o.settings['receiver_cycle_ticks'];wm=(now-o.settings['receiver_delay_ticks'])//cycle*cycle;events.sort();at=0
    for end in range(cycle,wm+1,cycle):
        while at<len(events) and events[at][0]<=end:
            t,k,pid=events[at];(r.delivered if k==0 else r.deadline)(pid,t);at+=1
        for report in r.measure(end):o.accept_released(report,report.release)
    assert at==len(events)
    return contracts,r,o,op,services,feedback

def new_state(model):
    contracts,r,o,op,services,feedback=history(model,'A');packets=[];generation=10*model.calendar_period_ticks
    for pid,fid in zip(('a','b','c'),'XYX'):
        p=PublicPacket(pid,fid,generation,generation+30720,generation+model.preparation_ticks);o.register_generated(p,op.start_tick);r.register(p);packets.append(p)
    candidates=tuple(Candidate(p.packet_id,p.flow_id,p.flow_id,p.generation,p.deadline,p.ready,0,model.pdu_bits(p.payload)) for p in packets)
    ctx=Context(op.start_tick,op.opportunity_id,op.end_tick,op.rb_indices,op.budget_bits,candidates,tuple(feedback),3,tuple(services));obs=o.refresh(ctx)
    assert [(v.N,v.M,v.Z) for v in obs.flows]==[(1,1,F(9,10)),(9,0,F(0))]
    return obs,ctx,r,o

def enumerate_receiver(model,obs,ctx,receiver):
    ops=list(calendar_after(model,ctx.tick,ctx.tick+2*model.calendar_period_ticks))[:4];end=max(model.optimistic_delivery(o.end_tick) for o in ops)
    assert len(ops)==4 and all(model.optimistic_delivery(o.end_tick)>obs.packets[0].deadline for o in ops[2:])
    initial=deepcopy(receiver)
    for fid in ('X','Y'):initial.advance(fid,ctx.tick)
    old_u={fid:initial.state[fid]['total_U'] for fid in ('X','Y')};base={v.contract.flow_id:(v.N,v.M,v.contract) for v in obs.flows};answers=[]
    p=1-model.tb_failure_probability
    for action in ('a','b','c','idle'):
        expected={k:F(0) for k in ('mean_positive_excess','worst_flow','on_time_total','satisfied_fraction','mean_time_excess')};ex=[F(0),F(0)];eu=[F(0),F(0)];weights=F(0);details=[]
        for bits in product((False,True),repeat=4):
            outcomes=dict(zip(('a0','a1','b0','c0'),bits));weight=p**sum(bits)*(1-p)**(4-sum(bits));weights+=weight
            second=('b' if outcomes['a0'] else 'a') if action=='a' else 'a'
            transmissions=[] if action=='idle' else [(action,0,outcomes[action+'0'])]
            attempt=1 if action=='a' and second=='a' else 0;transmissions.append((second,1,outcomes[second+str(attempt)]))
            deliveries={pid:model.optimistic_delivery(ops[k].end_tick) for pid,k,ok in transmissions if ok}
            r=deepcopy(initial);events=[(d,0,pid) for pid,d in deliveries.items()]+[(q.deadline,1,q.packet_id) for q in obs.packets]
            for t,k,pid in sorted(events):(r.delivered if k==0 else r.deadline)(pid,t)
            for fid in ('X','Y'):r.advance(fid,end)
            rates=[];excess=[];satisfied=[];time=[];timely=0
            for i,fid in enumerate(('X','Y')):
                n,m,c=base[fid];current=[q for q in obs.packets if q.flow_id==fid];x=sum(q.packet_id in deliveries for q in current);miss=len(current)-x
                rate=F(m+miss,n+len(current));rates.append(rate);excess.append(max(F(0),rate-c.epsilon));satisfied.append(int(rate<=c.epsilon));timely+=n-m+x
                ex[i]+=weight*x;eu[i]+=weight*(r.state[fid]['total_U']-old_u[fid])
                if c.has_time:time.append(max(F(0),F(r.state[fid]['total_U'],end)-c.eta))
            metric=dict(mean_positive_excess=sum(excess,F())/2,worst_flow=max(rates),on_time_total=F(timely),satisfied_fraction=F(sum(satisfied),2),mean_time_excess=sum(time,F())/len(time) if time else F(0))
            for k,v in metric.items():expected[k]+=weight*v
            details.append(dict(bits=list(bits),weight=str(weight),current_timely=list(deliveries),metrics={k:str(v) for k,v in metric.items()}))
        assert weights==1;answers.append(dict(action=action,X=tuple(ex),U=tuple(eu),expected=expected,outcomes=details))
    return answers,end

def main():
    if OUT.exists():raise FileExistsError('one registered primary-target check')
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external']);assert read(PARENT/'decision.json')['passed']
    entry=dict(bindings=dict(m['bindings']),external=m['external'],states=13,new_optimized_O=1,new_reference_O=1,new_training=False,automatic_retries=0)
    for f in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][f.relative_to(ROOT).as_posix()]=sha(f)
    write_at(OUT,'entry.json',entry);start=monotonic();torch.set_num_threads(1)
    try:
        model=load_model_config(require_verified_gates=False);source=read(COUNTER/'rows.json');rows=[]
        for row in source:
            obs,ctx,_=old_state(model,row['owners'],row['counts']);_,r,_,_,_,_=history(model,'B',row['counts'])
            for q in obs.packets:r.register(q)
            values,end=enumerate_receiver(model,obs,ctx,r)
            idle=values[-1]['X']
            derived=[sum(v.Z*(x-y) for v,x,y in zip(obs.flows,point['X'],idle)) for point in values]
            assert list(map(str,derived))==row['guidance']
            rows.append(dict(index=row['index'],owners=row['owners'],counts=row['counts'],guidance=row['guidance'],primary=serialize(values),end=end))
        obs,ctx,r,observer=new_state(model);view=safety(model,obs,ctx);write_at(OUT,'new_public_state.json',serialize(dict(observation=asdict(obs),context=asdict(ctx),reports=[asdict(v) for v in observer.report_log])))
        o=ExactOpportunity(model).calculate(obs,ctx);ref=JointOpportunity(model).calculate(obs,ctx);assert all(getattr(o,k)==getattr(ref,k) for k in MATCH)
        values,end=enumerate_receiver(model,obs,ctx,r)
        assert tuple(v['X'] for v in values)==o.X and tuple(v['U'] for v in values)==o.U
        old,mask=old_encode(model,obs,ctx,view);assert np.array_equal(old[0],old[2]);g=[sum(v.Z*x-v.Y*u/v.contract.period**2 for v,x,u in zip(obs.flows,dx,du)) for dx,du in zip(o.delta_X,o.delta_U)]
        assert g[2]>g[0] and g[2]>g[1]
        policy=Policy()
        with np.load(COUNTER/'untrained_parameters_and_logits.npz',allow_pickle=False) as h:policy.load_state_dict({k:torch.tensor(h['witness_policy_'+k]) for k in policy.state_dict()})
        with torch.no_grad():z=policy(pack([encode(model,obs,ctx,view)]))[0].numpy()
        assert z[2]>z[0] and z[2]>z[1]
        a,b,c=[v['expected'] for v in values[:3]]
        assert a['mean_positive_excess']==F(57,200) and c['mean_positive_excess']==F(3,20)
        assert a['worst_flow']==F(67,100) and c['worst_flow']==F(2,5)
        for baseline in (a,b):
            assert c['mean_positive_excess']<baseline['mean_positive_excess'] and c['worst_flow']<baseline['worst_flow']
            assert c['on_time_total']>=baseline['on_time_total'] and c['satisfied_fraction']>=baseline['satisfied_fraction'] and c['mean_time_excess']<=baseline['mean_time_excess']
        negative=next(v for v in rows if v['owners']=='XYX' and v['counts']==[2,1]);na,nc=negative['primary'][0]['expected'],negative['primary'][2]['expected']
        assert F(nc['mean_positive_excess'])>F(na['mean_positive_excess']) and F(nc['worst_flow'])>F(na['worst_flow'])
        write_at(OUT,'old_twelve_primary.json',rows);write_at(OUT,'new_primary.json',serialize(dict(guidance=g,H=view.H,mask=mask,values=values,end=end,witness_logits=z[:3].tolist())))
        analysis=dict(old_states=12,new_states=1,exact_potential_outcomes_per_action=16,old_negative_example=negative,new_positive_example=serialize(dict(a=a,b=b,c=c)),new_O_implementations_agree=True,independent_receiver_matches_new_X_U=True,new_network_parameters=0,network_counters=COUNTS,new_autograd=0,new_solver_calls=0,new_optimizer_steps=0,new_adoptions=0,new_environment_rollouts=0,conditional_primary_increment_verified=True,stable_method_increment_verified=False,independent_calibration=False,G8_original=False,execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis);write_at(OUT,'decision.json',dict(passed=True,status='CONDITIONAL_PRIMARY_BENEFIT_AND_G_FAIRNESS_COUNTEREXAMPLE_VERIFIED',G8_original=False));verify(entry['bindings'],entry['external'])
        print(dict(new_positive=analysis['new_positive_example'],seconds=analysis['execution_seconds']),flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,entry)

if __name__=='__main__':main()

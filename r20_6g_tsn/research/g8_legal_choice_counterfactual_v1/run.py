import copy
import gzip
import hashlib
import pickle
from dataclasses import asdict
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from ..g8_three_arm_mvp_v1 import core
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha,plain,parameter_hash,pack,Learner
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_bc_continuation_v1.run import replay
from ..g8_three_arm_mvp_review_v1.run import independent,KEYS
from ..g8_bc_reward_contrast_v1.core import BC,CONFIG as TRAIN_CONFIG
from ..g8_stop_calibration_v1.run import exact_J,rational
from ..stage8c4h.runtime import LeanReportedSimulator
from ..stage8c4g.exact import ExactOpportunity
from ...structured_rl.opportunity import JointOpportunity
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ...baselines.base_scheduler import choose
from ...model.event_engine import EventType
from ...structured_rl.contracts import make_contract

OUT=BASE/'artifacts/g8_legal_choice_counterfactual_v1'
PARENT=BASE/'artifacts/g8_stop_calibration_delivery_v1'
SOURCE=BASE/'artifacts/g8_stop_calibration_v1'
CONFIG=BASE/'configs/g8_legal_choice_counterfactual_v1.json'
PROTO=BASE/'docs/G8_LEGAL_CHOICE_COUNTERFACTUAL_V1_PROTOCOL.md'


class NeedOutcome(Exception):pass


class ForkSimulator(LeanReportedSimulator):
    capture_tick=1789448
    saved=None
    integrate=False
    pending=None

    def _handle(self,event):
        if event.kind==EventType.UL_OPPORTUNITY and event.tick==self.capture_tick:
            self.capture_tick=None
            self.saved=copy.deepcopy(self)
        if self.integrate and event.kind==EventType.DECODE_COMPLETE:
            key=(event.packet_id,event.detail['attempt']-1)
            if key not in self.assignments:
                self.pending=event
                raise NeedOutcome()
        super()._handle(event)


def packet(p):
    return dict(packet_id=p.packet_id,flow=p.flow_id,generation=p.generation_tick,
        deadline=p.deadline_tick,delivery=p.delivery_tick,on_time=p.on_time,
        delivered=p.delivered,failure_reason=p.failure_reason)


def full_trace(sim):
    assert sim.transitions.transitions[-1]['terminal'] and sim.tail_accounting_tick==1966080
    records=sim.scheduler.records
    assert len(sim.decisions)==len(records)==128
    met=plain(core.metrics(sim))
    result=dict(metrics=met,packet_outcomes=[packet(p) for p in sim.packets.values()],
        decisions=128,full_FLUSH=True,exact_O_calls=0,
        actions=[dict(tick=r['ctx'].tick,action=r['view'].actions[r['action_index']],
            action_index=r['action_index'],logp=r['logp']) for r in records])
    independent(result)
    return result


def start_branch(root,event,action,outcomes,policy,integrate=False):
    sim=copy.deepcopy(root)
    assert sim.capture_tick is None and sim.saved is None
    prefix=sim.scheduler.records
    c=read(TRAIN_CONFIG)
    learner=Learner('C',c)
    learner.policy.load_state_dict(policy)
    sim.scheduler=core.Scheduler(sim.observer,sim.config,learner,greedy=True)
    sim.scheduler.records=prefix
    sim.outcomes._outcomes={pid:tuple(vals) for pid,vals in outcomes.items()}
    sim.integrate=integrate
    sim.assignments={(pid,index):root.outcomes._outcomes[pid][index]
        for pid,p in root.packets.items() for index in range(p.attempt_count)}
    sim.path=[]
    ctx,rejected=sim._context(event)
    obs=sim.observer.refresh(ctx)
    table,view=core.numerical(sim.config,obs,ctx,'B')
    idx=view.actions.index(action)
    assert table['mask'][idx] and view.h_mask[idx]
    with torch.no_grad():
        logits=learner.policy(pack([table]))[0]
        logp=float(torch.distributions.Categorical(logits=logits).log_prob(torch.tensor(idx)))
    sim.scheduler.records.append(dict(obs=obs,ctx=ctx,view=view,table=table,
        action_index=idx,logp=logp,target=None))
    sim.apply_UL(event,ctx,rejected,choose(ctx,next(p for p in ctx.candidates if p.packet_id==action),'fixed root action'))
    return sim


def fresh_outcomes(root,c,replica):
    out={pid:list(vals) for pid,vals in root.outcomes._outcomes.items()}
    for pid,values in out.items():
        begun=root.packets[pid].attempt_count if pid in root.packets else 0
        for index in range(begun,len(values)):
            key=f"{c['phase']}|{c['environment_seed']}|{replica}|{pid}|{index}"
            values[index]=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big')>=2**64//10
        assert values[:begun]==list(root.outcomes._outcomes[pid][:begun])
    return out


def terminal_values(trace):
    values,_=independent(trace)
    values['business_J']=float(exact_J(trace))
    values['on_time']=trace['metrics']['on_time']
    row=next(r for r in trace['metrics']['flows'] if r['flow']=='A0')
    values['A0_U_ticks']=row['U_ticks']
    values['A0_unavailable']=int(row['U_ticks']>0)
    return values


def integrate_action(root,event,action,policy,c,begin):
    start=start_branch(root,event,action,root.outcomes._outcomes,policy,integrate=True)
    stack=[(start,F(1))];leaves=[];nodes=0;maximum=0
    while stack:
        assert monotonic()-begin<=c['wall_seconds']
        sim,weight=stack.pop()
        try:
            sim.run()
        except NeedOutcome:
            event_pending=sim.pending
            key=(event_pending.packet_id,event_pending.detail['attempt']-1)
            assert key not in sim.assignments
            nodes+=1
            for success,probability in ((False,F(1,10)),(True,F(9,10))):
                child=copy.deepcopy(sim)
                child.pending=None
                child.assignments[key]=success
                child.path.append(dict(packet_id=key[0],attempt_index=key[1],success=success))
                maximum=max(maximum,len(child.path))
                assert maximum<=c['exact_max_future_decodes']
                outcome=list(child.outcomes._outcomes[key[0]])
                outcome[key[1]]=success
                child.outcomes._outcomes[key[0]]=tuple(outcome)
                child._handle(event_pending)
                stack.append((child,weight*probability))
        else:
            trace=full_trace(sim)
            assert parameter_hash(sim.scheduler.learner.policy)==parameter_hash_from_state(policy)
            assert sim.scheduler.learner.policy_steps==0
            values=terminal_values(trace)
            tail=[p for p in trace['packet_outcomes'] if p['deadline']>=c['root_tick']]
            leaves.append(dict(weight=rational(weight),path=sim.path,values=values,
                metrics=trace['metrics'],tail_packets=tail))
            assert len(leaves)<=c['exact_max_leaves_per_action']
            if len(leaves)%256==0:
                print(dict(exact_action=action,leaves=len(leaves),nodes=nodes,seconds=monotonic()-begin),flush=True)
    assert sum((F(l['weight']['numerator'],l['weight']['denominator']) for l in leaves),F(0))==1
    keys=leaves[0]['values'].keys()
    expected={key:sum((F(l['weight']['numerator'],l['weight']['denominator'])*
        (F(l['values'][key]) if key in ('on_time','A0_U_ticks','A0_unavailable') else
         exact_metric(l,key)) for l in leaves),F(0)) for key in keys}
    return dict(expected={k:rational(v) for k,v in expected.items()},leaves=len(leaves),
        branching_nodes=nodes,max_future_decodes=maximum),leaves


def exact_metric(leaf,key):
    m=leaf['metrics'];flows=m['flows']
    if key=='on_time_ratio':return F(m['on_time'],m['generated'])
    if key=='worst_flow_miss':return max(F(f['M'],f['N']) for f in flows)
    if key=='satisfied_ratio':return F(sum(f['satisfied'] for f in flows),len(flows))
    avg=sum((max(F(0),F(f['M'],f['N'])-make_contract(f['flow'],f['traffic_class']).epsilon)
        for f in flows),F(0))/len(flows)
    time=[max(F(0),F(f['U_ticks'],m['accounting_tick'])-make_contract(f['flow'],'A').eta)
        for f in flows if f['traffic_class']=='A']
    t=sum(time,F(0))/len(time)
    return avg if key=='average_excess' else t if key=='time_excess' else avg+t


def parameter_hash_from_state(state):
    h=hashlib.sha256()
    for name,p in state.items():
        h.update(name.encode());h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def main():
    assert not OUT.exists()
    parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'])
    frozen=dict(parent['bindings'])
    for p in (PARENT/'delivery_manifest.json',CONFIG,PROTO,*sorted(Path(__file__).parent.glob('*.py'))):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    c=read(CONFIG)
    write(OUT/'entry.json',dict(bindings=frozen,config=c,new_training=False,new_teacher_queries=0,
        selected_case_not_representative=True,confirmation_access=False,G8_original=False))
    begin=monotonic()
    try:
        tape=read(SOURCE/'calibration_tapes.json')[c['source_tape']]
        archived=read(SOURCE/c['source_prefix_policy']/f"tape{c['source_tape']}.json")
        with patch.object(core,'LeanReportedSimulator',ForkSimulator):
            source_sim,_,source_trace=replay(tape,archived)
        root=source_sim.saved
        assert root is not None and root.now==c['root_tick']
        assert root.config.tb_failure_probability==F(1,10)
        # Reconstruct the popped UL event from the immutable public calendar.
        op=next(o for o in root.config.opportunities(c['root_tick']) if o.start_tick==c['root_tick'])
        from ...model.event_engine import Event
        event=Event(c['root_tick'],40,str(op.opportunity_id),root.queue._sequence,EventType.UL_OPPORTUNITY,
            None,dict(opportunity_id=op.opportunity_id,opportunity=op))
        ctx,_=root._context(event)
        obs=root.observer.refresh(ctx)
        _,view=core.numerical(root.config,obs,ctx,'B')
        assert all(view.h_mask[view.actions.index(a)] for a in c['actions'])
        assert len(root.decisions)==116
        prefix=[packet(p) for p in root.packets.values() if p.deadline_tick<c['root_tick']]
        assert all(p['on_time'] or p['failure_reason'] is not None for p in prefix)
        write(OUT/'root.json',dict(tick=c['root_tick'],public_state=asdict(obs),H=view.H,
            H_mask=view.h_mask,actions=view.actions,prefix_packets=prefix,original_source_metrics=source_trace['metrics'],
            begun_attempts={pid:p.attempt_count for pid,p in root.packets.items()},
            consumed_prefix=root.outcomes.consumed,root_policy_hash=sha(BC),source_tape=tape))
        with gzip.open(OUT/'private_root.pkl.gz','wb') as stream:pickle.dump((root,event),stream)
        policy=torch.load(BC,map_location='cpu',weights_only=True)['policy']
        costs={};paired=[];exact={}
        with (patch.object(OptimizedJointOpportunity,'calculate',side_effect=AssertionError('counterfactual O access')),
              patch.object(ExactOpportunity,'calculate',side_effect=AssertionError('counterfactual O access')),
              patch.object(JointOpportunity,'calculate',side_effect=AssertionError('counterfactual O access'))):
            control=start_branch(root,event,c['actions'][0],root.outcomes._outcomes,policy)
            control.run();control_trace=full_trace(control)
            assert control_trace['metrics']=={k:v for k,v in archived['metrics'].items() if k in control_trace['metrics']}
            assert control_trace['packet_outcomes']==archived['packet_outcomes']
            assert control_trace['actions']==archived['actions']
            write(OUT/'original_tape_control.json',control_trace)
            start=monotonic()
            for replica in range(c['paired_replicas']):
                assert monotonic()-begin<=c['wall_seconds']
                outcomes=fresh_outcomes(root,c,replica)
                branches=[]
                for j,action in enumerate(c['actions']):
                    sim=start_branch(root,event,action,outcomes,policy)
                    sim.run();trace=full_trace(sim)
                    assert parameter_hash(sim.scheduler.learner.policy)==parameter_hash_from_state(policy)
                    write(OUT/'paired'/f'replica{replica}_action{j}.json',trace)
                    branches.append(terminal_values(trace))
                delta={k:branches[0][k]-branches[1][k] for k in branches[0]}
                paired.append(dict(replica=replica,branches=branches,A0_minus_B1=delta))
                if (replica+1)%64==0:
                    print(dict(paired_replicas=replica+1,seconds=monotonic()-begin),flush=True)
            costs['paired_seconds']=monotonic()-start
            for j,action in enumerate(c['actions']):
                start=monotonic()
                exact[str(j)],leaves=integrate_action(root,event,action,policy,c,begin)
                write(OUT/f'exact_action{j}_leaves.json',leaves)
                costs[f'exact_action{j}_seconds']=monotonic()-start
        write(OUT/'paired_values.json',paired)
        delta={k:rational(F(exact['0']['expected'][k]['numerator'],exact['0']['expected'][k]['denominator'])-
            F(exact['1']['expected'][k]['numerator'],exact['1']['expected'][k]['denominator'])) for k in exact['0']['expected']}
        mc={k:dict(mean=float(np.mean([r['A0_minus_B1'][k] for r in paired])),
            A0_less=sum(r['A0_minus_B1'][k]<-1e-14 for r in paired),
            A0_more=sum(r['A0_minus_B1'][k]>1e-14 for r in paired),
            equal=sum(abs(r['A0_minus_B1'][k])<=1e-14 for r in paired)) for k in paired[0]['A0_minus_B1']}
        write(OUT/'analysis.json',dict(exact=exact,exact_A0_minus_B1=delta,paired_random=mc,
            paired_replicas=256,paired_suffix_executions=512,source_replay=1,original_tape_control=1,
            costs=costs,seconds=monotonic()-begin,policy_updates=0,teacher_queries=0,
            full_simulator_root_condition=True,public_DTO_condition_alone=False,
            retrospective_selected_case=True,independent_confirmation=False,G8_original=False))
        write(OUT/'decision.json',dict(execution_passed=True,full_exact_mass=True,
            exact_A0_lower_J=delta['business_J']['numerator']<0,
            conditional_case_only=True,policy_updates=0,RL_necessity_certified=False,G8_original=False))
        print(dict(exact=exact,exact_A0_minus_B1=delta,paired_random=mc,seconds=monotonic()-begin),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':
    torch.set_num_threads(1)
    main()

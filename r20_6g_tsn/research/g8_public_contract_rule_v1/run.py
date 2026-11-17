from dataclasses import asdict,replace
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import sys
import numpy as np
from .leaves import calculate,costs,select
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha,plain
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_o_zh_mechanism_v1.close import OUT as PARENT
from ..g8_o_zh_mechanism_v1.run import rational
from ..g8_drift_sensitivity_v1.core import OUT as DRIFT
from ..g8_relation_table_v1_2.run import restore
from ..g8_table_primary_target_v1.run import history,new_state,enumerate_receiver
from ..stage8c4h.runtime import LeanReportedSimulator
from ..stage8c4j.runtime import metrics
from ..stage8c4n.structure import safety
from ..stage8c4.common import public_scenario
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_bc_continuation_v1.run import paired
from ...model.config import load_model_config
from ...structured_rl.opportunity import JointOpportunity
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ..stage8c4g.exact import ExactOpportunity
from ...baselines.base_scheduler import choose

OUT=BASE/'artifacts/g8_public_contract_rule_v1'
PRE=BASE/'artifacts/g8_public_contract_rule_preflight_v1'
PROTO=BASE/'docs/G8_PUBLIC_CONTRACT_RULE_V1_PROTOCOL.md'
COUNTER=BASE/'artifacts/g8_relation_table_counterexample_v1/rows.json'
PRIMARY=BASE/'artifacts/g8_table_primary_target_v1'
KEYS=('on_time_ratio','average_excess','worst_flow_miss','time_excess','satisfied_ratio','business_J')


def bindings():
    frozen=dict(read(PARENT/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (PARENT/'delivery_manifest.json',PROTO,COUNTER,PRIMARY/'new_public_state.json',
                 PRIMARY/'new_primary.json',BASE/'docs/STAGE8C4L_RESULTS.md',
                 BASE/'research/g8_table_primary_target_v1/run.py',*sorted(Path(__file__).parent.glob('*.py'))):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    return frozen


def reference(obs,ctx,model,d,means):
    O=JointOpportunity(model).calculate(obs,ctx)
    assert d.actions==O.action_ids and d.legal==O.legal_mask and d.H==O.H and d.time_masks==O.time_masks
    for j,(x,u) in enumerate(means):
        assert x==O.X[j] and u==O.U[j]


def preflight():
    assert not PRE.exists();frozen=bindings();begin=monotonic()
    write(PRE/'entry.json',dict(bindings=frozen,states=13,probabilities=['1/10','1/5'],new_training=False))
    try:
        model=load_model_config(require_verified_gates=False);source=read(COUNTER);results=[];references=0
        for p in (F(1,10),F(1,5)):
            m=replace(model,tb_failure_probability=p)
            for old in source:
                obs,ctx=restore(old['public_observation'],old['context'])
                _,receiver,_,_,_,_=history(m,'B',old['counts'])
                for packet in obs.packets:receiver.register(packet)
                d=calculate(m,obs,ctx);vals,means=costs(obs,d);reference(obs,ctx,m,d,means);references+=1
                independent,end=enumerate_receiver(m,obs,ctx,receiver);assert end==d.end
                for j,row in enumerate(independent):
                    assert row['X']==means[j][0] and row['U']==means[j][1]
                    assert vals[j]==row['expected']['mean_positive_excess']+row['expected']['mean_time_excess']
                results.append(dict(kind='B',index=old['index'],p=str(p),actions=d.actions,expected_costs=vals,
                    selected=select(obs,ctx,d,vals),nodes=d.nodes,probability_mass=[sum(w for w,_,_ in rr) for rr in d.leaves]))
            obs,ctx,receiver,_=new_state(m)
            d=calculate(m,obs,ctx);vals,means=costs(obs,d);reference(obs,ctx,m,d,means);references+=1
            independent,end=enumerate_receiver(m,obs,ctx,receiver);assert end==d.end
            for j,row in enumerate(independent):
                assert row['X']==means[j][0] and row['U']==means[j][1]
                assert vals[j]==row['expected']['mean_positive_excess']+row['expected']['mean_time_excess']
            results.append(dict(kind='A',p=str(p),actions=d.actions,expected_costs=vals,
                selected=select(obs,ctx,d,vals),nodes=d.nodes,probability_mass=[sum(w for w,_,_ in rr) for rr in d.leaves]))
        assert references==26
        write(PRE/'cases.json',rational(results))
        write(PRE/'decision.json',dict(passed=True,states_times_probabilities=26,independent_reference_calls=26,
            receiver_branch_evaluations=1664,probability_mass_exact=True,expected_positive_part_verified=True,
            A_time_integral_verified=True,new_training=False,seconds=monotonic()-begin,G8_original=False))
        print(read(PRE/'decision.json'),flush=True)
    except BaseException as exc:
        write(PRE/'failure.json',dict(error=repr(exc)));raise
    finally:seal(PRE,frozen)


class Scheduler:
    name='public contract rule';complexity='H plus public contract distribution or released margin'
    def __init__(self,observer,nominal,method):
        self.observer,self.nominal,self.method=observer,nominal,method
        self.rows=[];self.queries=[]
    def select(self,ctx):
        obs=self.observer.refresh(ctx);view=safety(self.nominal,obs,ctx,use_dominance=False)
        legal=[j for j,ok in enumerate(view.h_mask) if ok];cp={p.packet_id:p for p in ctx.candidates}
        row=dict(tick=ctx.tick,actions=view.actions,H=view.H,legal=view.h_mask,
            observation=rational(asdict(obs)),context=rational(asdict(ctx)),distribution=None)
        if len(legal)==1:
            action=view.actions[legal[0]]
        elif self.method=='margin':
            vv={v.contract.flow_id:v for v in obs.flows}
            def value(a):
                if a=='idle':return F(0)
                v=vv[cp[a].flow_id];return F(v.M,v.N)-v.contract.epsilon if v.N else -v.contract.epsilon
            action=min((view.actions[j] for j in legal),key=lambda a:(-value(a),
                cp[a].deadline_tick if a!='idle' else 10**30,a))
            row['margin_scores']=[str(value(a)) for a in view.actions]
        else:
            d=calculate(self.nominal,obs,ctx);vals,means=costs(obs,d);action=select(obs,ctx,d,vals)
            row['distribution']=rational(asdict(d));row['expected_cohort_costs']=list(map(str,vals))
            self.queries.append((obs,ctx,d,means))
        row['action']=action;self.rows.append(row)
        return choose(ctx,next((p for p in ctx.candidates if p.packet_id==action),None),self.method)


def run_trial(tape,p,method):
    nominal=load_model_config(require_verified_gates=False);cc,pp=public_scenario(tape)
    sim=LeanReportedSimulator(replace(nominal,tb_failure_probability=F(p)),cc,tape['private_TB_outcomes'],horizon=tape['horizon_ticks'])
    sim.observer.model=nominal;sim.scheduler=Scheduler(sim.observer,nominal,method);sim.add_trace(pp)
    begin=monotonic()
    with (patch.object(JointOpportunity,'calculate',side_effect=AssertionError('online reference access')),
          patch.object(OptimizedJointOpportunity,'calculate',side_effect=AssertionError('online teacher access')),
          patch.object(ExactOpportunity,'calculate',side_effect=AssertionError('online teacher access'))):
        sim.run()
    assert len(sim.scheduler.rows)==128 and sim.transitions.transitions[-1]['terminal']
    packets=[dict(packet_id=q.packet_id,flow=q.flow_id,generation=q.generation_tick,deadline=q.deadline_tick,
        delivery=q.delivery_tick,on_time=q.on_time,delivered=q.delivered,failure_reason=q.failure_reason) for q in sim.packets.values()]
    trace=dict(metrics=plain(metrics(sim)),packet_outcomes=packets,actions=sim.scheduler.rows,
        full_FLUSH=True,decisions=128,method=method,world_probability=str(p),nominal_probability='1/10',
        distribution_queries=len(sim.scheduler.queries),seconds=monotonic()-begin,online_reference_calls=0)
    from_packets(packets,trace['metrics'])
    return sim,trace


def values(trace):
    return {k:float(v) for k,v in from_packets(trace['packet_outcomes'],trace['metrics']).items()}


def baseline(p,method,i):
    path=DRIFT/'runs'/p.replace('/','_')/method/f'tape{i}.json'
    return read(path)


def main():
    assert not OUT.exists() and read(PRE/'decision.json')['passed']
    verify(read(PRE/'delivery_manifest.json')['bindings']);frozen=bindings()
    frozen[(PRE/'delivery_manifest.json').relative_to(ROOT).as_posix()]=sha(PRE/'delivery_manifest.json')
    write(OUT/'entry.json',dict(bindings=frozen,tapes=40,probabilities=['1/10','1/5'],methods=['EC','margin'],
        nominal_probability='1/10',reused_baselines=['stale','Z_H','C42','C43','C44'],new_training=False,
        no_true_probability_in_controller=True,no_heldout_access=True,G8_original=False))
    begin=monotonic();references=executions=queries=0
    try:
        bundles=read(DRIFT/'private_tapes.json');rows={p:{} for p in ('1/10','1/5')}
        for p in rows:
            for m in ('stale','Z_H','C42','C43','C44'):
                rows[p][m]=[values(baseline(p,m,i)) for i in range(40)]
            for method in ('EC','margin'):
                rows[p][method]=[]
                for i,b in enumerate(bundles):
                    assert monotonic()-begin<=600,'frozen abnormal wall protection'
                    sim,tr=run_trial(b['worlds'][p],p,method);executions+=1;queries+=tr['distribution_queries']
                    # Only after complete FLUSH; reference information never returns to controller.
                    for obs,ctx,d,means in sim.scheduler.queries:
                        reference(obs,ctx,sim.scheduler.nominal,d,means);references+=1
                    write(OUT/'runs'/p.replace('/','_')/method/f'tape{i}.json',tr)
                    rows[p][method].append(values(tr))
                print(dict(world=p,method=method,J=np.mean([v['business_J'] for v in rows[p][method]])),flush=True)
        assert executions==160 and references==queries
        means={p:{m:{k:float(np.mean([r[k] for r in vv])) for k in KEYS} for m,vv in mm.items()} for p,mm in rows.items()}
        pairs={p:{f'{a}_minus_{b}':paired(mm[a],mm[b]) for a,b in (
            ('EC','stale'),('EC','margin'),('margin','stale'),('EC','C42'),('EC','C43'),('EC','C44'))} for p,mm in rows.items()}
        write(OUT/'analysis.json',dict(means=means,paired=pairs,new_executions=executions,
            reused_executions=400,distribution_queries=queries,post_trajectory_reference_calls=references,
            new_training=False,new_training_labels=0,seconds=monotonic()-begin,G8_original=False))
        write(OUT/'decision.json',dict(execution_passed=True,development_comparison_only=True,
            no_RL_increment_claim=True,no_full_J_or_global_optimality_claim=True,G8_original=False))
        print(read(OUT/'analysis.json'),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc),executions=executions,references=references));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':
    preflight() if len(sys.argv)>1 and sys.argv[1]=='preflight' else main()

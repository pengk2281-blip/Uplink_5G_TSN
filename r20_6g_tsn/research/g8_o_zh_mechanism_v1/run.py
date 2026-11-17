from dataclasses import asdict, replace
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from collections import Counter
from itertools import combinations
import json
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha, plain
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_drift_sensitivity_v1.core import OUT as DRIFT
from ..g8_drift_sensitivity_v1.close import OUT as PARENT
from ..g8_relation_table_v1_2.run import restore
from ..stage8c4h.runtime import LeanReportedSimulator, rule_action, guidance
from ..stage8c4j.runtime import metrics
from ..stage8c4.common import public_scenario
from ..stage8c4n.structure import safety
from ..g8_legal_choice_review_v1.run import from_packets
from ...baselines.base_scheduler import choose
from ...model.config import load_model_config
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ...structured_rl.opportunity import JointOpportunity

OUT = BASE / 'artifacts/g8_o_zh_mechanism_v1'
PROTO = BASE / 'docs/G8_O_ZH_MECHANISM_V1_PROTOCOL.md'
COUNTER = BASE / 'artifacts/g8_relation_table_counterexample_v1/rows.json'
INFO = BASE / 'docs/G8_DRIFT_INFORMATION_AUDIT_20261014.md'
SEMANTIC = ('action_ids','legal_mask','flow_ids','X','U','delta_X','delta_U','H','time_masks','pending_packet_ids','depth')


def rational(obj):
    if isinstance(obj, F): return str(obj)
    if isinstance(obj, dict): return {k:rational(v) for k,v in obj.items()}
    if isinstance(obj, (tuple,list)): return [rational(v) for v in obj]
    return obj


class Forced:
    name = 'archived action causal replay'
    complexity = 'no policy or O choice during reconstruction'
    def __init__(self, observer, model, old):
        self.observer,self.model,self.old=observer,model,old
        self.states=[]
    def select(self, ctx):
        obs=self.observer.refresh(ctx);v=safety(self.model,obs,ctx,use_dominance=False)
        row=self.old['actions'][len(self.states)]
        assert row['tick']==ctx.tick and row['action'] in v.actions
        assert plain(v.H)==row['H'] and plain(v.h_mask)==row['H_legal']
        self.states.append((obs,ctx))
        return choose(ctx,next((p for p in ctx.candidates if p.packet_id==row['action']),None),self.name)


def replay(tape,p,old):
    nominal=load_model_config(require_verified_gates=False)
    cc,pp=public_scenario(tape)
    sim=LeanReportedSimulator(replace(nominal,tb_failure_probability=F(p)),cc,tape['private_TB_outcomes'],horizon=tape['horizon_ticks'])
    sim.observer.model=nominal;sim.scheduler=Forced(sim.observer,nominal,old);sim.add_trace(pp);sim.run()
    assert sim.transitions.transitions[-1]['terminal'] and len(sim.scheduler.states)==128
    assert plain(metrics(sim))==old['metrics']
    packets=[dict(packet_id=q.packet_id,flow=q.flow_id,generation=q.generation_tick,deadline=q.deadline_tick,
        delivery=q.delivery_tick,on_time=q.on_time,delivered=q.delivered,failure_reason=q.failure_reason) for q in sim.packets.values()]
    assert packets==old['packet_outcomes'];from_packets(packets,old['metrics'])
    return sim.scheduler.states


def zh(obs,O,ctx):
    weights={v.contract.flow_id:v.Z for v in obs.flows};cp={p.packet_id:p for p in ctx.candidates}
    return min((a for a,ok in zip(O.action_ids,O.legal_mask) if ok),key=lambda a:(
        -weights[cp[a].flow_id] if a!='idle' else F(0),cp[a].deadline_tick if a!='idle' else 10**30,a))


def decompose(obs,ctx,O):
    owner={p.packet_id:p.flow_id for p in ctx.candidates};index={fid:i for i,fid in enumerate(O.flow_ids)}
    z=[v.Z for v in obs.flows];y=[v.Y for v in obs.flows];period=[v.contract.period for v in obs.flows]
    assert tuple(v.contract.flow_id for v in obs.flows)==O.flow_ids
    gz=[sum((w*x for w,x in zip(z,row)),F(0)) for row in O.delta_X]
    gy=[-sum((w*u/T**2 if w is not None else F(0) for w,u,T in zip(y,row,period)),F(0)) for row in O.delta_U]
    scores=list(guidance(obs,O));assert all(a+b==g for a,b,g in zip(gz,gy,scores))
    legal=[j for j,ok in enumerate(O.legal_mask) if ok];candidates=[j for j in legal if O.action_ids[j]!='idle']
    checks=[]
    for a,b in combinations(candidates,2):
        i=index[owner[O.action_ids[a]]];j=index[owner[O.action_ids[b]]]
        vector=[x-y for x,y in zip(O.delta_X[a],O.delta_X[b])]
        if i==j:
            c=None;affine=all(x==0 for x in vector)
            strict=affine
        else:
            c=vector[i];target=[c*(int(k==i)-int(k==j)) for k in range(len(z))]
            affine=vector==target
            strict=affine and (c>0 or (c==0 and z[i]==z[j]))
        checks.append(dict(a=O.action_ids[a],b=O.action_ids[b],different_flow=i!=j,
            coefficient=c,service_vector_affine=affine,strict_Z_order=strict,time_score_equal=gy[a]==gy[b],
            actual_score_difference=scores[a]-scores[b],Z_difference=z[i]-z[j]))
    time_flat=len({gy[j] for j in legal})<=1
    idle_safe=all(scores[j]>=0 for j in candidates)
    forced=len(legal)==1
    sufficient=forced or (time_flat and idle_safe and all(c['strict_Z_order'] for c in checks))
    direct=zh(obs,O,ctx);full=rule_action('B4',obs,O,ctx)
    if sufficient:assert full==direct,'sufficient condition failed'
    off_owner=any(x!=0 for a,row in zip(O.action_ids,O.delta_X) if a!='idle'
                  for fid,x in zip(O.flow_ids,row) if fid!=owner[a])
    return rational(dict(tick=ctx.tick,actions=O.action_ids,legal=O.legal_mask,H=O.H,flow_ids=O.flow_ids,
        owners=owner,Z=z,Y=y,periods=period,X=O.X,U=O.U,delta_X=O.delta_X,delta_U=O.delta_U,
        gz=gz,gy=gy,G=scores,B4=full,Z_H=direct,gap_vs_Z_H=scores[O.action_ids.index(full)]-scores[O.action_ids.index(direct)],
        forced=forced,time_flat=time_flat,idle_safe=idle_safe,pairs=checks,sufficient=sufficient,
        Y_positive=any(v is not None and v>0 for v in y),off_owner_service_effect=off_owner,
        U_action_sensitive=any(len({O.U[j][i] for j in legal})>1 for i in range(len(z))),
        time_score_action_sensitive=not time_flat))


def summarize(rows):
    count=Counter();coefficients=Counter()
    for r in rows:
        count['states']+=1
        for name in ('forced','sufficient','time_flat','Y_positive','off_owner_service_effect','U_action_sensitive','time_score_action_sensitive'):
            count[name]+=r[name]
        count['different_actions']+=r['B4']!=r['Z_H']
        count['positive_G_gap']+=F(r['gap_vs_Z_H'])>0
        count['multiple_H']+=sum(r['legal'])>1
        count['cross_flow_legal']+=len({r['owners'][a] for a,ok in zip(r['actions'],r['legal']) if ok and a!='idle'})>1
        for pair in r['pairs']:
            count['candidate_pairs']+=1;count['affine_pairs']+=pair['service_vector_affine']
            count['strict_Z_pairs']+=pair['strict_Z_order']
            if pair['different_flow'] and pair['service_vector_affine']:coefficients[pair['coefficient']]+=1
    return dict(counts=dict(count),coefficients=dict(coefficients))


def audit_rows(rows):
    # Reconstruct weighted scores from stored rational matrices, not saved components.
    for r in rows:
        Z=list(map(F,r['Z']));Y=[F(v) if v is not None else None for v in r['Y']]
        values=[]
        for dx,du in zip(r['delta_X'],r['delta_U']):
            score=sum((Z[i]*F(dx[i])-(Y[i]*F(du[i])/r['periods'][i]**2 if Y[i] is not None else 0)
                       for i in range(len(Z))),F(0));values.append(score)
        assert values==list(map(F,r['G']))
        cp=r['owners'];legal=[i for i,ok in enumerate(r['legal']) if ok]
        assert values[r['actions'].index(r['B4'])]==max(values[j] for j in legal)
        assert values[r['actions'].index(r['B4'])]-values[r['actions'].index(r['Z_H'])]==F(r['gap_vs_Z_H'])
        for pair in r['pairs']:
            a=r['actions'].index(pair['a']);b=r['actions'].index(pair['b'])
            i=r['flow_ids'].index(cp[pair['a']]);j=r['flow_ids'].index(cp[pair['b']])
            dx=[F(x)-F(y) for x,y in zip(r['delta_X'][a],r['delta_X'][b])]
            c=F(pair['coefficient']) if pair['coefficient'] is not None else None
            affine=(all(v==0 for v in dx) if i==j else dx==[c*(int(k==i)-int(k==j)) for k in range(len(Z))])
            assert affine==pair['service_vector_affine']
            if affine and i!=j:
                time=sum((-(Y[k]/r['periods'][k]**2)*(F(r['delta_U'][a][k])-F(r['delta_U'][b][k]))
                          if Y[k] is not None else 0 for k in range(len(Z))),F(0))
                assert values[a]-values[b]==c*(Z[i]-Z[j])+time


def main():
    assert not OUT.exists();frozen=dict(read(PARENT/'delivery_manifest.json')['bindings']);verify(frozen)
    for p in (PARENT/'delivery_manifest.json',PROTO,COUNTER,INFO,*sorted(Path(__file__).parent.glob('*.py'))):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=frozen,source_worlds=['1/10','1/5'],tapes=40,
        fixed_reference_indices=[0,32,64,96],counterexamples=12,new_training=False,new_policy_evaluations=0,G8_original=False))
    begin=monotonic();reference_calls=main_calls=replays=0
    try:
        model=load_model_config(require_verified_gates=False);bundles=read(DRIFT/'private_tapes.json')
        totals={};checked=0
        for world in ('1/10','1/5'):
            grouped={'1/10':[],'1/5':[]}
            for i,bundle in enumerate(bundles):
                assert monotonic()-begin<=600,'frozen abnormal wall protection'
                old=read(DRIFT/'runs'/world.replace('/','_')/'stale'/f'tape{i}.json')
                states=replay(bundle['worlds'][world],world,old);replays+=1;rows=[]
                for k,(obs,ctx) in enumerate(states):
                    results={}
                    for p in ('1/10','1/5'):
                        m=replace(model,tb_failure_probability=F(p));O=OptimizedJointOpportunity(m).calculate(obs,ctx);main_calls+=1
                        r=decompose(obs,ctx,O);r.update(world=world,probability=p,tape=i,decision=k)
                        if p==world:assert r['B4']==old['actions'][k]['action']
                        if k in (0,32,64,96) and p==world:
                            reference=JointOpportunity(m).calculate(obs,ctx);reference_calls+=1
                            assert all(getattr(O,key)==getattr(reference,key) for key in SEMANTIC)
                        results[p]=r;grouped[p].append(r);rows.append(r)
                    assert results['1/10']['H']==results['1/5']['H']
                audit_rows(rows);checked+=len(rows)
                write(OUT/'components'/world.replace('/','_')/f'tape{i}.json',rows)
            totals[world]={p:summarize(rr) for p,rr in grouped.items()}
            print(dict(world=world,summary=totals[world]),flush=True)
        counter_rows=[]
        for old in read(COUNTER):
            obs,ctx=restore(old['public_observation'],old['context'])
            for p in ('1/10','1/5'):
                m=replace(model,tb_failure_probability=F(p));O=OptimizedJointOpportunity(m).calculate(obs,ctx);main_calls+=1
                reference=JointOpportunity(m).calculate(obs,ctx);reference_calls+=1
                assert all(getattr(O,key)==getattr(reference,key) for key in SEMANTIC)
                r=decompose(obs,ctx,O);r.update(index=old['index'],owners_pattern=old['owners'],history_counts=old['counts'],probability=p)
                counter_rows.append(r)
        audit_rows(counter_rows);write(OUT/'counterexamples.json',counter_rows)
        assert replays==80 and main_calls==20504 and reference_calls==344 and checked==20480
        write(OUT/'analysis.json',dict(trajectory_components=totals,counterexamples={p:summarize([r for r in counter_rows if r['probability']==p])
            for p in ('1/10','1/5')},full_replays=replays,primary_O_calls=main_calls,independent_O_calls=reference_calls,
            exact_rational_component_rows=checked+len(counter_rows),new_training=False,seconds=monotonic()-begin,G8_original=False))
        write(OUT/'decision.json',dict(passed=True,all80_archived_trajectories_preserved=True,
            all_components_independently_reaggregated=True,fixed344_reference_calls_passed=True,
            global_O_unnecessary_claim=False,global_optimality_claim=False,RL_increment_certified=False,
            scope='used development trajectories and retained three-candidate counterexamples',G8_original=False))
        print(read(OUT/'analysis.json'),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc),replays=replays,main_calls=main_calls,reference_calls=reference_calls));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()

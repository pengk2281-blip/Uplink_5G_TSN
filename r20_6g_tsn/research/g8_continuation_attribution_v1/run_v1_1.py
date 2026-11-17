from dataclasses import asdict
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from unittest.mock import patch
from .public_dp import PublicDP, Limit
from ..g8_public_contract_rule_v1 import run as engine
from ..g8_time_control_audit_v1.run import OUT as ROOTS, Forced
from ..g8_time_control_audit_v1.close import OUT as PARENT
from ..g8_time_control_audit_v1.review_v1_1 import load_intervention
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha, plain
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_legal_choice_review_v1.run import from_packets
from ...model.config import load_model_config
from ...baselines.base_scheduler import choose

OUT=BASE/'artifacts/g8_continuation_attribution_v1_1'
EngineScheduler=engine.Scheduler
PROTO=BASE/'docs/G8_CONTINUATION_ATTRIBUTION_V1_PROTOCOL.md'


def edf_action(row):
    cp={p['packet_id']:p for p in row['context']['candidates']}
    aa=[a for a,ok in zip(row['actions'],row['legal']) if ok and a!='idle']
    return min(aa,key=lambda a:(cp[a]['deadline_tick'],a)) if aa else 'idle'


class EDFTail(Forced):
    def __init__(self,observer,nominal,method,root,first):
        super().__init__(observer,nominal,method,root);self.first=first;self.tail_changes=0
    def select(self,ctx):
        result=super().select(ctx) if self.first=='warning' else EngineScheduler.select(self,ctx)
        j=len(self.rows)-1;row=self.rows[-1]
        if j==self.root['index']:
            assert plain(row['observation'])==self.root['observation'] and plain(row['context'])==self.root['context']
            assert row['action']==self.root['target' if self.first=='warning' else 'old_action']
        if self.root['index']<j<self.root['index']+4:
            target=edf_action(plain(row))
            if target!=row['action']:
                self.tail_changes+=1;row['original_EC_action']=row['action'];row['action']=target
                result=choose(ctx,next((p for p in ctx.candidates if p.packet_id==target),None),'frozen four-window H-EDF tail')
        return result


def existing(p,i,first):
    return load_intervention(p,i) if first=='warning' else read(engine.OUT/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json')


def local_metrics(obs,raw):
    expected=[F(0)]*5;nf=len(obs.flows);nt=sum(v.contract.has_time for v in obs.flows)
    for w,x,u in raw:
        average=time=F(0);missed=0;sat=0;rates=[]
        for i,v in enumerate(obs.flows):
            n=v.N+local_metrics.q[i];m=v.M+local_metrics.q[i]-x[i]
            rate=F(m,n) if n else F(0);rates.append(rate);missed+=m
            average+=max(F(0),rate-v.contract.epsilon)/nf;ok=rate<=v.contract.epsilon
            if v.contract.has_time:
                if local_metrics.masks[i]:
                    prior=v.U
                    if v.first_missed_deadline is not None:
                        prior+=max(0,obs.tick-max(v.watermark,v.first_missed_deadline+v.contract.survival_ticks+1))
                    total=prior+u[i]
                else:total=v.U+obs.tick-v.watermark
                time+=max(F(0),F(total,local_metrics.end)-v.contract.eta)/nt
                ok=ok and F(total,local_metrics.end)<=v.contract.eta
            sat+=ok
        vector=average,time,max(rates),F(missed),1-F(sat,nf)
        for j,v in enumerate(vector):expected[j]+=F(w)*v
    return tuple(expected)


def main():
    assert not OUT.exists();frozen=dict(read(PARENT/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (PARENT/'delivery_manifest.json',BASE/'artifacts/g8_continuation_attribution_v1/delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=frozen,roots=24,continuation_slots=3,nominal_probability='1/10',
        new_training=False,certification_access=False,previous_failed_partial_starts=1,previous_completed_executions=0,full_system_upper_bound_claim=False,G8_original=False))
    start=monotonic();executions=0
    try:
        roots=read(ROOTS/'public_roots.json');bundles=read(engine.DRIFT/'private_tapes.json')
        checks=[];runs=[];dp_rows=[];model=load_model_config(require_verified_gates=False)
        registered={p:{min(i for i,r in enumerate(rr) if r),max(i for i,r in enumerate(rr) if r)} for p,rr in roots.items()}
        for p,rr in roots.items():
            for i,root in enumerate(rr):
                if root is None:continue
                assert monotonic()-start<600
                for first in ('original','warning'):
                    old=existing(p,i,first);old_values=from_packets(old['packet_outcomes'],old['metrics'])
                    differences=[]
                    for j in range(root['index']+1,root['index']+4):
                        row=old['actions'][j];wanted=edf_action(row)
                        checks.append(dict(world=p,tape=i,first=first,index=j,EC=row['action'],EDF=wanted,equal=row['action']==wanted))
                        if wanted!=row['action']:differences.append(j)
                    if differences or i in registered[p]:
                        with patch.object(engine,'Scheduler',lambda observer,nominal,method:EDFTail(observer,nominal,method,root,first)):
                            sim,new=engine.run_trial(bundles[i]['worlds'][p],p,'EC')
                        executions+=1
                        assert plain(new['actions'][:root['index']])==old['actions'][:root['index']]
                        assert new['actions'][root['index']]['action']==old['actions'][root['index']]['action']
                        new_values=from_packets(new['packet_outcomes'],new['metrics'])
                        if not differences:
                            assert sim.scheduler.tail_changes==0
                            for key in ('actions','metrics','packet_outcomes','distribution_queries','online_reference_calls'):
                                assert plain(new[key])==old[key],f'replay {p}/{i}/{first}/{key}'
                        write(OUT/'replays'/p.replace('/','_')/first/f'tape{i}.json',new)
                    else:
                        new_values=old_values
                    runs.append(dict(world=p,tape=i,first=first,tail_differences=differences,
                        baseline={k:str(old_values[k]) for k in engine.KEYS},
                        EDF_minus_EC={k:str(new_values[k]-old_values[k]) for k in engine.KEYS},
                        full_replay=bool(differences or i in registered[p]),
                        exact_action_identity_reuse=not bool(differences)))
                obs,ctx=restore(root['observation'],root['context'])
                try:
                    problem=PublicDP(model,obs,ctx)
                    assert set(problem.allowed(0,problem.initial))==set(problem.root_actions)
                    raw=existing(p,i,'original')['actions'][root['index']]['distribution']
                    # Full per-action terminal laws, including mass and time, match prior independent references.
                    for action,law in zip(raw['actions'],raw['leaves']):
                        a=problem.ids.index(action) if action!='idle' else None
                        assert engine.rational(problem.edf_force(0,problem.initial,a))==law
                    local_metrics.q=problem.q;local_metrics.end=problem.end;local_metrics.masks=problem.view.time_masks
                    baseline=local_metrics(obs,raw['leaves'][raw['actions'].index(root['old_action'])])
                    oldcost=F(existing(p,i,'original')['actions'][root['index']]['expected_cohort_costs'][raw['actions'].index(root['old_action'])])
                    assert baseline[0]+baseline[1]==oldcost
                    points=problem.frontier(0,problem.initial);best=problem.best_J(0,problem.initial)
                    assert best==min(v[0]+v[1] for v in points)==problem.brute_J(0,problem.initial)
                    assert best<=oldcost
                    improving=[v for v in points if v[1]<baseline[1] and all(v[j]<=baseline[j] for j in (0,2,3,4))]
                    mixture=dict(status='excluded_by_exact_J_lower_bound',possible=False) if best==oldcost else None
                    if mixture is None:
                        from scipy.optimize import linprog
                        import numpy as np
                        result=linprog([float(v[1]) for v in points],A_ub=np.array([[float(v[j]) for v in points] for j in (0,2,3,4)]),
                            b_ub=[float(baseline[j]) for j in (0,2,3,4)],A_eq=np.ones((1,len(points))),b_eq=[1.],bounds=(0,None),method='highs')
                        mixture=dict(status=int(result.status),message=result.message,numerical_tolerance=1e-9,
                            possible=bool(result.success and result.fun<float(baseline[1])-1e-9),
                            minimum_time=float(result.fun) if result.success else None,
                            exact_infeasibility_proof=False)
                    dp_rows.append(dict(world=p,tape=i,completed=True,end=problem.end,depth=4,known_packets=len(problem.pp),
                        baseline=list(map(str,baseline)),pareto=[list(map(str,v)) for v in points],
                        min_J=str(best),EC_J=str(oldcost),EC_is_exact_min_J=best==oldcost,
                        deterministic_joint_improvement=bool(improving),randomized_joint_improvement=mixture,
                        states=problem.nodes,candidate_vectors=problem.combinations,independent_exhaustive_nodes=problem.brute_nodes))
                except Limit as exc:
                    dp_rows.append(dict(world=p,tape=i,completed=False,unknown_reason=str(exc)))
        write(OUT/'continuation_checks.json',checks);write(OUT/'paired_results.json',runs);write(OUT/'local_DP.json',dp_rows)
        assert len(checks)==144 and len(runs)==48 and len(dp_rows)==24
        completed=[r for r in dp_rows if r['completed']]
        write(OUT/'analysis.json',dict(frozen_roots=24,first_action_branches=48,tail_windows_checked=len(checks),
            realized_EC_EDF_action_differences=sum(not r['equal'] for r in checks),
            end_to_end_metric_changed=sum(any(F(v)!=0 for v in r['EDF_minus_EC'].values()) for r in runs),
            new_full_executions=executions,identity_reused_without_execution=48-executions,
            local_DP_completed=len(completed),local_DP_unknown=24-len(completed),
            EC_exact_local_J_optimum=sum(r['EC_is_exact_min_J'] for r in completed),
            local_deterministic_joint_improvements=sum(r['deterministic_joint_improvement'] for r in completed),
            local_randomized_joint_improvements=sum(r['randomized_joint_improvement']['possible'] for r in completed),
            total_DP_states=sum(r['states'] for r in completed),
            full_system_reachability='unknown',hard_overload_proved=False,
            correct_online_model_cost_measured=False,new_RL_training=False,seconds=monotonic()-start,G8_original=False))
        write(OUT/'decision.json',dict(passed=True,
            causal_realized_four_window_continuation_mismatch_supported=any(not r['equal'] for r in checks),
            local_DP_is_full_session_bound=False,RL_admission_gates_passed=False,
            no_training_due_to_missing_joint_gain_and_cost_evidence=True,G8_original=False))
        print(read(OUT/'analysis.json'),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc),new_full_executions=executions));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()

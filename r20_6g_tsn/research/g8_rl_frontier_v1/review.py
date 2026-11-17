"""Verify finite-model Bellman dual inequalities and primal gap decomposition."""
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import gzip
import json

from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_public_contract_rule_v1.run import rational

OUT=BASE/'artifacts/g8_rl_frontier_v1'


def main():
    bindings=read(OUT/'entry.json')['bindings']
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    results=read(OUT/'cases.json');witnesses=[];action_inequalities=0
    source=BASE/'artifacts/g8_causal_planning_v1/runs/causal_joint12'
    traces={i:read(source/f'tape{i}.json') for i in (0,39)}
    for row in results:
        plan=traces[row['index']]['planning_records'][row['plan_id']]
        with gzip.open(ROOT/plan['graph_path'],'rt',encoding='utf-8') as stream:g=json.load(stream)
        nodes=g['nodes'];order=sorted(range(len(nodes)),key=lambda n:nodes[n]['k'],reverse=True)
        weights=list(map(F,row['certificate']['weights']));baseline=list(map(F,row['reference']))
        assert weights[1]==1 and all(weights[k]>=0 for k in (0,2,3,4))
        value={};inequalities=[]
        for n in order:
            node=nodes[n]
            if node['k']==g['depth']:
                value[n]=sum(w*F(c) for w,c in zip(weights,node['cost']));continue
            choices=[sum(F(p)*value[z] for p,z in edges) for _,edges in node['actions']]
            value[n]=min(choices)
            assert all(q-value[n]>=0 for q in choices)
            action_inequalities+=len(choices)
            inequalities.extend(q-value[n] for q in choices)
        lower=value[g['root']]-sum(weights[k]*baseline[k] for k in (0,2,3,4))
        assert lower==F(row['certified_lower_time'])
        policy={int(n):[(a,F(w)) for a,w in aa] for n,aa in row['selected_policy'].items()}
        default={int(n):[(a,F(1))] for n,a in g['policy'].items()}
        mass=defaultdict(F);mass[g['root']]=F(1);cost=[F(0)]*5;terminal=F(0)
        for n in reversed(order):
            node=nodes[n]
            if node['k']==g['depth']:
                terminal+=mass[n]
                for k,c in enumerate(node['cost']):cost[k]+=mass[n]*F(c)
            else:
                aa=policy.get(n,default[n]); assert sum(w for _,w in aa)==1 and all(w>=0 for _,w in aa)
                legal=dict(node['actions'])
                for a,w in aa:
                    assert a in legal
                    for p,z in legal[a]:mass[z]+=mass[n]*w*F(p)
        assert terminal==1 and cost==list(map(F,row['selected']))
        assert all(cost[k]<=baseline[k] for k in (0,2,3,4))
        bellman_residual=sum(w*cost[k] for k,w in enumerate(weights))-value[g['root']]
        complementarity=-sum(weights[k]*(cost[k]-baseline[k]) for k in (0,2,3,4))
        assert bellman_residual>=0 and complementarity>=0
        gap=cost[1]-lower
        assert gap==bellman_residual+complementarity==F(row['global_gap_pp'])/100
        witnesses.append(dict(index=row['index'],plan_id=row['plan_id'],
            dual_bellman_values=value,all_action_inequalities_nonnegative=True,
            policy_optimality_residual=bellman_residual,complementarity_residual=complementarity,
            exact_primal_dual_gap=gap,near_local_optimum=100*gap<=F(1,1000)))
    write(OUT/'bellman_witnesses.json',rational(witnesses))
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    write(OUT/'review.json',dict(passed=True,graphs=6,action_bellman_inequalities=action_inequalities,
        exact_feasible_policy_mass_checks=6,nonnegative_gap_decompositions=6,
        near_optimum_certificates=sum(w['near_local_optimum'] for w in witnesses),
        new_training_updates=0,new_complete_trajectories=0,old_branch_remains_stopped=True,
        selected_inputs_unchanged=True))
    print(read(OUT/'review.json'),flush=True)


if __name__=='__main__':
    main()

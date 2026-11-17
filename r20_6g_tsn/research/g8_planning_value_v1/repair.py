"""Exact small-polytope recovery of two rounded LP witnesses; no new graph."""
from fractions import Fraction as F
from itertools import product,combinations
from pathlib import Path
from time import monotonic
from .run import OUT as SOURCE,PRE,make,bindings
from .review import OUT as PARENT,SavedGraph,receiver_value
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write
from ..g8_three_arm_mvp_v1.run import seal
from ..g8_public_contract_rule_v1.run import rational

OUT=BASE/'artifacts/g8_planning_value_rational_repair_v1'


def linear(A,b):
    n=len(b);M=[list(a)+[v] for a,v in zip(A,b)]
    for k in range(n):
        pivot=next((j for j in range(k,n) if M[j][k]),None)
        if pivot is None:return None
        M[k],M[pivot]=M[pivot],M[k];q=M[k][k];M[k]=[v/q for v in M[k]]
        for j in range(n):
            if j==k:continue
            q=M[j][k]
            if q:M[j]=[a-q*b for a,b in zip(M[j],M[k])]
    return tuple(M[j][-1] for j in range(n))


def exact_mixture(vectors,baseline):
    K=len(vectors);constraints=[]
    for i in (0,2,3,4):constraints.append(tuple(v[i]-baseline[i] for v in vectors))
    for j in range(K):constraints.append(tuple(F(-int(i==j)) for i in range(K)))
    best=None;vertices=0
    for chosen in combinations(range(len(constraints)),K-1):
        x=linear([[F(1)]*K,*[constraints[i] for i in chosen]],[F(1),*[F(0)]*(K-1)])
        if x is None or any(sum(a*b for a,b in zip(row,x))>0 for row in constraints):continue
        vv=tuple(sum(x[j]*vectors[j][i] for j in range(K)) for i in range(5));vertices+=1
        if best is None or (vv[1],x)<(best[1][1],best[0]):best=x,vv
    assert best is not None
    return best,vertices


def main():
    assert not OUT.exists() and read(PARENT/'decision.json')['review_passed'];frozen=bindings(PARENT)
    write(OUT/'entry.json',dict(bindings=frozen,scope='only unknown_numeric_witness on existing active support',
        maximum_mixed_states=2,maximum_component_policies=5,new_graphs=0,new_rollouts=0,training=False,G8_original=False))
    start=monotonic();answers=[];independent=branches=0
    try:
        inputs=read(PRE/'pure_inputs.json');cases=read(SOURCE/'all_results.json')
        for r,case in zip(inputs,cases):
            target=case['depths']['12']
            if target['status']!='complete':continue
            tasks=[]
            if target['joint']['status']=='unknown_numeric_witness':tasks.append(('native12',target['joint'],tuple(map(F,target['F']))))
            if case['common12']['status']=='complete' and case['common12']['joint_vs_F8']['status']=='unknown_numeric_witness':
                tasks.append(('common12',case['common12']['joint_vs_F8'],tuple(map(F,case['common12']['vectors']['F8']))))
            if not tasks:continue
            g=SavedGraph(ROOT/target['graph_path'],make(r,12));checked={}
            for name,old,b in tasks:
                active={int(n):[(a,F(w)) for a,w in aa] for n,aa in old['candidate_policy'].items()}
                mixed=sorted(n for n,aa in active.items() if len(aa)>1)
                if len(mixed)>2 or any(len(active[n])!=2 for n in mixed):
                    answers.append(dict(index=r['index'],target=name,status='unknown_support_size'));continue
                fixed={n:aa[0][0] for n,aa in active.items() if len(aa)==1};components=[];selectors=[]
                for choice in product((0,1),repeat=len(mixed)):
                    policy={n:fixed.get(n,g.policy[n]) for n,node in enumerate(g.nodes) if node['k']<12}
                    for n,bit in zip(mixed,choice):policy[n]=active[n][bit][0]
                    vv=g.evaluate(lambda n,node:policy[n]);components.append(vv);selectors.append(policy)
                    signature=tuple(sorted(policy.items()))
                    if signature not in checked:
                        original=g.policy;g.policy=policy
                        try:actual,nleaves=receiver_value(g,'DP')
                        finally:g.policy=original
                        assert actual==vv;checked[signature]=True;independent+=1;branches+=nleaves
                # Include the already validated reference as a guaranteed
                # feasible convex component, without rounding any cost.
                components.append(b)
                (weights,value),vertices=exact_mixture(components,b)
                assert all(value[i]<=b[i] for i in (0,2,3,4))
                gain=b[1]-value[1];assert gain<=F(old['certificate']['time_gain_upper_bound'])
                answers.append(dict(index=r['index'],target=name,status='exact_joint_witness' if gain>0 else 'unknown_no_recovered_gain',
                    mixed_nodes=mixed,component_choices=list(product((0,1),repeat=len(mixed))),component_vectors=components,
                    reference_component_last=True,initial_mixture=weights,candidate=value,candidate_time_gain=gain,
                    feasible_vertices=vertices,all_constraints_exact=True,independent_components_replayed=len(checked)))
            print('rational repair checked',r['index'],flush=True)
        write(OUT/'recovered_witnesses.json',rational(answers))
        write(OUT/'decision.json',dict(completed=True,targets=len(answers),exact_joint_recoveries=sum(a['status']=='exact_joint_witness' for a in answers),
            independent_component_policies=independent,receiver_terminal_branches=branches,seconds=monotonic()-start,
            new_graphs=0,new_rollouts=0,training=False,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()

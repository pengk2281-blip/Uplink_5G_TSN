import json,gzip
from pathlib import Path
from fractions import Fraction as F
from hashlib import sha256
from time import monotonic

BASE=Path(__file__).resolve().parents[2];ROOT=BASE.parent
OLD=BASE/'artifacts/g8_rl_feedback_estimator_v1'
SOURCE=BASE/'artifacts/g8_rl_greedy_repair_v1'
OUT=BASE/'artifacts/g8_rl_boundary_readonly_v1'
PRIOR=(F(1),F(0),F(0),F(0),F(0))


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return sha256(p.read_bytes()).hexdigest()
def rational(v):
    if isinstance(v,F):return str(v)
    if isinstance(v,dict):return {k:rational(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [rational(x) for x in v]
    return v
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(rational(v),f,ensure_ascii=False,indent=2)


def main():
    started=monotonic();assert not OUT.exists()
    parent=OLD/'closure_manifest.json';receipt=read(OLD/'readonly_closure_receipt.json')
    assert receipt['passed'] and receipt['closure_manifest_sha256']==sha(parent)
    bindings=dict(read(parent)['bindings']);assert len(bindings)==7478
    for n,h in bindings.items():assert sha(ROOT/n)==h,n
    results=[]
    for k in (1,2):
        full=read(SOURCE/'full'/f'graph{k}_lexicographic.json')
        fullq={(r['node'],a):tuple(map(F,q)) for r in full['Q_rows'] for a,q in r['actions']}
        fullpolicy={int(n):a for n,a in full['policy'].items()}
        scope=read(SOURCE/f'graph{k}_scope.json')
        with gzip.open(ROOT/scope['graph_path'],'rt',encoding='utf-8') as f:raw=json.load(f)
        for seed in (42,43,44):
            table=read(OLD/'tables'/f'g{k}_s{seed}_B_M.json')
            counts={(r['node'],a):c for r in table['rows'] for a,q,c in r['actions']}
            choices={r['node']:tuple(a for a,q,c in r['actions']) for r in table['rows']}
            support={n:any(counts[n,a] for a in aa) for n,aa in choices.items()}
            targets=read(OLD/'targets'/f'g{k}_s{seed}_B_M.json')
            local=[];boundary_states=set();static_edges=0
            for target in targets:
                n=target['node'];a=target['action'];mass=F(0);bias=[F(0)]*5;exits=[]
                edges=next(ee for action,ee in raw['nodes'][n]['actions'] if action==a)
                for p,z in edges:
                    static_edges+=1;p=F(p)
                    if raw['nodes'][z]['k']==raw['depth'] or support[z]:continue
                    boundary_states.add(z);mass+=p
                    v=fullq[z,fullpolicy[z]]
                    difference=tuple(x-y for x,y in zip(PRIOR,v))
                    for j in range(5):bias[j]+=p*difference[j]
                    exits.append(dict(child=z,probability=p,action_count=len(choices[z]),
                        frozen_optimal_continuation=v,prior_minus_frozen_value=difference))
                assert mass==F(target['unknown_successor_mass'])
                if exits:local.append(dict(node=n,action=a,unknown_mass=mass,exits=exits,
                    direct_boundary_vector_discrepancy=tuple(bias)))
            unknown=[key for key,c in counts.items() if c==0]
            compare={name:sum((fullq[key][0]<1 if name=='prior_time_above' else fullq[key][0]>1 if name=='prior_time_below' else fullq[key][0]==1) for key in unknown)
                     for name in ('prior_time_above','prior_time_below','prior_time_equal')}
            sign=lambda j:dict(above=sum(PRIOR[j]>fullq[key][j] for key in unknown),
                below=sum(PRIOR[j]<fullq[key][j] for key in unknown),equal=sum(PRIOR[j]==fullq[key][j] for key in unknown))
            deployments=[]
            for kind in ('B_D','O_M','B_M','exact_sides'):
                p=OLD/'evaluations'/f'g{k}_s{seed}_{kind}.json'
                if not p.exists():continue
                e=read(p)['evaluation'];unknown_rows=e['visited_support_violating_states']
                forced=sum((F(r['occupancy']) for r in unknown_rows if len(choices[r['node']])==1),F(0))
                competitive=sum((F(r['occupancy']) for r in unknown_rows if len(choices[r['node']])>1),F(0))
                assert forced+competitive==F(e['expected_unvisited_action_decisions_per_path'])
                deployments.append(dict(kind=kind,forced_unknown_decisions=forced,
                    competitive_unknown_decisions=competitive,
                    competitive_unknown_rows=[r for r in unknown_rows if len(choices[r['node']])>1]))
            unseen_competitive=[dict(node=n,action=a,frozen_Q=fullq[n,a]) for n,a in unknown if len(choices[n])>1]
            result=dict(plan=k,seed=seed,visited_rows=len(targets),unknown_rows=len(unknown),
                direct_boundary_rows=len(local),distinct_boundary_states=len(boundary_states),
                forced_boundary_states=sum(len(choices[n])==1 for n in boundary_states),
                competitive_boundary_states=sum(len(choices[n])>1 for n in boundary_states),
                unknown_time_prior_comparison=compare,unknown_side_prior_comparison=[sign(j) for j in range(1,5)],
                unknown_time_frozen_min=min(fullq[key][0] for key in unknown),
                unknown_time_frozen_max=max(fullq[key][0] for key in unknown),
                unknown_competitive_rows=unseen_competitive,deployments=deployments,
                boundary_details=local,static_edge_records_read=static_edges,
                interpretation='Direct local discrepancy uses frozen optimal continuation, not a newly evaluated counterfactual; no root propagation or policy inference.')
            results.append(result)
            print(dict(plan=k,seed=seed,boundary_rows=len(local),boundary_states=len(boundary_states),
                competitive_boundary_states=result['competitive_boundary_states'],unknown_competitive_actions=len(unseen_competitive),
                prior_time=compare,deployments=[(d['kind'],float(d['forced_unknown_decisions']),float(d['competitive_unknown_decisions'])) for d in deployments]),flush=True)
    save(OUT/'observations.json',results)
    for n,h in bindings.items():assert sha(ROOT/n)==h,n
    save(OUT/'input_audit.json',dict(passed=True,parent_bindings_verified=len(bindings),
        parent_manifest_sha256=sha(parent),new_Q_updates=0,new_value_propagations=0,
        new_policy_evaluations=0,new_paths=0,new_real_training=0,
        readonly_metadata_joins=6,static_edge_records_read=sum(r['static_edge_records_read'] for r in results),
        old_budget_counts_unchanged=dict(backups=11830,audit_backups=11830,graph_passes=96),
        old_real_task_starts=578,seconds=monotonic()-started))


if __name__=='__main__':main()

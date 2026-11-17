from .core import *


def independent_target(s,values,visits,n,a,feedback,censor=False,deploy=False):
    """No estimator selector, compressed kernel or target routine is reused."""
    def child(z):
        available=list(s.layout[z]) if deploy else [b for b in s.layout[z] if visits[z,b]>0]
        if not available:return list(PRIOR),True
        best=min(tuple(values[z,b]) for b in available)
        tied=[b for b in available if tuple(values[z,b])==best]
        selected=sorted(tied,key=lambda b:(b!=s.g.reference[z],b is None,b if b is not None else 10**30))[0]
        return values[z,selected],False
    ans=[F(0)]*5;unknown=F(0)
    if feedback=='D':
        observations=s.observations[n,a];m=0
        for z,episode,recorded_cost in observations:
            m+=1
            if s.g.nodes[z]['k']==s.g.depth:
                v=list(recorded_cost)
                if censor and episode==97:v[0]=F(0)
                missing=False
            else:v,missing=child(z)
            ans=[x+(y-x)/m for x,y in zip(ans,v)]
            unknown+=(F(missing)-unknown)/m
    else:
        edges=next(ee for action,ee in s.g.nodes[n]['actions'] if action==a)
        terms=[];unknown_terms=[]
        for weight,z in edges:
            if s.g.nodes[z]['k']==s.g.depth:v=s.g.vector(s.g.nodes[z]['cost']);missing=False
            else:v,missing=child(z)
            terms.append([weight*x for x in v]);unknown_terms.append(weight*missing)
        ans=[sum(t[j] for t in terms) for j in range(5)];unknown=sum(unknown_terms,F(0))
    return tuple(ans),unknown


def final_compare(s,table,values,visits):
    policy=policy_of(table)
    for row in table['rows']:
        n=row['node']
        for a,q,c in row['actions']:
            assert tuple(values[n,a])==tuple(q) and visits[n,a]==c==s.counts[n][a]
        all_actions=s.layout[n];best=min(tuple(values[n,a]) for a in all_actions)
        tied=[a for a in all_actions if tuple(values[n,a])==best]
        choice=sorted(tied,key=lambda a:(a!=s.g.reference[n],a is None,a if a is not None else 10**30))[0]
        assert policy[n]==choice
    assert digest(rows_of(s,{n:{a:tuple(values[n,a]) for a in aa} for n,aa in s.layout.items()},s.counts))==table['rows_hash']


def audit_estimator(s,table,trace,budget):
    kind=table['kind'];label=table['label'];censor=table.get('censor',False)
    values={(n,a):list(PRIOR) for n,aa in s.layout.items() for a in aa}
    visits={(n,a):0 if kind=='O_M' else s.counts[n][a] for n,aa in s.layout.items() for a in aa}
    index=0
    if kind=='O_M':
        for path in s.d.paths:
            for j in range(11,-1,-1):
                step=path['steps'][j];n=step['node'];a=step['action'];key=(n,a)
                target,missing=independent_target(s,values,visits,n,a,'M')
                visits[key]+=1;alpha=F(1,visits[key])
                values[key]=[x+alpha*(y-x) for x,y in zip(values[key],target)]
                r=trace[index];index+=1
                assert r['node']==n and r['action']==a and r['target']==target
                assert r['unknown_successor_mass']==missing and r['Q']==tuple(values[key]) and r['count']==visits[key]
                budget.backup(True)
    else:
        budget.graph('batch_independent/'+label)
        # Derive the order independently from original state depths, not s.order.
        for depth in range(s.g.depth-1,-1,-1):
            for n in sorted(s.layout):
                if s.g.nodes[n]['k']!=depth:continue
                aa=sorted(s.layout[n],key=lambda a:(a!=s.g.reference[n],a is None,a if a is not None else 10**30))
                for a in aa:
                    if not visits[n,a]:continue
                    target,missing=independent_target(s,values,visits,n,a,kind[-1],censor)
                    values[n,a]=list(target);r=trace[index];index+=1
                    assert r['node']==n and r['action']==a and r['target']==target
                    assert r['unknown_successor_mass']==missing
                    budget.backup(True)
        assert index==len(s.seen)
    assert index==len(trace)
    final_compare(s,table,values,visits)
    return dict(label=label,passed=True,independent_backups=index,full_five_cost_and_count_match=True,
                unknown_boundary_masses_exact=True,final_DAG_operator_residual_zero=kind!='O_M',
                table_sha256=sha(OUT/'tables'/f'{label}.json'))


def audit_sides(s,table,full,budget):
    values={};visits={};changed=0
    for n,aa in s.layout.items():
        for a in aa:
            before=s.oldq[n][a];expected=before
            if n in (0,1,3):
                expected=(before[0],)+full[n][a][1:];budget.side(True);changed+=1
            values[n,a]=list(expected);visits[n,a]=s.counts[n][a]
    assert changed==6;final_compare(s,table,values,visits)
    return dict(label=table['label'],passed=True,controlled_rows=changed,time_values_unchanged=True,
                other_states_unchanged=True,all_counts_unchanged=True)


def audit_residuals(s,records,budget):
    budget.graph(f'residual_independent/g{s.k}_s{s.seed}')
    values={(n,a):list(s.oldq[n][a]) for n,aa in s.layout.items() for a in aa}
    counts={(n,a):s.counts[n][a] for n,aa in s.layout.items() for a in aa}
    for row in records:
        n=row['node'];a=row['action'];old=values[n,a]
        d,u=independent_target(s,values,counts,n,a,'D')
        m,v=independent_target(s,values,counts,n,a,'M')
        g,w=independent_target(s,values,counts,n,a,'M',deploy=True)
        assert (d,m,g,u,v,w)==(row['empirical_target'],row['model_backup_target'],row['model_deploy_target'],
                                 row['empirical_unknown_mass'],row['model_unknown_mass'],row['deploy_empty_support_mass'])
        for j in range(5):
            x=old[j]-d[j];y=d[j]-m[j];z=m[j]-g[j]
            assert (x,y,z,x+y+z)==(row['historical_target_residual'][j],row['feedback_target_difference'][j],
                                  row['deployment_target_difference'][j],row['total'][j])
    return dict(plan=s.k,seed=s.seed,passed=True,rows=len(records),identity_exact=True)


def audit_full(g,full,budget):
    budget.graph(f'full_saved_Bellman/{g.plan}/independent')
    q={(r['node'],a):tuple(map(F,v)) for r in full['Q_rows'] for a,v in r['actions']}
    policy={int(n):a for n,a in full['policy'].items()}
    for n in reversed(g.raw['order']):
        node=g.nodes[n]
        if node['k']==g.depth:continue
        for a,edges in node['actions']:
            expected=[F(0)]*5
            for weight,z in edges:
                v=g.vector(g.nodes[z]['cost']) if g.nodes[z]['k']==g.depth else q[z,policy[z]]
                for j,x in enumerate(v):expected[j]+=weight*x
            assert tuple(expected)==q[n,a]
        best=min(q[n,a] for a in g.actions[n]);ties=[a for a in g.actions[n] if q[n,a]==best]
        assert policy[n]==sorted(ties,key=lambda a:(a!=g.reference[n],a is None,a if a is not None else 10**30))[0]
    return dict(plan=g.plan,passed=True,saved_policy_only=True,new_optimization=False)

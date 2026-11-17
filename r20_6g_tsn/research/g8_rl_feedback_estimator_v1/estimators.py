from .core import *


def batch(s,feedback,budget,censor=False):
    kind='B_'+feedback;label=f'g{s.k}_s{s.seed}_{kind}'+('_C97T0' if censor else '')
    budget.begin(kind,label);budget.graph('batch/'+label)
    q=s.empty();labels=s.terminal_labels(censor);trace=[]
    for n,a in s.order:
        target,unknown=s.target(q,s.counts,n,a,feedback,labels)
        q[n][a]=target;budget.backup()
        trace.append(dict(node=n,action=a,target=target,unknown_successor_mass=unknown))
    save(OUT/'targets'/f'{label}.json',trace)
    table=save_table(s,q,s.counts,label,kind,dict(censor=censor,
        privileged_model_feedback=feedback=='M',operator_residual_zero_by_reverse_DAG=True))
    return table,trace


def online_model(s,budget):
    label=f'g{s.k}_s{s.seed}_O_M';budget.begin('O_M',label)
    q=s.empty();counts={n:{a:0 for a in aa} for n,aa in s.layout.items()};trace=[]
    for p in s.d.paths:
        for j in range(11,-1,-1):
            step=p['steps'][j];n=step['node'];a=step['action']
            target,unknown=s.target(q,counts,n,a,'M');m=counts[n][a]+1
            q[n][a]=tuple((x*(m-1)+y)/m for x,y in zip(q[n][a],target));counts[n][a]=m
            budget.backup()
            trace.append(dict(episode=p['episode'],depth=j,node=n,action=a,target=target,
                              unknown_successor_mass=unknown,Q=q[n][a],count=m))
    save(OUT/'targets'/f'{label}.json',trace)
    return save_table(s,q,counts,label,'O_M',dict(privileged_model_feedback=True)),trace


def sides(s,full,budget):
    assert s.k==1;label=f'g1_s{s.seed}_exact_sides'
    q={n:dict(row) for n,row in s.oldq.items()}
    assert {n for n,aa in s.layout.items() if len(aa)>1}=={0,1,3}
    changes=[]
    for n in (0,1,3):
        for a in s.layout[n]:
            before=q[n][a];q[n][a]=(before[0],)+full[n][a][1:];budget.side()
            changes.append(dict(node=n,action=a,before=before,after=q[n][a]))
    return save_table(s,q,s.counts,label,'exact_sides',dict(privileged_optimal_side_labels=True)),changes


def residuals(s,budget):
    label=f'g{s.k}_s{s.seed}';budget.graph('residual/'+label)
    result=[];labels=s.terminal_labels(False)
    for n,a in s.seen:
        q=s.oldq[n][a]
        d,u=s.target(s.oldq,s.counts,n,a,'D',labels)
        m,v=s.target(s.oldq,s.counts,n,a,'M')
        g,w=s.target(s.oldq,s.counts,n,a,'M',deploy=True)
        parts=[tuple(x-y for x,y in zip(q,d)),tuple(x-y for x,y in zip(d,m)),tuple(x-y for x,y in zip(m,g))]
        total=tuple(x-y for x,y in zip(q,g))
        assert total==tuple(sum(part[j] for part in parts) for j in range(5))
        result.append(dict(node=n,action=a,Q=q,empirical_target=d,model_backup_target=m,model_deploy_target=g,
            historical_target_residual=parts[0],feedback_target_difference=parts[1],deployment_target_difference=parts[2],
            total=total,empirical_unknown_mass=u,model_unknown_mass=v,deploy_empty_support_mass=w))
    save(OUT/'residuals'/f'{label}.json',result)
    return result


def full_check(g,full,budget):
    budget.graph(f'full_saved_Bellman/{g.plan}/primary')
    policy={int(n):a for n,a in full['policy'].items()}
    rows={r['node']:{a:tuple(map(F,q)) for a,q in r['actions']} for r in full['Q_rows']}
    assert set(rows)==set(g.actions)
    values={n:rows[n][policy[n]] for n in rows}
    for n,node in enumerate(g.nodes):
        if node['k']==g.depth:values[n]=g.vector(node['cost'])
    for n,aa in g.actions.items():
        for a,edges in g.nodes[n]['actions']:
            target=tuple(sum(p*values[z][j] for p,z in edges) for j in range(5))
            assert rows[n][a]==target
        assert policy[n]==min(aa,key=lambda a:(rows[n][a],g.tie(n,a)))
    assert values[g.root]==tuple(map(F,full['root_vector']))
    return rows

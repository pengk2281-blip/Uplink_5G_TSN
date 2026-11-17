"""Separate reconstruction; does not invoke Case.run or its selector/update."""
from .common import *


def audit_case(case,budget):
    d=case.data;prior=(F(case.init),F(0),F(0),F(0),F(0))
    values={n:{a:prior for a in aa} for n,aa in d.layout.items()}
    visits={n:{a:0 for a in aa} for n,aa in d.layout.items()}
    initial={n:{a:F(1) for a in aa} for n,aa in d.layout.items()}
    event_mass={n:{a:F(0) for a in aa} for n,aa in d.layout.items()}
    for path in d.paths:
        budget.check();cost=tuple(map(F,path['terminal_vector']))
        if case.censor and path['episode']==97:cost=(F(0),)+cost[1:]
        indicator=F((d.plan,d.seed,path['episode'])==(2,43,97))
        for index in range(11,-1,-1):
            record=path['steps'][index];n=record['node'];a=record['action'];b=F(0);w=indicator
            if case.method=='MC' or index==11:goal=cost
            else:
                nxt=record['child']
                if case.method=='A_log':act=path['steps'][index+1]['action']
                else:
                    candidates=list(values[nxt])
                    if case.method=='M_seen':candidates=[x for x in candidates if visits[nxt][x]!=0]
                    best_value=min(values[nxt][x] for x in candidates)
                    equal=[x for x in candidates if values[nxt][x]==best_value]
                    act=min(equal,key=lambda x:d.tie(nxt,x))
                if case.method!='M_all':assert visits[nxt][act]>0
                goal=values[nxt][act];b=initial[nxt][act];w=event_mass[nxt][act]
            count=visits[n][a]+1;alpha=F(1,count)
            values[n][a]=tuple(x+alpha*(y-x) for x,y in zip(values[n][a],goal))
            initial[n][a]+=alpha*(b-initial[n][a]);event_mass[n][a]+=alpha*(w-event_mass[n][a]);visits[n][a]=count
            budget.audit_backup()
    assert visits==case.N and values==case.Q and initial==case.B and event_mass==case.W
    saved=read(OUT/'tables'/f'{case.label}.json');assert saved['Q_count_hash']==digest(case.base_rows())
    assert saved['source_trace_hash']==digest(case.rows()) and saved['policy_hash']==digest(case.policy())
    assert read(OUT/'traces'/f'{case.label}.json')==rational(case.trace)
    return dict(label=case.label,passed=True,backups=1536,all_five_costs_counts_and_source_weights_match=True)

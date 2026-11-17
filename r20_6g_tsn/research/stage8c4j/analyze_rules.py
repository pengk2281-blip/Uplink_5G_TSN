"""Full-trajectory rule separation before any policy design."""
from itertools import permutations
from collections import Counter
from fractions import Fraction as F
from .common import *

def f(x):return None if x is None else F(x)
def improvement(a,b,k):
    x,y=f(a[k]),f(b[k])
    return None if x is None else y-x if k in ('on_time_ratio','satisfied_ratio') else x-y

def main():
    rows=read(OUT/'rule_summary.json');by={(r['scenario'],r['rule'],r['tape']):r for r in rows};grid=read(OUT/'grid.json')
    feasible={r['id']:r for r in read(OUT/'feasibility.json')['rows'] if r['region']!='I'}
    sep=[]; contrasts=[];trigger=[];agg={}
    for s in grid:
        sid=s['id']
        if sid not in feasible:continue
        rr=[]
        for old,new in permutations(('B0','B1','B2','B3','B4'),2):
            aa=[by[sid,old,t]['metrics'] for t in range(3)];bb=[by[sid,new,t]['metrics'] for t in range(3)]
            differences={k:[improvement(a,b,k) for a,b in zip(aa,bb)] for k in ('on_time_ratio','worst_flow_miss','average_excess','satisfied_ratio','time_excess')}
            good_ot=all(v>=-F(1,100) for v in differences['on_time_ratio'])
            consistent=[k for k in ('worst_flow_miss','average_excess') if all(v>=F(1,200) for v in differences[k])]
            crossings=[sum((not x['satisfied']) and y['satisfied'] for x,y in zip(a['flows'],b['flows'])) for a,b in zip(aa,bb)]
            if good_ot and (consistent or all(n>0 for n in crossings)):
                rr.append(dict(old=old,new=new,deltas=differences,crossings=crossings,consistent=consistent))
            if (old,new) in (('B1','B2'),('B2','B3'),('B3','B4')):
                contrasts.append(dict(scenario=sid,old=old,new=new,deltas=differences,
                    all_directional_primary=any(all(v is not None and v>0 for v in differences[k]) for k in ('worst_flow_miss','average_excess','satisfied_ratio','time_excess'))))
        base=[by[sid,'B4',t]['metrics'] for t in range(3)]
        if s['activation']!='continuous' and all(any(v['satisfied'] for v in b['flows']) and any(not v['satisfied'] for v in b['flows']) for b in base):
            trigger.append(dict(scenario=sid,flows=[b['flows'] for b in base],reason='ongoing flows satisfy but finite-session flow violates in all three tapes'))
        multi=by[sid,'B4',0]['multi_H']
        sep.append(dict(scenario=sid,region=feasible[sid]['region'],multi_H=multi,FNT=bool(rr) and multi>0,stable_pairs=rr))
    for region in ('F','B','I'):
        rr=[r for r in rows if r['region']==region and r['rule']=='B4' and r['tape']==0];n=sum(r['metrics']['decisions'] for r in rr)
        agg[region]=dict(configs=len(rr),decisions=n,DFR_count=sum(r['DFR_count'] for r in rr),
            DFR=F(sum(r['DFR_count'] for r in rr),n),multi_H=sum(r['multi_H'] for r in rr),
            structural_tied=sum(r['tied_O'] for r in rr),sample_roots=sum(len(r['roots']) for r in rr),
            O_changes=sum(r['O_changes'] for r in rr),Z_tags=sum(r['Z_tags'] for r in rr),Y_tags=sum(r['Y_tags'] for r in rr))
    fairness=all(len({r['trace_hash'] for r in rows if r['scenario']==s['id']})==1 and
        all(len({r['outcome_hash'] for r in rows if r['scenario']==s['id'] and r['tape']==t})<=1 for t in range(3)) for s in grid)
    write('rule_analysis.json',dict(grid=sep,regional=agg,contrasts=contrasts,FNT_configs=sum(s['FNT'] for s in sep),
        released_margin_trigger=len(trigger)>=2,redistribution_cases=trigger,
        fairness_hashes= fairness,rule_replays=len(rows),policy_updates=0))
    print('Full rule replays',len(rows),'FNT',sum(s['FNT'] for s in sep),'margin trigger',len(trigger),flush=True)
    print(encode(agg),flush=True)

if __name__=='__main__':main()

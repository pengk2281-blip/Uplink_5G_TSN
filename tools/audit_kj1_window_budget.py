"""Check all window outcomes and expose the cost of keeping a right to skip for later."""
from collections import Counter, defaultdict
import csv
import gzip
import json

from tools.check_kj1_window_budget import OUT, FLEX, base
from tools.audit_kj1_periodic_dynamic import check_episode


def main():
    summary=json.loads((OUT/'sources.json').read_text())
    totals=defaultdict(Counter)
    trajectories={}
    for r in summary:
        key=r['lag'],r['seed'],r['arm']
        trajectories[key]=r
        row=totals[key[0],key[2]]
        row.update(r['counts'])
        row['cce']+=r['cost']['dci_cce']
        row['actual']+=sum(r['cost'][k] for k in ('cg_actual_prb_symbols','dg_actual_prb_symbols'))
        row['notifications']+=sum(r['cost'][k] for k in ('event_crc_notifications','periodic_crc_notifications'))
        row['direct']+=r['direct']
        row['worst_per_flow']=min(row.get('worst_per_flow',100),*(r['flows'][str(u)][0] for u in FLEX))
    pairs=defaultdict(Counter)
    with (OUT/'event_changes.csv').open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            p=pairs[int(r['lag_us']),r['reference'],r['target']]
            p[r['effect']]+=1
            p['last_'+r['effect']]+=int(r['last_batch_in_timely_arm'])
    for (lag,ref,target),vals in pairs.items():
        ds=[trajectories[lag,s,target]['counts']['events']-trajectories[lag,s,ref]['counts']['events']
            for s in range(104000,104024)]
        assert sum(ds)==vals['saved']-vals['lost']
        vals.update(win=sum(d>0 for d in ds),tie=ds.count(0),loss=sum(d<0 for d in ds))
    examples={}
    urgency=defaultdict(Counter)
    previous={}
    trace_count=0
    with gzip.open(OUT/'traces.jsonl.gz','rt',encoding='utf8') as f:
        for key,cost,attempts,j,steps in map(json.loads,f):
            lag,seed,arm=key
            rec=trajectories[tuple(key)]
            flags={u:[r[5] for r in j if r[0]==u] for u in range(12)}
            flow=[]
            for u,seq in flags.items():
                k=int(arm[1:]) if arm!='all' else 1
                misses=[i for i,ok in enumerate(seq) if not ok]
                assert (not misses if arm=='all' or u not in FLEX else all(b-a>=k for a,b in zip(misses,misses[1:])))
                flow.append([u,100,sum(seq),0,int(bool(misses))])
            check_episode((lag,seed,'repack'),dict(cost=cost,flow=flow,timely=rec['counts']['events']),attempts,j,steps)
            trace_count+=1
            if arm=='all':
                continue
            w=int(arm[1:])
            for b in steps:
                n=b['batch']//2
                available=[u for u in FLEX if b['batch']<200 and u//6==b['batch']%2]
                expected={u for u in available if not all(flags[u][max(0,n-w+1):n])}
                assert expected==set(b['required']) and expected<={g[0] for g in b['actual']}
                if arm.startswith('H') and {g[0] for g in b['keep_all'] if g[0]<12} - {g[0] for g in b['actual'] if g[0]<12}:
                    deferred=base.destination(2*b['batch']+2,0)
                    if any((r[4]+20000)*1000 < deferred for r in b['extra']):
                        tag='upper_bound_too_late'
                    elif any((r[3]+20000)*1000 < deferred <= (r[4]+20000)*1000 for r in b['extra']):
                        tag='straddles_deadline'
                    else:
                        tag='other'
                    urgency[lag,w][tag]+=1
            if arm.startswith('H'):
                previous=(steps,j)
                continue
            old,old_j=previous
            first=next((i for i in range(205) if old[i]['actual']!=steps[i]['actual']),None)
            if first is not None:
                a,b=old[first],steps[first]
                assert a['ordinary']==b['ordinary'] and a['extra']==b['extra'] and a['required']==b['required']
                for u,pos,retry,lo,hi in b['extra']:
                    if retry:
                        continue
                    for label,sign in (('lost',False),('saved',True)):
                        if (lag,w,label) in examples:
                            continue
                        end=base.destination(2*first+2,0)
                        for x,y in zip(old_j,j):
                            if (x[:4]==y[:4] and x[0]==u and lo<=x[2]<=hi and x[5]!=y[5] and y[5]==sign):
                                examples[lag,w,label]=dict(seed=seed,batch=first,ue=u,seq=x[1],bounds_us=[lo,hi],
                                    due_us=x[3],next_ns=end,history_end=x[4],selective_end=y[4],
                                    ordinary=a['actual'],selective=b['actual'])
    assert trace_count==336 and len(trajectories)==384
    def named(data):
        return {'/'.join(map(str,k)):v for k,v in data.items()}
    result=dict(totals=named(totals),pairs=named(pairs),examples=named(examples),skip_batches=named(urgency))
    (OUT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf8')


if __name__=='__main__':
    main()

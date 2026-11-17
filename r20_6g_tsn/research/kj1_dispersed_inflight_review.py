"""Read-only, pre-batch occupancy check on the archived dispersed comparisons."""
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import gzip
from itertools import combinations
import json

from r20_6g_tsn.research.kj1_dispersed_batch_review import OUT, M, R, S, base, project, ranges, rx, score


def rows(name):
    with (OUT/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write(name, records):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)


def analyse(s,p,method,batches,targets):
    data=json.loads(gzip.decompress((OUT/f'{s}_{p}_{method}.json.gz').read_bytes()))
    ends=data['endpoints']
    sr={r[1]:r[9] for r in ends if r[2]=='E2'}
    law,endpoint=M.binding(p)
    bounds=ranges(sr,M.PublicState(law,endpoint,base.HORIZON)._cells)
    grants=[R.Grant(**a) for a in data['grants']]
    span=defaultdict(list)
    for g in grants:span[g.control[0]].append(g)
    frames=sorted((r[5],(r[1],r[10],r[11])) for r in ends if r[5] is not None)
    radio={key:tick for tick,key in frames}
    by_grant=defaultdict(list)
    for r in ends:
        if r[5] is not None:by_grant[r[6]].append(r)
    assert all(len(v)==1 for k,v in by_grant.items() if not k.startswith('CG:'))
    times=[at for at,k in frames]
    past=project(frames,[],p)
    assert all(past[r[1],r[10],r[11]]==r[7] for r in ends if r[5] is not None)
    hist=[past[k] for at,k in frames]
    def key(g):return (g.ue,4,10000+int(g.grant_id.split(':')[-1]))
    def group(g,t,old):
        u=g.ue
        if u<4:
            # Owner, position in its fixed periodic flow and radio slot are public.
            period=next(period for ue,period,_ in M.C.PERIODIC.values() if ue==u)
            return ('mixed',u,g.epoch%period,g.slot,g.symbol)
        if radio.get((u,4,0),10**20)<t:return ('already_received',)
        if sr[u] is None or sr[u]>=t:return ('no_sr',)
        low,high=bounds[u]
        tm=law.assembly(g.interval[0]).tick
        if not old:
            fits=[end-2*R.MS<=tm<end for end in sorted({low,high})]
            return ('first_yes',) if all(fits) else ('first_no',) if not any(fits) else ('first_uncertain',)
        return ('repeat',old[-1].width,int(tm>=high))
    def reserve(k,history,learn):
        if k[0] in ('already_received','first_no'):return False
        if k[0]=='first_yes':return True
        yes,no=history[k]
        return (yes>=no) if learn else True
    result=[]; witness=[]; observed=defaultdict(lambda:[0,0])
    kind={}; booked=defaultdict(list); pend=[]
    for t,now in sorted(span.items()):
        for g in pend:
            if rx(g)<t:
                received=bool(by_grant.get(g.grant_id))
                observed[kind[g.grant_id]][0 if received else 1]+=1
        pend=[g for g in pend if rx(g)>=t]
        for g in now:
            if g.width==12:kind[g.grant_id]=group(g,t,booked[g.ue])
        if t in batches:
            b=batches[t]
            current=[g for g in now if g.width==12]
            latest=max(rx(g) for g in current)
            pairs=[(g,h) for g,h in combinations(sorted((g for g in current if g.ue>=4 and not booked[g.ue]
                        and sr[g.ue] is not None and sr[g.ue]<t),key=lambda g:(rx(g),g.ue)),2)
                   if rx(g)!=rx(h) and bounds[g.ue]==bounds[h.ue] and g.ue!=h.ue]
            assert len(pairs)==int(b['proposals']) and len(pend)==int(b['pending'])
            i=bisect_left(times,t);prefix=hist[max(0,i-3):i];loan={};cg=[]
            for e in range(max(0,t//R.MS-1),min(1000,latest//R.MS+2)):
                at=R.span(e,1,2)[1]+R.DECODE
                for u,cls,_ in R.periodic_owner(e):
                    period=M.C.PERIODIC[cls][1];k=(u,3,e//period)
                    if at+R.FORWARD>t and radio.get(k,10**20)>=t and at<=latest+2*S.CYCLE:
                        cg.append((at,k));loan[k]=((e+1)*R.MS,)*2
            for g in pend+current:
                if g.ue in bounds and sr[g.ue]<t:loan[key(g)]=bounds[g.ue]
            categories={}
            for g in pend:
                k=kind[g.grant_id]
                if g.ue>=4 and radio.get((g.ue,4,0),10**20)<t:k=('already_received',)
                categories[g.grant_id]=k
            sets={'full':pend,'known':[g for g in pend if reserve(categories[g.grant_id],observed,False)],
                  'possible':[g for g in pend if reserve(categories[g.grant_id],observed,categories[g.grant_id][0]!='first_uncertain')],
                  'past':[g for g in pend if reserve(categories[g.grant_id],observed,True)]}
            book=[(rx(g),key(g)) for g in current]
            line=dict(sample=s,phase=p,method=method,tick=t,proposals=len(pairs),save=int(b['save']),third=int(b['third']))
            predictions={}
            for name,kept in sets.items():
                prior=[(rx(g),key(g)) for g in kept]
                before=project(cg+prior+book,prefix,p); predictions[name]=before
                allowed=Counter();strict=0
                for g,h in pairs:
                    a,bue=g.ue,h.ue
                    alt=[(rx(h) if k==key(g) else rx(g) if k==key(h) else at,k) for at,k in book]
                    gain,risk=score(before,project(cg+prior+alt,prefix,p),loan,a,bue)
                    if not risk:
                        allowed[targets.get((t,a,bue),'other')]+=1
                        strict+=gain>0
                for c in ('save','third'):
                    line[name+'_'+c]=allowed[c]
                    if name=='full':assert allowed[c]==int(b['full_'+c+'_allowed'])
                line[name+'_strict']=strict
            result.append(line)
            for g in pend:
                k=categories[g.grant_id];actual=by_grant.get(g.grant_id,[])
                assert not actual or actual[0][5]==rx(g)>=t
                yes,no=observed[k]
                w=dict(sample=s,phase=p,method=method,tick=t,grant=g.grant_id,ue=g.ue,category=str(k),
                       known_yes=yes,known_no=no,complete=int(bool(actual)),exit=actual[0][7] if actual else '')
                for name,pred in predictions.items():w[name+'_exit']=pred.get(key(g),'')
                witness.append(w)
        for g in now:booked[g.ue].append(g)
        pend.extend(g for g in now if g.width==12)
    return result,witness


if __name__=='__main__':
    batches=defaultdict(dict);targets=defaultdict(dict)
    for r in rows('batch_history_review.csv'):
        batches[int(r['sample']),int(r['phase']),r['method']][int(r['tick'])]=r
    for r in rows('batch_history_swaps.csv'):
        targets[int(r['sample']),int(r['phase']),r['method']][int(r['tick']),int(r['early']),int(r['late'])]=r['category']
    out=[];grants=[]
    for cell,bb in batches.items():
        rr,gg=analyse(*cell,bb,targets[cell]);out+=rr;grants+=gg
    write('inflight_batch_review.csv',out);write('inflight_forecasts.csv',grants)

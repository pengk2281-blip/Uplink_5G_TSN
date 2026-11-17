"""Post-run message accounting, no policy reruns or new traffic."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
import gzip
from itertools import combinations, zip_longest
import json
from types import SimpleNamespace

from docs.reports.six_source_request_positions_20261112 import finish, request
from r20_6g_tsn.research.kj1_mixed_1500_accounting import empty_calendar
from r20_6g_tsn.research.kj1_dispersed_rules_v1 import OUT, METHODS, PHASES, R, S, M, base, records, sources


def write(name, fields, rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def rowdetail(e, gs):
    return dict(first_sr=e[9], deadline=e[4], radio=e[5], exit=e[7],
                grants=[(g.control[0], g.interval[0], g.interval[1], g.width, g.rb) for g in gs])


def swaps(data, phase, sample, method):
    """Swap only singleton, confirmed wide grants at the same DCI time.

    Both frames must still assemble from their private, already available payload
    at either slot. Then the multiset of receive times, sizes and queue length is
    identical. Resolve per-frame FIFO ties by the actual decoded protocol key.
    """
    ends=data['endpoints']
    frames = sorted((r[5],(r[1],r[10],r[11]),r[4],r[7]) for r in ends if r[5] is not None)
    ar=SimpleNamespace(times=[x[0] for x in frames], ends=[],frames=frames)
    for rx,_,_,actual in frames:
        end = finish(rx,phase)
        if len(ar.ends)>=3:
            end=max(end,ar.ends[-3]+S.CYCLE)
        assert end==actual
        ar.ends.append(end)
    byue=defaultdict(list)
    batches=defaultdict(list)
    events={r[1]:r for r in ends if r[2]=='E2'}
    bykey={(r[1],r[10],r[11]):r[0] for r in ends if r[5] is not None}
    for raw in data['grants']:
        g=R.Grant(**raw)
        byue[g.ue].append(g)
        batches[g.control[0]].append(g)
    law,endpoint=M.binding(phase)
    cells=M.PublicState(law,endpoint,base.HORIZON)._cells
    def eligible(g):
        e=events[g.ue]
        return (g.ue>=4 and len(byue[g.ue])==1 and g.width==12 and
                e[6]==g.grant_id and e[5]==g.interval[1]+R.DECODE and e[9]<g.control[0])
    def available(e,g):
        return e[3]+dict(law.delays)['E2'] <= law.assembly(g.interval[0]).tick and g.interval[0]<e[4]
    counts=Counter()
    rows=[]
    for tick, span in batches.items():
        for a,b in combinations(sorted(filter(eligible,span),key=lambda g:g.interval),2):
            if a.interval[0]==b.interval[0]:
                continue
            x,y=events[a.ue],events[b.ue]
            if not (available(x,b) and available(y,a)):
                continue
            ka,kb=(a.ue,x[10],x[11]),(b.ue,y[10],y[11])
            start=bisect_left(ar.times,x[5])
            stop=bisect_right(ar.times,y[5])
            segment=frames[start:stop]
            moved={ka:y[5],kb:x[5]}
            revised=sorted((moved.get(k,rx),k,dd,old) for rx,k,dd,old in segment)
            assert [v[0] for v in revised]==ar.times[start:stop]
            changed={k:(old,new) for (_,k,dd,old),new in zip(revised,ar.ends[start:stop])
                     if (old<=dd)!=(new<=dd)}
            gains={k for k,(old,new) in changed.items() if new<old}
            losses=changed.keys()-gains
            counts['tested']+=1
            if not (gains or losses):
                continue
            bounds=[request(z[1],z[3],cells) for z in (x,y)]
            assert [q[0] for q in bounds]==[x[9],y[9]]
            counts[f'{len(gains)}+/{len(losses)}-']+=1
            rows.append(dict(sample=sample,phase=phase,method=method,batch=tick,early=a.ue,late=b.ue,
                early_rx=x[5],late_rx=y[5],early_due=x[4],late_due=y[4],
                early_visible_range=bounds[0][1:],late_visible_range=bounds[1][1:],
                gains='|'.join(bykey[k] for k in sorted(gains)),
                losses='|'.join(bykey[k] for k in sorted(losses)),
                changed_exits={bykey[k]:v for k,v in changed.items()}))
    return dict(counts),rows


def main():
    reg=json.loads((OUT/'registration.json').read_bytes())
    state=json.loads((OUT/'execution.json').read_bytes())
    assert len(state['cells'])==12 and state['status']=='finished'
    totals, comparisons, changed, opportunities, local, local_counts, forks, stops=[],[],[],[],[],[],[],[]
    calendar={p:empty_calendar(p) for p in PHASES}
    law,end=M.binding(0)
    sr_cells=M.PublicState(law,end,base.HORIZON)._cells
    for sample in (0,1):
        src=records(sources(sample))
        for phase in PHASES:
            runs={}
            for method in METHODS:
                key=f'{sample}_{phase}_{method}'
                d=json.loads(gzip.decompress((OUT/f'{key}.json.gz').read_bytes()))
                assert state['cells'][key]==d['status']
                if d['status']!='complete':
                    stops.append(dict(key=key,status=d['status'],tick=d['tick'],diagnostic=d['diagnostic'],costs=d['costs']))
                    continue
                r,ends=d['result'],d['endpoints']
                assert [list(v) for v in src]==[v[:5] for v in ends]
                assert r['source_receipt']==reg['sources'][str(sample)] and r['training_updates']==0
                assert r['summary']['tick']==base.HORIZON and r['summary']['complete']
                budget=r['runtime_costs']
                gs=[R.Grant(**v) for v in d['grants']]
                byue=defaultdict(list)
                for g in gs:
                    byue[g.ue].append(g)
                widths=Counter(g.width for g in gs)
                assert len(gs)==budget['DCI'] and sum(2*g.width for g in gs)==budget['DG_reserved_PRB_symbols']
                counts=Counter()
                labels=[]
                for e in ends:
                    assert e[8]==(e[7] is not None and e[7]<=e[4])
                    if e[2]!='E2': continue
                    n=None
                    public_late=None
                    if e[1]<4:
                        status='mixed'
                    elif e[9] is None:
                        status='no_request'
                    else:
                        start=bisect_right(base.POINTS,e[9])
                        stop=bisect_right(base.POINTS,e[4])
                        n=sum(x<=e[4] for x in calendar[phase][start:stop])
                        sl,sy=sr_cells[(e[1]//2)//12]
                        epoch,rem=divmod(e[9]-R.span(0,sl,sy,1)[1]-R.DECODE,R.MS)
                        assert rem==0 and epoch%2==e[1]%2
                        sent=R.span(epoch,sl,sy,1)[0]-dict(law.delays)['E2']
                        low=max(1,(sent-2*R.MS)//R.MS+1)
                        high=min(998,sent//R.MS)
                        assert low*R.MS<=e[3]<=high*R.MS
                        latest=(high+2)*R.MS
                        public_late=not any(x<=latest for x in calendar[phase][start:bisect_right(base.POINTS,latest)])
                        assert not public_late or n==0
                        counts['public_late']+=public_late
                        assert n or not e[8]
                        status='no_timely_position' if n==0 else 'possible_timely' if e[8] else 'possible_missed'
                    counts[status]+=1
                    labels.append((e[0],e[9],n,status,public_late))
                assert sum(counts.values())-counts['public_late']==10000
                if method=='WINDOW':
                    opportunities.extend(dict(sample=sample,phase=phase,token=t,first_sr=sr,
                                              opportunities=n,category=st,publicly_certain_late=pl) for t,sr,n,st,pl in labels)
                if method in ('EDF','WINDOW'):
                    stat,mod=swaps(d,phase,sample,method)
                    local_counts.append(dict(sample=sample,phase=phase,method=method,counts=stat,
                        gain_only_batches=len({r['batch'] for r in mod if r['gains'] and not r['losses']}),
                        gain_only_equal_bounds=sum(bool(r['gains']) and not r['losses'] and
                            r['early_visible_range']==r['late_visible_range'] for r in mod)))
                    local.extend(mod)
                totals.append(dict(sample=sample,phase=phase,method=method,
                    **{c:r['summary']['classes'][c]['timely'] for c in S.EXPECTED_COUNTS},
                    zero=counts['no_timely_position'],public_late=counts['public_late'],no_request=counts['no_request'],mixed=counts['mixed'],
                    possible_missed=counts['possible_missed'],possible_timely=counts['possible_timely'],
                    DCI=len(gs),narrow=widths[2],wide=widths[12],DG=budget['DG_reserved_PRB_symbols'],
                    CG=budget['CG_reserved_PRB_symbols'],SR=budget['actual_positive_SR'],CCE=budget['CCE'],
                    actual_pusch=budget['actual_PUSCH_transmissions'],
                    median_us=r['decision_us']['grants'][0],p95_us=r['decision_us']['grants'][1],
                    switches=len(d['switches'])))
                runs[method]=(d,byue)
            for a,b in combinations(runs,2):
                da,ga=runs[a]; db,gb=runs[b]
                gains,losses=Counter(),Counter()
                for x,y in zip(da['endpoints'],db['endpoints']):
                    assert x[:5]==y[:5]
                    if x[1]>=4: assert x[9]==y[9]
                    if x[8]==y[8]: continue
                    (gains if y[8] else losses)[x[2]]+=1
                    changed.append(dict(sample=sample,phase=phase,before=a,after=b,token=x[0],cls=x[2],
                        change='gain' if y[8] else 'loss',old=rowdetail(x,ga[x[1]]),new=rowdetail(y,gb[x[1]])))
                first=next(((i,x,y) for i,(x,y) in enumerate(zip_longest(da['grants'],db['grants'])) if x!=y),None)
                if first: forks.append(dict(sample=sample,phase=phase,before=a,after=b,index=first[0],old=first[1],new=first[2]))
                comparisons.append(dict(sample=sample,phase=phase,before=a,after=b,gain=gains['E2'],loss=losses['E2'],
                    net=gains['E2']-losses['E2'],same_grants=first is None,same_ends=da['endpoints']==db['endpoints']))
    write('episodes.csv',list(totals[0]) if totals else ['sample','phase','method'],totals)
    write('pairs.csv',['sample','phase','before','after','gain','loss','net','same_grants','same_ends'],comparisons)
    write('message_changes.csv',['sample','phase','before','after','token','cls','change','old','new'],changed)
    write('first_request.csv',['sample','phase','token','first_sr','opportunities','category','publicly_certain_late'],opportunities)
    write('fixed_swaps.csv',['sample','phase','method','batch','early','late','early_rx','late_rx','early_due','late_due',
        'early_visible_range','late_visible_range','gains','losses','changed_exits'],local)
    base.save(OUT/'audit.json',dict(cells=totals,pairs=comparisons,swap_counts=local_counts,first_divergences=forks,stops=stops))


if __name__=='__main__':
    main()

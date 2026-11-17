"""Read archived receipts/grants; score hypothetical batch plans, then open outcome labels."""
import ast
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import gzip
from itertools import combinations
import json

from r20_6g_tsn.research.kj1_dispersed_rules_v1 import OUT, M, R, S, base
from docs.reports.six_source_request_positions_20261112 import finish


def rx(g):
    return g.interval[1]+R.DECODE


def ranges(sr, cells):
    bounds={}
    for u,t in sr.items():
        if u<4 or t is None: continue
        sl,sy=cells[(u//2)//12]
        epoch,rem=divmod(t-R.DECODE-R.span(0,sl,sy,1)[1],R.MS)
        assert rem==0
        sent=R.span(epoch,sl,sy,1)[0]
        bounds[u]=((max(1,(sent-2*R.MS)//R.MS+1)+2)*R.MS,(min(998,sent//R.MS)+2)*R.MS)
    return bounds


def project(frames,prefix,phase):
    hist=list(prefix)
    result={}
    for at,key in sorted(frames):
        v=finish(at,phase)
        if len(hist)>=3: v=max(v,hist[-3]+S.CYCLE)
        hist.append(v)
        result[key]=v
    return result


def score(before,after,loan,a,b):
    gain=loss=0
    outside=set()
    for key,old in before.items():
        new=after[key]
        if old==new: continue
        u=key[0]
        if key not in loan:
            if new>old:
                loss+=2
                if u not in (a,b): outside.add(u)
            continue
        lo,hi=loan[key]
        change=int(new<=lo)+int(new<=hi)-int(old<=lo)-int(old<=hi)
        gain+=max(0,change)
        loss+=max(0,-change)
        if change<0 and u not in (a,b): outside.add(u)
    return gain-loss,outside


def review(s,ph,method,labels):
    d=json.loads(gzip.decompress((OUT/f'{s}_{ph}_{method}.json.gz').read_bytes()))
    ends=d['endpoints']; gs=[R.Grant(**v) for v in d['grants']]
    law,end=M.binding(ph)
    assert dict(law.delays)['E2']==0
    sr={r[1]:r[9] for r in ends if r[2]=='E2'}
    bounds=ranges(sr,M.PublicState(law,end,base.HORIZON)._cells)
    frames=sorted((r[5],(r[1],r[10],r[11])) for r in ends if r[5] is not None)
    times=[at for at,_ in frames]
    history=project(frames,[],ph)
    assert all(history[r[1],r[10],r[11]]==r[7] for r in ends if r[5] is not None)
    hist=[history[k] for _,k in frames]
    received=dict((key,at) for at,key in frames)
    events={r[1]:r for r in ends if r[2]=='E2'}
    by_id={g.grant_id:g for g in gs}
    by_token={r[0]:r for r in ends}
    batches=defaultdict(list); byue=defaultdict(list)
    for g in gs:
        batches[g.control[0]].append(g);byue[g.ue].append(g)
    prior=[];seen=set(); results=[]; details=[]
    for t,span in sorted(batches.items()):
        prior=[g for g in prior if rx(g)>=t]
        candidates=[g for g in span if g.width==12 and g.ue>=4 and g.ue not in seen and sr[g.ue] is not None and sr[g.ue]<t]
        pairs=[(g,h) for g,h in combinations(sorted(candidates,key=lambda k:(rx(k),k.ue)),2)
               if rx(g)!=rx(h) and bounds[g.ue]==bounds[h.ue] and g.ue!=h.ue]
        if pairs:
            # The whole present batch is a candidate plan, never observed feedback.
            # Only grants from strictly earlier control times count as outstanding.
            current=[g for g in span if g.width==12]
            latest=max(rx(g) for g in current)
            i=bisect_left(times,t)
            prefix=hist[max(0,i-3):i]
            loan={}; cg=[]
            for e in range(max(0,t//R.MS-1),min(1000,latest//R.MS+2)):
                at=R.span(e,1,2)[1]+R.DECODE
                for u,cls,_ in R.periodic_owner(e):
                    period=M.C.PERIODIC[cls][1]
                    key=(u,3,e//period)
                    if at+R.FORWARD>t and received.get(key,10**20)>=t and at+R.FORWARD<=latest+R.FORWARD+2*S.CYCLE:
                        assert not i or at>=times[i-1]
                        cg.append((at,key));loan[key]=((e+1)*R.MS,)*2
            def key(g):return (g.ue,4,10000+int(g.grant_id.split(':')[-1]))
            for g in prior+current:
                if g.ue in bounds and sr[g.ue]<t:loan[key(g)]=bounds[g.ue]
            pre=[(rx(g),key(g)) for g in prior]
            book=[(rx(g),key(g)) for g in current]
            forecasts=[project(cg+pre+book,prefix,ph),project(cg+book,prefix,ph)]
            options=[]
            for g,h in pairs:
                a,b=g.ue,h.ue
                alt=[(rx(h) if k==key(g) else rx(g) if k==key(h) else at,k) for at,k in book]
                metrics=[score(pred,project(cg+old+alt,prefix,ph),loan,a,b)
                         for pred,old in zip(forecasts,(pre,[]))]
                # Outcome belongs only to the fixed-other, confirmed, one-grant scope.
                def covered(g,h):
                    r=events[g.ue]
                    return (len(byue[g.ue])==1 and r[6]==g.grant_id and r[5]==rx(g) and
                            r[3]<=law.assembly(h.interval[0]).tick and h.interval[0]<r[4])
                known=covered(g,h) and covered(h,g)
                label=labels.get((t,a,b))
                if label:
                    assert known and bounds[a]==ast.literal_eval(label['early_visible_range'])
                wins=(label or {}).get('gains','')
                lost=(label or {}).get('losses','')
                outside={int(v.split(':')[2]) for v in lost.split('|') if v and int(v.split(':')[2]) not in (a,b)}
                cat='unknown' if not known else 'third' if outside else 'cost' if lost else 'save' if wins else 'flat'
                origins=[]
                outlook=[]
                if outside:
                    after=project(cg+pre+alt,prefix,ph)
                    for token in lost.split('|'):
                        victim=by_token[token]
                        if victim[1] not in outside: continue
                        gr=by_id.get(victim[6])
                        origins.append('periodic' if gr is None else 'prior' if gr.control[0]<t else
                                       'same_batch' if gr.control[0]==t else 'later_known_request'
                                       if sr[victim[1]] is not None and sr[victim[1]]<t else 'later_unseen_request')
                        if gr and key(gr) in after:
                            outlook.append((victim[1],forecasts[0][key(gr)],after[key(gr)]))
                options.append((a,b,metrics,cat,outside,'|'.join(origins),str(outlook)))
            line=dict(sample=s,phase=ph,method=method,tick=t,pending=len(pre),
                      earlier_cycle=sum((g.control[0]-ph)//S.CYCLE<(t-ph)//S.CYCLE for g in prior),
                      proposals=len(options))
            for cat in ('save','third','cost','flat','unknown'):
                line[cat]=sum(x[3]==cat for x in options)
            for j,name in enumerate(('full','omit')):
                for cat in ('save','third'):
                    line[name+'_'+cat+'_allowed']=sum(x[3]==cat and not x[2][j][1] for x in options)
                permitted=[x for x in options if x[2][j][0]>0 and not x[2][j][1]]
                best=min(permitted,key=lambda x:(-x[2][j][0],x[0],x[1])) if permitted else None
                line[name+'_pick']=f'{best[0]}/{best[1]}' if best else ''
                line[name+'_result']=best[3] if best else 'keep'
                allowed=[x for x in options if x[2][j][0]>=0 and not x[2][j][1]]
                tie=min(allowed,key=lambda x:(-x[2][j][0],x[0],x[1])) if allowed else None
                line[name+'_tie_result']=tie[3] if tie else 'keep'
                if tie:
                    label=labels.get((t,tie[0],tie[1]),{})
                    line[name+'_tie_gain']=int(bool(label.get('gains')))
                    line[name+'_tie_loss']=int(bool(label.get('losses')))
                else:
                    line[name+'_tie_gain']=line[name+'_tie_loss']=0
            line['guards_changed']=sum(bool(x[2][0][1])!=bool(x[2][1][1]) for x in options)
            for a,b,metrics,cat,outside,origins,outlook in options:
                if cat in ('save','third'):
                    details.append(dict(sample=s,phase=ph,method=method,tick=t,early=a,late=b,category=cat,
                        predicted_third='|'.join(map(str,sorted(metrics[0][1]))),actual_third='|'.join(map(str,sorted(outside))),
                        forecast_net_half=metrics[0][0],omit_net_half=metrics[1][0],
                        omit_third='|'.join(map(str,sorted(metrics[1][1]))),third_origin=origins,third_forecast_exits=outlook))
            results.append(line)
        seen.update(g.ue for g in span)
        prior.extend(g for g in span if g.width==12)
    assert sum(x['save'] for x in results)==sum(bool(v['gains']) and not v['losses'] for v in labels.values())
    return results,details


if __name__=='__main__':
    labels=defaultdict(dict)
    with (OUT/'fixed_swaps.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['early_visible_range']==row['late_visible_range']:
                labels[int(row['sample']),int(row['phase']),row['method']][int(row['batch']),int(row['early']),int(row['late'])]=row
    batches=[];details=[]
    for s in (0,1):
        for p in (0,1920):
            for method in ('WINDOW','EDF'):
                rows,items=review(s,p,method,labels[s,p,method]);batches+=rows;details+=items
    for name,rows in [('batch_history_review',batches),('batch_history_swaps',details)]:
        with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

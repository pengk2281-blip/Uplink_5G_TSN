"""Offline bounds and fixed-grant local alternatives for the four offset runs."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import replace
import csv
import gzip
import json
from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from r20_6g_tsn.research.kj1_two_deadline_dev_v1 import HORIZON, M, OUT, Q, R, S, previous

PHASE, CYCLE = 1920, S.CYCLE
PERIOD = {'A0','A1','B0','B1'}
POINTS = previous.POINTS


def first_finish(rx):
    return PHASE + ((rx+R.FORWARD-PHASE)//CYCLE+2)*CYCLE


def calendar():
    law, endpoint = M.binding(PHASE)
    view = Q.QueryView.from_public(M.PublicState(law,endpoint,HORIZON))
    rows = {}
    for tick in POINTS:
        view.tick = tick
        options = [view.grant(4,r) for r in view.rows() if r[4]==12]
        rows[tick] = [g for g in options if view.legal(g)]
    return rows


def public_bounds(e, roles):
    u = e['ue']
    slot, symbol = roles[u]
    epoch, rem = divmod(e['first_sr'] - R.span(0,slot,symbol,1)[1] - R.DECODE,R.MS)
    assert not rem and epoch%2==u%2
    sent = R.span(epoch,slot,symbol,1)[0]
    low = max(1,(sent-2*R.MS)//R.MS+1)
    high = min(998,sent//R.MS)
    assert low*R.MS<=e['birth']<=high*R.MS
    d = 5 if e['group']=='alarm' else 2
    return (low+d)*R.MS,(high+d)*R.MS


def joint_bound(ends, rows, period_used, *, reserve):
    """Optimistic allocation: true short deadlines, flexible ordering and free control."""
    constraints = defaultdict(list)
    bounds = {}
    n = reachable = 0
    for e in ends:
        if e['group']!='feedback':
            continue
        seen = set()
        for tick in POINTS[bisect_right(POINTS,e['first_sr']):bisect_right(POINTS,e['deadline'])]:
            for g in rows[tick]:
                tile = g.epoch,g.slot,g.symbol,g.rb
                earliest = first_finish(g.interval[1]+R.DECODE)
                if earliest>e['deadline'] or tile in seen:
                    continue
                seen.add(tile)
                for f in range(earliest,e['deadline']+1,CYCLE):
                    limits = {('ue',e['ue']):1, ('exit',f):3-(period_used[f] if reserve else 0)}
                    # Catalogued full grants are aligned to 12 PRBs.
                    assert g.rb%12==0
                    for sym in (g.symbol,g.symbol+1):
                        limits[('radio',g.epoch,g.slot,sym,g.rb)] = 1
                    for key, cap in limits.items():
                        constraints[key].append(n)
                        bounds[key] = cap
                    n += 1
        reachable += bool(seen)
    i,j=[],[]
    for k,cols in enumerate(constraints.values()):
        i.extend([k]*len(cols))
        j.extend(cols)
    matrix=coo_matrix((np.ones(len(i)),(i,j)),shape=(len(constraints),n)).tocsc()
    cap=np.array([bounds[k] for k in constraints])
    res=milp(-np.ones(n),integrality=np.ones(n),bounds=Bounds(0,1),
             constraints=LinearConstraint(matrix,0,cap),options={'mip_rel_gap':0})
    assert res.success and abs(res.mip_dual_bound-res.fun)<1e-6
    picked=np.rint(res.x)
    assert np.all(matrix@picked<=cap) and abs(sum(picked)+res.fun)<1e-6
    return reachable,int(picked.sum())


def service(arrivals):
    # Sorted receive time then protocol key. All tied frames have distinct UEs here.
    times=[]
    result={}
    last=None
    for rx,ue,token in sorted(arrivals):
        assert last!=(rx,ue)
        last=rx,ue
        finish=first_finish(rx)
        if len(times)>=3:
            finish=max(finish,times[-3]+CYCLE)
        times.append(finish)
        result[token]=finish
    return result


def tile(g):
    return g.epoch,g.slot,g.symbol,g.rb


def conflict(a,b):
    return (max(a.interval[0],b.interval[0])<min(a.interval[1],b.interval[1])
            and max(a.rb,b.rb)<min(a.rb+a.width,b.rb+b.width))


def local_changes(ends, grants, rows, roles):
    by_token={e['token']:e for e in ends}
    by_ue={e['ue']:e for e in ends if e['ue']>=4}
    base=[(e['radio'][0],e['ue'],e['token']) for e in ends if e['radio']]
    delivery=service(base)
    assert all(delivery.get(e['token'])==e['finish'] for e in ends)
    by_epoch,by_control,by_device=defaultdict(list),defaultdict(list),defaultdict(list)
    freq=Counter(g.ue for g in grants)
    for g in grants:
        by_epoch[g.epoch].append(g)
        by_control[g.control[0]].append(g)
        by_device[g.ue].append(g)
    eligible={g.grant_id for g in grants if g.ue>=4 and freq[g.ue]==1 and g.width==12}
    bounds={u:public_bounds(e,roles) for u,e in by_ue.items()}
    samples=[]
    # Fixed neighborhoods preserve the incoming FIFO state. Verify that no
    # difference can propagate to frames beyond the region.
    for tick,batch in by_control.items():
        scope=[g for g in batch if g.ue>=4 and g.width==12
               and sum(x.control[0]<=tick for x in by_device[g.ue])==1]
        if not scope:
            continue
        epoch=tick//R.MS
        left=(epoch-3)*R.MS
        right=(epoch+5)*R.MS
        block=[a for a in base if left<=a[0]<right]
        # Initial fragments can start in an occupied cycle. Carry the three
        # last completed positions of earlier frames through the recurrence.
        prior=sorted((delivery[t] for rx,_,t in base if rx<left))[-3:]
        def shifted(arr):
            times=list(prior)
            out={}
            for rx,ue,t in sorted(arr):
                f=first_finish(rx)
                if len(times)>=3:
                    f=max(f,times[-3]+CYCLE)
                times.append(f)
                out[t]=f
            return out,times[-3:]
        old,tail=shifted(block)
        assert all(delivery[t]==f for t,f in old.items())

        def evaluate(move):
            changed={}
            for g,new in move:
                e=by_ue[g.ue]
                assert e['first_sr']<tick and new.control==g.control
                def receive(pos):
                    return pos.interval[1]+R.DECODE if e['birth']<=pos.interval[0]<e['deadline'] else None
                rx=receive(g)
                assert (e['radio'] or [None])[0]==rx
                changed[e['token']]=receive(new)
            modified=[a for a in block if a[2] not in changed]
            modified.extend((rx,by_token[t]['ue'],t) for t,rx in changed.items() if rx is not None)
            new,last=shifted(modified)
            if last!=tail:
                # Different tail times may span a long silent interval. Verify
                # that both queues drain before any subsequent recorded arrival.
                following=min((first_finish(rx) for rx,_,_ in base if rx>=right),default=10**15)
                assert max(last+tail,default=0)+CYCLE<=following
            gains=[];losses=[]
            for t in old.keys()|new.keys():
                before=old.get(t,10**15)<=by_token[t]['deadline']
                after=new.get(t,10**15)<=by_token[t]['deadline']
                if after and not before:gains.append(t)
                if before and not after:losses.append(t)
            return gains,losses

        options=[]
        for a,b in combinations(scope,2):
            if a.interval==b.interval or not any(by_ue[g.ue]['group']=='feedback' for g in (a,b)):
                continue
            options.append(('swap',[(a,replace(b,ue=a.ue)),(b,replace(a,ue=b.ue))]))
        for g in scope:
            if by_ue[g.ue]['group']!='feedback' or g.grant_id not in eligible:
                continue
            for h in rows[tick]:
                if h.interval==g.interval or any(x.grant_id!=g.grant_id and conflict(x,h) for x in by_epoch[h.epoch]):
                    continue
                options.append(('move',[(g,replace(h,ue=g.ue))]))
        if not options:
            continue
        # Public conditional forecast of the two local plans and the effect on
        # other publicly known event/periodic frame deadlines. Outcome fields
        # below are used for offline verification only.
        visible=[(rx,u,t) for rx,u,t in block if rx<tick]
        potential=[]
        for ep in range(max(0,epoch-3),epoch+6):
            rx=R.span(ep,1,2)[1]+R.DECODE
            if tick<=rx<right and ep<1000:
                for u,cls,_ in R.periodic_owner(ep):
                    potential.append((rx,u,('period',u,ep)))
            for g in by_epoch[ep]:
                rx=g.interval[1]+R.DECODE
                if g.width==12 and g.control[0]<=tick<=rx<right:
                    potential.append((rx,g.ue,g.grant_id))
        projected=[(r,u,str(t)) for r,u,t in visible+potential]
        assert len({(r,u) for r,u,t in projected})==len(projected)
        public_due={}
        for rx,u,t in visible:
            e=by_token[t]
            if u>=4:
                public_due[t]=bounds[u]
            elif e['group'] in PERIOD:
                # All observed periodic receipts use the configured occasion.
                due=((rx-R.DECODE)//R.MS+1)*R.MS
                public_due[t]=(due,due)
        for rx,u,t in potential:
            if isinstance(t,tuple):
                due=(t[2]+1)*R.MS
                public_due[str(t)]=(due,due)
            elif u>=4:
                public_due[t]=bounds[u]
        forecast,_=shifted(projected)
        for kind,move in options:
            checked=all(g.grant_id in eligible for g,h in move)
            gains,losses=evaluate(move) if checked else ([],[])
            gids={g.grant_id for g,h in move}
            alt=[a for a in projected if a[2] not in gids]+[
                (h.interval[1]+R.DECODE,g.ue,g.grant_id) for g,h in move]
            estimated,_=shifted(alt)
            better=worse=0
            other_at_risk=False
            sure_gain=0
            for t,old_f in forecast.items():
                new_f=estimated[t]
                if old_f==new_f:
                    continue
                due=public_due.get(t)
                if due is None:
                    sure_gain-=int(new_f>old_f)
                    other_at_risk|=new_f>old_f and t not in gids
                else:
                    deltas=[int(new_f<=d)-int(old_f<=d) for d in set(due)]
                    sure_gain+=min(deltas)
                    other_at_risk|=min(deltas)<0 and t not in gids
            for g,h in move:
                low,high=bounds[g.ue]
                for deadline in set((low,high)):
                    better+=forecast[g.grant_id]>deadline>=estimated[g.grant_id]
                    worse+=estimated[g.grant_id]>deadline>=forecast[g.grant_id]
            delayed_other=sum(estimated[t]>v for t,v in forecast.items() if t not in gids)
            # Calendar feasibility against future reservations is hindsight for
            # free-tile moves. A swap only permutes two already planned tiles.
            samples.append(dict(tick=tick,kind=kind,devices='/'.join(str(g.ue) for g,h in move),
                old_tiles='/'.join(str(tile(g)) for g,h in move),new_tiles='/'.join(str(tile(h)) for g,h in move),
                bounds='/'.join(str(bounds[g.ue]) for g,h in move),forecast_better=better,
                forecast_worse=worse,forecast_other_delays=delayed_other,other_at_risk=int(other_at_risk),
                guaranteed_in_projection=sure_gain,fixed_check=int(checked),
                gains=' '.join(sorted(gains)),losses=' '.join(sorted(losses))))
    return samples


def main():
    with (OUT/'device_roles.csv').open(encoding='utf-8-sig') as f:
        roles={int(r['ue']):(int(r['slot']),int(r['symbol'])) for r in csv.DictReader(f)}
    rows=calendar()
    stats=[];all_changes=[]
    for s in (0,1):
        for method in ('EDF','WINDOW'):
            raw=json.loads(gzip.decompress((OUT/f'{s}_{PHASE}_{method}.json.gz').read_bytes()))
            ends=raw['endpoints']
            periodic=[e for e in ends if e['group'] in PERIOD]
            assert all(e['radio'][0]==R.span(e['birth']//R.MS,1,2)[1]+R.DECODE
                       and e['radio'][1].startswith('CG:') for e in periodic)
            used=Counter(e['finish'] for e in periodic)
            assert all(e['finish']==first_finish(e['radio'][0]) for e in periodic)
            assert Counter(used.values())=={1:500,2:500}
            a,wire=joint_bound(ends,rows,used,reserve=False)
            a2,joint=joint_bound(ends,rows,used,reserve=True)
            assert a==a2
            timely=sum(e['timely'] for e in ends if e['group']=='feedback')
            assert a>=wire>=joint>=timely
            changes=local_changes(ends,[R.Grant(**g) for g in raw['grants']],rows,roles)
            for item in changes:
                item.update(sample=s,method=method)
            all_changes.extend(changes)
            stats.append(dict(sample=s,method=method,solo=a,shared_without_period=wire,
                fixed_period_joint=joint,actual=timely))
    (OUT/'offset_capacity.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    with (OUT/'offset_local_choices.csv.gz').open('wb') as f:
        import io
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0) as gz, io.TextIOWrapper(gz,encoding='utf-8') as st:
            w=csv.DictWriter(st,fieldnames=list(all_changes[0]))
            w.writeheader()
            w.writerows(all_changes)
    print(stats)


if __name__=='__main__':
    main()

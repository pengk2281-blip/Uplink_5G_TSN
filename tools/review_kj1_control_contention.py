"""Offline control responses and next-batch capacity on archived K-J1 actions."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import gzip
import hashlib
import json

import numpy as np
from scipy.linalg import cholesky, solve_discrete_are

from tools.check_kj1_window_budget import OUT, FLEX, base, dyn


# Matrices printed in the *digital control* worked example (CTM, Siena mirror).
F = np.array([[1,.01,.0001,0],[0,.9982,.0267,.0001],
              [0,0,1.0016,.01],[0,-.0045,.3119,1.0016]])
G = np.array([[.0001],[.0182],[.0002],[.0454]])
P = solve_discrete_are(F,G,np.diag([5000,0,100,0]),np.eye(1))
K = np.linalg.solve(np.eye(1)+G.T@P@G,G.T@P@F)[0]
EQUILIBRIUM = np.linalg.solve(np.eye(4)-F+G@K[None,:],G[:,0]*(-61.55*.2))


@lru_cache(maxsize=1)
def tail_bound():
    # At controller tick i with isolated losses the newest available sample
    # is x[i-1] or x[i-2]. Center both linear maps on their common equilibrium.
    identity,zero=np.eye(4),np.zeros((4,4))
    feedback=G@K[None,:]
    shift=[[identity,zero,zero],[zero,identity,zero]]
    recent=np.block([[F,-feedback,zero],*shift])
    older=np.block([[F,zero,-feedback],*shift])
    metric=np.eye(12)
    for _ in range(1000):
        metric=np.eye(12)+(recent.T@metric@recent+older.T@metric@older)/(2*.97**2)
    transform=cholesky(metric)
    inverse=np.linalg.inv(transform)
    recent=transform@recent@inverse
    older=transform@older@inverse
    hits=np.eye(12)[None,:,:]
    misses=hits[:0]
    output_bounds=np.zeros(2)
    for depth in range(21):
        products=np.concatenate((hits,misses))
        if depth==20:
            break
        for j,coordinate in enumerate((0,2)):
            output_bounds[j]=max(output_bounds[j],np.linalg.norm(inverse[coordinate]@products,axis=-1).max())
        hits,misses=recent@products,older@hits
    contraction=np.linalg.svd(products,compute_uv=False)[:,0].max()
    assert len(products)==17711 and contraction<.677 and all(output_bounds<[.0113,.022])
    return transform


def response(flags, instant=False):
    x = np.zeros(4)
    held = x.copy()
    previous = x.copy()
    path = [x]
    for i in range(len(flags)):
        if instant:
            held = x
        elif i and flags[i-1]:
            held = previous
        previous = x
        x = F@x + G[:,0]*(-61.55*.2-K@held)
        path.append(x)
    xs, _, angles, _ = np.array(path).T
    t10, t90 = (np.flatnonzero(xs >= threshold) for threshold in (.02,.18))
    result=dict(peak=float(max(abs(angles))), rise=(int(t90[0]-t10[0])*.01 if len(t90) else None),
                iae=float(np.trapezoid(abs(.2-xs), dx=.01)), err1=float(abs(.2-xs[-1])))
    if not instant:
        magnitude=np.linalg.norm(tail_bound()@np.concatenate([x-EQUILIBRIUM for x in path[-3:][::-1]]))
        result.update(tail_angle=float(abs(EQUILIBRIUM[2])+.022*magnitude),
                      x_err_after_4_8=float(abs(.2-EQUILIBRIUM[0])+.0113*magnitude*.677**19),
                      angle_after_4_8=float(abs(EQUILIBRIUM[2])+.022*magnitude*.677**19))
    return result


@lru_cache(maxsize=None)
def completion(batch, pos, rank):
    return base.destination(2*batch+pos, rank)


def unmatched(reqs, served, batch, required):
    # Best fit using public upper deadlines, conditional on live heads and radio success.
    edges = [(u, hi) for u, (_, hi) in sorted(reqs.items()) if u not in served
             and hi >= completion(batch,0,0)]
    occupancies = {(0,0)}
    for _, hi in edges:  # FIFO within a simultaneous slot uses UE order
        updated = set(occupancies)
        for a,b in occupancies:
            for pos,occ in enumerate((a,b)):
                if occ<2 and completion(batch,pos,occ)<=hi:
                    updated.add((a+(pos==0),b+(pos==1)))
        occupancies=updated
    # Each slot has 33 PRB free; 15/event and 9/flexible state.
    best=max(a+b for a,b in occupancies if a+b+required<=4 and
             (33-15*a)//9+(33-15*b)//9>=required)
    return len(edges)-best


def requests_at(s):
    reqs={}
    for g in s.legal_actions():
        if g.ue>=12:
            r=(s.retry_requests if g.retry else s.pending)[g.ue]
            if g.ue not in reqs or g.retry:
                reqs[g.ue]=((r.low_us+20000)*1000,(r.high_us+20000)*1000)
    return reqs


def inspect(s, row):
    b=row['batch']
    raw=row['actual']
    events={u for u,_,_ in raw if u>=12}
    states={u for u,_,_ in raw if u<12}
    keep_events={u for u,_,_ in row['keep_all'] if u>=12}
    req=requests_at(s)
    next_required=0
    n=(b+1)//2
    for u in dyn.flex_ues(b+1):
        # Latest other-group outcome may be in flight. In the registered
        # periodic-success model an issued state always passes the known gate.
        for i in range(max(0,n-9),n):
            prev=2*i+u//6
            delivered=s.state_history.get((u,i),(u,prev) in s.state_grants)
            if not delivered:
                next_required+=1
                break
    left=unmatched(req,events,b+1,next_required)
    keep_left=unmatched(req,keep_events,b+1,next_required)
    swaps=[]
    for u in sorted(states):
        for e in sorted(set(req)-events):
            for g in s.legal_actions():
                if g.ue!=e:
                    continue
                pos=g.slot%2
                other=[(v,p) for v,p,_ in raw if v!=u and p==pos]
                if sum(9 if v<12 else 15 for v,_ in other)+15>33:
                    continue
                # Keep all other event transmissions timely-possible, including
                # their FIFO rank if the candidate is inserted ahead of them.
                same=sorted([v for v,_ in other if v>=12]+[e])
                if any(completion(b,pos,i)>req[v][1] for i,v in enumerate(same)):
                    continue
                if unmatched(req,events|{e},b+1,next_required)<left:
                    swaps.append([u,e,pos,u in row['required']])
                    break
    return dict(batch=b,required_next=next_required, req=req, served=sorted(events),
                all_served=sorted(keep_events), skipped=sorted(set(dyn.flex_ues(b))-states),
                unmatched=left, keep_unmatched=keep_left, swaps=swaps,
                last_skip={u:max((i for i in range(max(0,b//2-9),b//2)
                                  if s.state_history.get((u,i)) is False),default=None)
                           for u in states if u in row['required']})


class TracePlayer:
    def __init__(self, rows):
        self.rows=rows
        self.audit=[]
        self.b=-1

    def choose(self,s):
        b=s.tick//base.AIR.CYCLE
        if self.b!=b:
            self.b=b
            row=self.rows[b]
            assert row['batch']==b
            self.actions=iter(row['actual'])
            if b<200:
                self.audit.append(inspect(s,row))
        spec=next(self.actions,None)
        if spec is not None:
            return next(g for g in s.legal_actions() if (g.ue,g.slot%2,g.retry)==tuple(spec))


def make_index(journal):
    return {(r[0],r[1]):r for r in journal}


def main():
    trace=OUT/'traces.jsonl.gz'
    assert hashlib.sha256(trace.read_bytes()).hexdigest()==json.loads((OUT/'receipt.json').read_text())[trace.name]
    controls=[]
    cases=[]
    profile=dyn.Profile.create('control',7,fixed=False)
    assert (profile.configured_width,profile.state_width,profile.event_width)==(18,9,15)
    with gzip.open(trace,'rt',encoding='utf8') as f:
        for (lag,seed,arm),cost,attempts,journal,steps in map(json.loads,f):
            for u in sorted(FLEX):
                rows=sorted((r for r in journal if r[0]==u),key=lambda r:r[1])
                assert len(rows)==100 and all(r[1]==i and r[2]==i*10000+(u//6)*5000 for i,r in enumerate(rows))
                assert all((r[4] is None and not r[5]) or
                           (r[5] and r[2]*1000<r[4]<(r[2]+10000)*1000) for r in rows)
                controls.append([lag,seed,arm,u,response([r[5] for r in rows])])
            if arm=='H10':
                player=TracePlayer(steps)
                src=base.make_traffic('control',seed)
                radio=base.h.Radio(seed+100000,Fraction(7382,82608),Fraction(1,7380))
                ep=dyn.Episode(profile,sorted(src[0]+src[1]),player,base.h.cross.Clock('freeze_500',notify_us=lag,freeze_us=500),radio)
                while not ep.complete:
                    ep.step()
                end=ep.result()
                original=make_index(journal)
                assert all(original[m.ue,m.seq][4:6]==[t,ok] for m,(t,ok) in end.items())
                assert len(end)==len(original) and ep.runtime.attempts==[tuple(a) for a in attempts] and Counter(ep.runtime.resource)==Counter(cost)
                history_steps=steps
                history_key=(lag,seed)
            elif arm=='C10':
                assert history_key==(lag,seed)
                cindex=make_index(journal)
                first=next((b for b,(h,c) in enumerate(zip(history_steps,steps)) if h['actual']!=c['actual']),None)
                for item in player.audit:
                    b=item['batch']
                    item.update(lag=lag,seed=seed,first=b==first)
                    origins=[]
                    for state,ue in sorted({(u,e) for u,e,_,locked in item['swaps'] if locked}):
                        used=2*item['last_skip'][state]+state//6
                        earlier=player.audit[used]
                        assert state in earlier['skipped'] and used<b and (b-used)%2==0
                        lo,hi=item['req'][ue]
                        heads=[r for r in original.values() if r[0]==ue and lo<=r[3]*1000<=hi]
                        cutoff_us=(used*base.AIR.CYCLE + base.AIR.CONTROL)//1000-500
                        prev_bounds=earlier['req'].get(ue)
                        assert len(heads)<=1
                        if not heads:
                            tag='no_matching_head'
                        elif heads[0][2]>=cutoff_us:
                            tag='not_born_before_cutoff'
                        elif prev_bounds and prev_bounds[0]<=heads[0][3]*1000<=prev_bounds[1]:
                            tag='compatible_public_request'
                        else:
                            tag='born_without_matching_actionable_request'
                        origins.append(dict(state=state,ue=ue,spent_batch=used,evidence=tag,
                                            factual=None if not heads else [heads[0][1],heads[0][2],heads[0][5]]))
                    item['origin']=origins
                    if b==first:
                        assert steps[b]['extra']==history_steps[b]['extra'] and steps[b]['ordinary']==history_steps[b]['ordinary']
                        joined=[]
                        for u,_,_,lo,hi in steps[b]['extra']:
                            hits=[(k,r) for k,r in original.items() if k[0]==u and lo<=r[2]<=hi]
                            assert len(hits)<=1
                            if hits:
                                k,r=hits[0]
                                joined.append([u,k[1],r[5],cindex[k][5]])
                            else:
                                joined.append([u,None,None,None])
                        item['target_pair']=joined
                    cases.append(item)
    assert len(controls)==336*4 and len(cases)==48*200
    (OUT/'control_responses.json').write_text(json.dumps(dict(instant=response([True]*100,True),flows=controls),separators=(',',':')))
    with gzip.open(OUT/'known_contention.jsonl.gz','wt',encoding='utf8') as f:
        for case in cases:
            f.write(json.dumps(case,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()

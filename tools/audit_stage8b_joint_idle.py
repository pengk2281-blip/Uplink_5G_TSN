"""Known-current-packet capacity bound; no future outcome or arrival inspection.

This is a diagnostic, not a policy or a certificate of expected/global optimality.
H counts attempts per packet. Matching instead asks whether an idle reduces the
optimistic number of *currently known* packets that can still be delivered.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from collections import Counter
from functools import lru_cache
from tools.audit_stage8b_idle import OUT,OLD,read,write


def cardinality(packet_slots):
    slots=tuple(sorted({t for ts in packet_slots for t in ts}))
    @lru_cache(None)
    def solve(j,used):
        if j==len(slots):return 0
        best=solve(j+1,used)
        for p,available in enumerate(packet_slots):
            if not used & (1<<p) and slots[j] in available:best=max(best,1+solve(j+1,used|(1<<p)))
        return best
    return solve(0,0)


def profile(row):
    tick=row['tick'];cs=row['candidates'];now=[tuple(t for t in p['nominal_slots'] if t>=tick) for p in cs]
    skipped=[tuple(t for t in ts if t>tick) for ts in now]
    before=cardinality(now);after=cardinality(skipped)
    safe=[]
    for j,p in enumerate(cs):
        if row['mask'][j+1] and tick in now[j] and 1+cardinality(skipped[:j]+skipped[j+1:])==before:safe.append(j+1)
    return dict(M_now=before,M_skip=after,optimistic_cardinality_lost=before>after,
        current_actions_preserving_max_cardinality=safe,
        scope='success-only static capacity bound for currently ready known packets; not a joint expected-SLA or frozen-continuation certificate')


def run():
    rows=[];count=Counter()
    for path in sorted((OLD/'development/replays').glob('*_NEW_7.json')):
        r=read(path)
        for j,(o,s) in enumerate(zip(r['active_observations'][:-1],r['active_cost_steps'])):
            if s['action'] or not any(o['mask'][1:]):continue
            q=profile(o);rows.append(dict(scenario=path.stem,template=r['template'],trace_seed=r['trace_seed'],
                index=j,tick=o['tick'],**q));count['joint_cardinality_loss' if q['optimistic_cardinality_lost'] else 'no_joint_cardinality_loss']+=1
    v=dict(events=rows,counts=dict(count),uses_future_arrivals=False,uses_future_outcomes=False,
        optimizer_steps=0,qualifies_B1_automatically=False,
        limitation='Nominal matching is an upper bound, not a proof that filtering idle preserves stochastic flow-SLA objectives or the registered H action semantics.')
    if len(rows)!=742:raise ValueError('missing idle window')
    write(OUT/'joint_idle_capacity_review.json',v);print(v['counts']);return v


def crosscheck():
    q=read(OUT/'joint_idle_capacity_review.json')
    lookup={(r['template'],r['trace_seed'],r['index']):r['optimistic_cardinality_lost'] for r in q['events']}
    c=Counter()
    for p in (OUT/'interventions').glob('*.json'):
        for r in read(p)['idle']:
            diff=r['effects']['NEW_minus_alternative_O']
            label='send_better' if diff<0 else 'idle_better' if diff>0 else 'equal'
            c[lookup[r['template'],r['trace_seed'],r['index']],label]+=1
    if sum(c.values())!=742:raise ValueError('incomplete crosscheck')
    v=dict(rows=[dict(nominal_capacity_lost=key[0],effect=key[1],count=n) for key,n in sorted(c.items())],
        outcomes_evaluator_only=True,future_outcomes_used_by_profile=False,
        admission='not automatic: higher nominal capacity is not itself proof of nonworse realized SLA or useful learned continuation')
    write(OUT/'joint_idle_effect_crosstab.json',v);print(v);return v


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='crosscheck':crosscheck()
    else:run()

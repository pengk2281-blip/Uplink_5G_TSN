from collections import defaultdict,Counter
from fractions import Fraction as F
from statistics import mean
from .common import *

def numbers(x):return [float(F(v)) for v in x if v is not None]

def main():
    labels=read(OUT/'paired_labels.json');roots=read(OUT/'roots.json');groups=defaultdict(list)
    for r in labels:groups[(r['trace'],r['tick'],r['continuation'],tuple(r['actions']))].append(r)
    means=[]
    for (trace,tick,kind,aa),rr in groups.items():
        first=rr[0];item=dict(trace=trace,tick=tick,kind=kind,actions=aa,replicas=len(rr))
        for channel in ('Z','Y'):
            values={}
            for field in ('after_cut','QO_delta','short_model_mismatch'):
                vectors=[r[field][channel] for r in rr]
                values[field]=[mean(float(F(v[j])) for v in vectors) if vectors[0][j] is not None else None for j in range(len(vectors[0]))]
            for scope in ('short','long'):
                vs=[r['cost_delta'][channel][scope] for r in rr]
                values[scope]=[mean(float(F(v[j])) for v in vs) if vs[0][j] is not None else None for j in range(len(vs[0]))]
            item[channel]=values
        item['objectives']={k:dict(long=mean(r['long_delta'][k] for r in rr),
            before_cut=mean(r['short_delta'][k] for r in rr),after_cut=mean(r['objective_after_cut'][k] for r in rr),
            realization=stats(r['long_delta'][k] for r in rr)) for k in ('OT','excess','sat','avail')}
        item['BCE_realizations']=sum(any(q['satisfaction_delta'] for q in r['boundary_crossing']) for r in rr)
        means.append(item)
    summaries=[]
    for kind in sorted(set(r['kind'] for r in means)):
        rs=[r for r in means if r['kind']==kind]
        for ch in ('Z','Y'):
            active=[r for r in rs if any(abs(v)>1e-8 for v in numbers(r[ch]['after_cut']))]
            summaries.append(dict(kind=kind,channel=ch,action_pairs=len(rs),after_cut_nonzero_pairs=len(active),
                after_cut_nonzero_roots=len(set((r['trace'],r['tick']) for r in active)),
                after_cut_coordinate_absolute=stats(abs(v) for r in rs for v in numbers(r[ch]['after_cut'])),
                known_O_coordinate_absolute=stats(abs(v) for r in rs for v in numbers(r[ch]['QO_delta'])),
                short_mismatch_coordinate_absolute=stats(abs(v) for r in rs for v in numbers(r[ch]['short_model_mismatch'])),
                nonzero_pair_share=len(active)/len(rs)))
        for ch in ('OT','excess','sat','avail'):
            active=[r for r in rs if abs(r['objectives'][ch]['long'])>1e-8]
            tail=[r for r in rs if abs(r['objectives'][ch]['after_cut'])>1e-8]
            summaries.append(dict(kind=kind,channel=ch,action_pairs=len(rs),long_nonzero_pairs=len(active),
                long_nonzero_roots=len(set((r['trace'],r['tick']) for r in active)),
                after_cut_nonzero_pairs=len(tail),after_cut_nonzero_roots=len(set((r['trace'],r['tick']) for r in tail)),
                long_delta=stats(r['objectives'][ch]['long'] for r in rs),
                absolute_long_delta=stats(abs(r['objectives'][ch]['long']) for r in rs),
                after_cut_delta=stats(r['objectives'][ch]['after_cut'] for r in rs)))
    bypair=defaultdict(list)
    for r in means:bypair[(r['trace'],r['tick'],tuple(r['actions']))].append(r)
    stability={}
    for ch in ('OT','excess','sat','avail'):
        nonzero=consistent=opposed=0
        for rr in bypair.values():
            vv=[r['objectives'][ch]['long'] for r in rr];signs={(v>0)-(v<0) for v in vv if abs(v)>1e-8}
            nonzero+=bool(signs);consistent+=len(signs)==1;opposed+=len(signs)>1
        stability[ch]=dict(pairs=len(bypair),any_nonzero=nonzero,nonzero_signs_consistent=consistent,opposing_continuation_signs=opposed)
    major=sorted([r for r in means if r['kind']=='P1_rule'],key=lambda r:abs(r['objectives']['excess']['long']),reverse=True)[:12]
    bce=dict(realization_pairs=len(labels),boundary_sensitive_realization_pairs=sum(any(q['satisfaction_delta'] for q in r['boundary_crossing']) for r in labels),
        flow_crossings=sum(q['satisfaction_delta']!=0 for r in labels for q in r['boundary_crossing']),
        root_mean_pairs_any_crossing=sum(r['BCE_realizations']>0 for r in means))
    # Compare vector after-window and short-model mismatch WITHOUT pretending
    # that nonlinear SLA ratio changes are service-count residuals.
    write('summary.json',dict(roots=len(roots),all_windows=180,multi_windows=35,action_pairs=121,
        summaries=summaries,continuation_stability=stability,BCE=bce,largest_SLA_deltas=major,
        paired_means=means,margin_categories=dict(Counter(m['category'] for r in roots for m in r['margins'])),
        nonlinearity='Same service increment has different boundary consequences; drift optimality is not SLA-count optimality.',
        scope='Exploratory conditional common-random-number labels; not policy performance certification.'))
    print('Summary',stability,bce,flush=True)

if __name__=='__main__':main()

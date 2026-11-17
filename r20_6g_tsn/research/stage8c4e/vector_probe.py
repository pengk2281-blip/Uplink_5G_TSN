"""Flow-conditioned diagnostic to avoid hiding redistribution in pooled costs."""
from collections import defaultdict
from fractions import Fraction as F
from statistics import mean
from rl_training.stage8c4e_probe import residual_features,action_features,ridge_cv,knn_cv_multi,summary
from .common import *

def main():
    roots={(r['trace'],r['tick']):r for r in read(OUT/'roots.json')};groups=defaultdict(list)
    for r in read(OUT/'paired_labels.json'):groups[(r['trace'],r['tick'],r['continuation'],tuple(r['actions']))].append(r)
    samples=[]
    for (trace,tick,kind,ab),rr in groups.items():
        ob,ct,op=restore(roots[(trace,tick)]);state=residual_features(ob,op,ct)
        a,b=ab;aa=action_features(ob,op,a);bb=action_features(ob,op,b);diff=[x-y for x,y in zip(aa,bb)]
        for j,v in enumerate(ob.flows):
            selected=[float(k==j) for k in range(5)]
            feature=state+selected+diff
            for ch in ('Z','Y'):
                if ch=='Y' and not v.contract.has_time:continue
                y=[mean(float(F(r['cost_delta'][ch]['long'][j])) for r in rr),
                   mean(float(F(r['after_cut'][ch][j])) for r in rr)]
                samples.append(dict(trace=trace,tick=tick,kind=kind,flow=v.contract.flow_id,channel=ch,features=feature,reverse=state+selected+[-x for x in diff],targets=y))
    results=[]
    for kind in sorted(set(r['kind'] for r in samples)):
        for ch in ('Z','Y'):
            rs=[r for r in samples if r['kind']==kind and r['channel']==ch];x=[r['features'] for r in rs];rev=[r['reverse'] for r in rs]
            y=[r['targets'] for r in rs];group=[r['trace'] for r in rs]
            for name,fn in (('ridge_alpha1',ridge_cv),('knn5',knn_cv_multi)):
                pp,folds=fn(x+rev,y+[[-v for v in t] for t in y],group+group)
                pred=[[(a-b)/2 for a,b in zip(t,u)] for t,u in zip(pp[:len(rs)],pp[len(rs):])]
                results.append(dict(continuation=kind,channel=ch,method=name,coordinates=len(rs),folds=folds,
                    long=summary([t[0] for t in y],[t[0] for t in pred]),after_cut=summary([t[1] for t in y],[t[1] for t in pred])))
    write('vector_pair_probe.json',dict(results=results,diagnostic_only=True,
        reason='Per-flow representation retains reallocations which can cancel in summed cost. Same fixed estimators and trace exclusions; no policy change or hyperparameter search.',ClassB_Y_masked=True))
    print('Flow-conditioned vector probes complete',flush=True)

if __name__=='__main__':main()

"""Reuse the frozen independent all-state scalar validator; extra mapping oracle."""
import argparse
from collections import Counter
from time import monotonic
import numpy as np
import torch
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_behavior_repair_trial_v1 import review as original_review
from ..mainline_constraint_representation_trial_v1.proxy_review import full_proxy
from ..mainline_behavior_repair_trial_v1.review import directions,scalar
from .common import *
from .run import load,forbidden

def main(cell):
    start=monotonic();end=start+read(PLAN)['cell_seconds'];torch.set_num_threads(1)
    result=read(OUT/'primary/cells'/f'{cell}.json');meta,pairs=load_metadata()
    oldout=original_review.OUT;original_review.OUT=OUT/'primary'
    with forbidden():
        try:checked=original_review.candidate_review(cell,meta,pairs,result,end)
        finally:original_review.OUT=oldout
        l,a,b,s=load(cell)
        with np.load(OUT/'primary/proposals'/f'{cell}.npz',allow_pickle=False) as z:prop={k:z[k].copy() for k in z.files}
        # Independent per-element multiplication/addition and actual storage reconstruction.
        radius=float(torch.tensor(a['delta_predicted']).norm())
        expected=np.asarray([float(x)+radius*float(y) for x,y in zip(a['theta_before'],s['raw_final_x'])],dtype=np.float64)
        assert np.array_equal(expected,prop['stored_parameters'])
        v=full_proxy(l,b,meta,a['theta_before'],a['delta_predicted'],a['logits_before'],result['finite']['policy_objective_before'],s['raw_final_x'])
        assert v.tobytes()==s['full_proxy'].tobytes()==prop['full_proxy'].tobytes()
    records=rows(OUT/'primary/states'/f'{cell}.jsonl.gz');details=result['negative_audit']['negative_details'];cats=Counter()
    # Independent row layout, using baseline greedy from the scalar oracle.
    active=[];mapping=[];expectedrows=[];highrows=[]
    for i,m in enumerate(meta):
        legal=[j for j,ok in enumerate(m['mask']) if ok];gg={j:F(m['guidance'][j]) for j in legal};top=max(gg.values());rr={j:top-gg[j] for j in legal}
        if len(set(rr.values()))<2:continue
        k=len(active);active.append(i);q=scalar(prop['logits_before'][i],prop['weights_before'][i],m)[0]
        mapping.extend(('witness',i,k,q,j) for j in legal if rr[j]>rr[q])
        if m['critical']:
            expectedrows.append(('expected',i,k,None,None))
            if len(set(int(rr[j]>F(1,20)) for j in legal))>1:highrows.append(('high',i,k,None,None))
    mapping+=expectedrows+highrows
    assert np.array_equal(active,prop['active'])
    assert [d['row'] for d in details]==[i for i,x in enumerate(v[:-3]) if x<0]
    hidden=Counter()
    for d in details:
        kind,i,k,q,j=mapping[d['row']];m=meta[i];r=records[i]
        assert (d['kind'],d['global_index'])==(kind,i) and d['proxy_value']==str(F(float(v[d['row']])))
        if kind=='witness':
            gap=F(float(prop['logits_after'][i,q]))-F(float(prop['logits_after'][i,j]))
            assert d['q']==q and d['j']==j and d['stored_gap']==str(F(float(gap)))
            category='GENUINE_GREEDY_REGRESSION' if F(r['after_regret'])>F(r['before_regret']) else 'PROXY_EVALUATION_DOMAIN_DIFFERENCE' if gap>=0 else 'WITNESS_NEGATIVE_WITHOUT_GREEDY_REGRESSION'
        else:
            pp=directions(prop['logits_before'][i],prop['proxy_logits'][k],m)[kind]
            pb=scalar(prop['logits_before'][i],prop['weights_before'][i],m);pa=scalar(prop['proxy_logits'][k],prop['proxy_weights'][k],m)
            sb=directions(prop['logits_before'][i],prop['logits_after'][i],m)[kind]
            ii=2 if kind=='expected' else 3
            bs=scalar(prop['logits_after'][i],prop['weights_after'][i],m)[ii]>pb[ii]
            if sb=='CERTIFIED_INCREASE' or bs:category='GENUINE_STORED_RISK_INCREASE'
            elif sb=='UNRESOLVED_REJECT' or pp=='UNRESOLVED_REJECT':category='UNRESOLVED'
            elif pp=='CERTIFIED_INCREASE' or pa[ii]>pb[ii]:category='PROXY_EVALUATION_DOMAIN_DIFFERENCE'
            else:category='FLOAT_REDUCTION_FALSE_NEGATIVE'
            assert d['proxy_ideal_direction']==pp and d['proxy_binary_increase']==(pa[ii]>pb[ii])
            assert d['stored_ideal_direction']==sb and d['stored_binary_increase']==bs
        assert d['category']==category;cats[category]+=1
    for row,(kind,i,k,q,j) in enumerate(mapping):
        if kind not in ('expected','high') or v[row]<0:continue
        r=records[i]
        if r['sampling'][kind]['status']=='CERTIFIED_INCREASE' or F(r['binary_after'][kind])>F(r['binary_before'][kind]):hidden[kind]+=1
    assert dict(cats)==result['negative_audit']['categories'] and dict(hidden)==result['negative_audit']['nonnegative_proxy_with_actual_risk_increase']
    assert result['live_before']==result['live_after'];deadline(end)
    write_at(OUT,'review/cells/'+cell+'.json',dict(passed=True,cell=cell,all_states=checked['states_verified'],
        diagnostic_status=checked['status'],actual_storage_verified=True,full_proxy_bitwise_equal=True,categories=dict(cats),
        nonnegative_proxy_with_actual_risk_increase=dict(hidden),seconds=monotonic()-start,
        reused_independent_validator=True,shared_Decimal_exp_kernel=True,old_admission_unchanged=True,solver_calls=0))
    print(cell,'reviewed',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cell',required=True);main(p.parse_args().cell)

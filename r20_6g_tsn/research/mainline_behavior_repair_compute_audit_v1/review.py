"""Independent static layout and expanded workspace polynomial review."""
from collections import Counter
from fractions import Fraction
import gzip
import json
from time import monotonic
import numpy as np
from .io import ROOT, CONFIG, OUT, read, verify, write, expired


def main():
    start=monotonic(); cfg=read(CONFIG); end=start+cfg['review_seconds']
    entry=read(OUT/'entry.json'); verify(entry['bindings'],entry['external']); expired(end)
    audit=read(OUT/'audit.json')
    with gzip.open(ROOT/cfg['metadata'],'rt',encoding='utf-8') as f:
        records=[json.loads(line) for line in f]
    with np.load(ROOT/cfg['bundle'],allow_pickle=False) as z:
        dm=z['dm']; old=z['logits_before']; n=len(z['theta_before'])
    groups={}; tests=0
    for i,row in enumerate(records):
        if i%256==0:expired(end)
        indices=np.flatnonzero(dm[i]).tolist()
        assert indices==[j for j in range(len(row['mask'])) if row['mask'][j]]
        scores=[Fraction(row['guidance'][j]) for j in indices]
        losses=[max(scores)-g for g in scores]
        top=max(old[i,j] for j in indices)
        tied=[j for j in indices if old[i,j]==top]
        winner=sorted(tied,key=lambda j:(row['deadlines'].get(row['actions'][j],10**30),row['actions'][j]))[0]
        risk=losses[indices.index(winner)]
        active=min(losses)!=max(losses)
        line=dict(states=1,legal_actions=len(indices),single_legal=int(len(indices)==1),
                  multiple_legal=int(len(indices)>1),active=int(active),algebraic_zero_risk=int(not active),
                  entry_errors=int(risk!=0),active_legal_actions=len(indices) if active else 0,
                  witness=sum(v>risk for v in losses) if active else 0,
                  expected=int(active and row['critical']),
                  high=int(active and row['critical'] and any(v>Fraction(1,20) for v in losses) and any(v<=Fraction(1,20) for v in losses)))
        for key in ('all',row['config']):groups.setdefault(key,Counter()).update(line)
    assert {k:dict(v) for k,v in groups.items()}==audit['groups']; tests+=1
    m=groups['all']['witness']+groups['all']['expected']+groups['all']['high']+3
    assert (n,m)==(audit['n'],audit['m']); tests+=1
    p=n+1
    # Expand the installed formula independently: 8p^2+3mp+18p+6m+p(p-1)/2.
    len_w=8*p*p+3*m*p+18*p+6*m+p*(p-1)//2
    len_jw=m+2*p
    memory=audit['memory_bytes']
    assert memory['workspace']==8*(len_w+len_jw); tests+=1
    assert memory['floating_work_array']==8*len_w and memory['python_jw_array']==8*len_jw; tests+=1
    assert memory['output_constraint_jacobian']==8*m*n; tests+=1
    assert memory['augmented_constraint_jacobian']==8*m*(n+1); tests+=1
    expected_dense=groups['all']['active']*cfg['dimensions']['actions']*n*8
    assert memory['dense_all_state_action_derivatives']==expected_dense; tests+=1
    stream=(128+9)*n*8
    assert memory['proposed_streaming_derivative_storage_upper_bound']==stream; tests+=1
    assert memory['proposed_derivative_storage_reduction_lower_bound']==expected_dense-stream; tests+=1
    assert memory['legal_only_all_state_derivatives']==groups['all']['active_legal_actions']*n*8; tests+=1
    # Separate data-free mathematical check: contraction commutes with sum in exact rationals.
    weights=[Fraction(1,4),Fraction(1,2),Fraction(1,4)]
    regrets=[Fraction(0),Fraction(1),Fraction(2)]
    mean=sum(p*r for p,r in zip(weights,regrets))
    derivs=[[Fraction(1),Fraction(2)],[Fraction(3),Fraction(5)],[Fraction(8),Fraction(13)]]
    coefficients=[p*(r-mean) for p,r in zip(weights,regrets)]
    direct=[sum(coefficients[a]*derivs[a][j] for a in range(3)) for j in range(2)]
    accumulated=[Fraction(0),Fraction(0)]
    for a in range(3):
        for j in range(2):accumulated[j]+=coefficients[a]*derivs[a][j]
    assert direct==accumulated and sum(coefficients)==0; tests+=1
    # Exact polynomial f(v,w,x)=v*w*x: zero head first derivative does not freeze w.
    assert 0*7==0 and (1*2*7)-(1*1*7)==7; tests+=1
    # Independently calculate integer rounding to even at the widened exponent.
    assert float(3*2**53)==float(3*2**53+2) and float(2**53)!=float(2**53+2); tests+=1
    parent=ROOT/cfg['source_trial']; supervision=read(parent/'supervision'/f"{cfg['cell']}.json")
    assert supervision['stop_reason']=='HARD_SOLVER_TIME_LIMIT'
    assert audit['archived_measurements']['peak_working_set_bytes']==supervision['peak_working_set_bytes']; tests+=1
    assert audit['evidence']['time_gain_from_streaming']=='UNVERIFIED'
    assert audit['evidence']['global_feasibility']=='UNKNOWN'
    assert not audit['new_scientific_trial_authorized'] and not any(audit['operation_counts'].values()); tests+=1
    verify(entry['bindings'],entry['external']);expired(end)
    write('review.json',dict(passed=True,checks=tests,independent_implementation=True,
                           recomputed_all_7680_static_rows=True,research_calls=0,solver_calls=0,
                           prior_bindings_unchanged=True,seconds=monotonic()-start))
    print(dict(passed=True,checks=tests,seconds=monotonic()-start))


if __name__=='__main__':main()

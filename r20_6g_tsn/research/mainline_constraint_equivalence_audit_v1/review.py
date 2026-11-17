"""Independent saved-data layout, exact score/pair binding and static cost review."""
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
import json
import math
from time import monotonic
import numpy as np
from .common import *


def main():
    begin=monotonic();cfg=read(CONFIG);end=begin+cfg['review_seconds'];entry=read(OUT/'entry.json')
    verify(entry['bindings'],entry['external']);deadline(end)
    actual=read(OUT/'audit.json');candidate=read(OUT/'row_implication.json')
    with gzip.open(ROOT/cfg['metadata'],'rt',encoding='utf-8') as f:meta=[json.loads(line) for line in f]
    with np.load(ROOT/cfg['bundle'],allow_pickle=False) as f:
        z={name:f[name] for name in ['dx','dp','dm','dt','dw','theta_before','logits_before']}
    checks=[];states=[];ew=[];hw=[];nw=0;groups={};index={}
    for i,m in enumerate(meta):
        if i%128==0:deadline(end)
        assert m['global_index']==i
        n=len(m['features']);x=np.zeros((9,27));x[:n]=m['features']
        assert x.tobytes()==z['dx'][i].tobytes()
        assert z['dp'][i].tolist()==[j<n for j in range(9)]
        mask=m['mask']+[False]*(9-n);assert mask==z['dm'][i].tolist()
        assert m['target']==int(z['dt'][i]) and m['weight']==float(z['dw'][i])
        payload={key:m[key] for key in ['mask','weight','features','target']}
        canonical=json.dumps(payload,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
        assert hashlib.sha256(canonical).hexdigest()==m['input_hash']
        index[m['config'],m['record_index']]=i
        for j in range(n):
            terms=[]
            for flow,dx,du in zip(m['exact_debt'],m['delta_X'][j],m['delta_U'][j]):
                term=Fraction(flow['Z'])*Fraction(dx)
                if flow['Y'] is not None:term-=Fraction(flow['Y'])*Fraction(du)/Fraction(flow['period'])**2
                terms.append(term)
            assert sum(terms,Fraction())==Fraction(m['guidance'][j])
        legal=np.flatnonzero(z['dm'][i]).tolist();scores={j:Fraction(m['guidance'][j]) for j in legal}
        regrets={j:max(scores.values())-value for j,value in scores.items()}
        top=max(z['logits_before'][i,j] for j in legal)
        winner=sorted((j for j in legal if z['logits_before'][i,j]==top),
            key=lambda j:(m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))[0]
        varying=max(regrets.values())>min(regrets.values())
        line=dict(states=1,active=int(varying),entry_errors=int(regrets[winner]>0),witness=0,expected=0,high=0,
                  identical_coefficients=0,single_bad_implication=0,retained_expected=0)
        if varying:
            row=dict(global_index=i,active_index=len(states),config=m['config'],record_index=m['record_index'],
                input_hash=m['input_hash'],rule=None,expected_exists=bool(m['critical']),high_exists=False)
            safe=[j for j in legal if regrets[j]<=regrets[winner]]
            safe_top=max(z['logits_before'][i,j] for j in safe)
            q=sorted((j for j in safe if z['logits_before'][i,j]==safe_top),
                key=lambda j:(m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))[0]
            witnesses=[j for j in legal if regrets[j]>regrets[winner]]
            line['witness']=len(witnesses);nw+=len(witnesses)
            row.update(witness_actions=[dict(q=q,j=j) for j in witnesses],legal_actions=legal,
                       critical=m['critical'],regrets={str(j):str(regrets[j]) for j in legal})
            if m['critical']:
                ew.append(i);line['expected']=1
                has_high=any(r>Fraction(1,20) for r in regrets.values()) and any(r<=Fraction(1,20) for r in regrets.values())
                row['high_exists']=has_high
                if has_high:
                    hw.append(i);line['high']=1
                    if all(float(r)==int(r>Fraction(1,20)) for r in regrets.values()):row['rule']='identical_coefficients'
                    elif len([r for r in regrets.values() if r!=0])==1:row['rule']='single_bad_implication'
                line[row['rule'] or 'retained_expected']=1
            states.append(row)
        for tag in ['all',m['config']]:groups.setdefault(tag,Counter()).update(line)
    assert len(meta)==len(index)==7680
    assert {k:dict(v) for k,v in groups.items()}==candidate['groups']==actual['original_groups']
    checks.extend(['all_7680_canonical_inputs_independently_bound','all_exact_G_independently_reconstructed',
                   'all_original_layout_and_config_groups_independently_rebuilt'])
    assert states==candidate['active_states'];checks.append('all_1459_active_state_descriptions_recomputed')
    pairs=read(ROOT/cfg['pairs']);assert len(pairs)==2996
    for pair in pairs:
        assert len(pair['occurrences'])==1;o=pair['occurrences'][0]
        m=meta[index[o['config'],o['record_index']]];t,c=pair['target'],pair['competitor']
        assert t==m['target'] and m['mask'][t] and m['mask'][c]
        assert Fraction(m['guidance'][t])-Fraction(m['guidance'][c])==Fraction(o['gap'])>Fraction(1,20)
    checks.append('all_2996_original_protected_pairs_bound')
    expected_ids={i:nw+j for j,i in enumerate(ew)};high_ids={i:nw+len(ew)+j for j,i in enumerate(hw)}
    relations=[dict(global_index=row['global_index'],config=row['config'],record_index=row['record_index'],
        input_hash=row['input_hash'],expected_row=expected_ids[row['global_index']],
        retained_high_row=high_ids[row['global_index']],rule=row['rule']) for row in states if row['rule']]
    assert relations==candidate['relations'];checks.append('all_implication_row_ids_independently_recomputed')
    m=nw+len(ew)+len(hw)+3;implied={row['expected_row'] for row in relations}
    keep=[i for i in range(m) if i not in implied]
    assert m==4825 and keep==candidate['retained_row_ids']
    assert candidate['represented_rows']==m-len(implied)==actual['represented_rows']
    assert all(j in keep for j in list(range(nw))+list(range(nw+len(ew),m)))
    checks.extend(['retained_row_order_exact_and_no_approximate_rule','all_witness_high_loss_radius_rows_retained'])
    n=len(z['theta_before']);p=n+1
    def memory(rows):
        length=8*p*p+3*rows*p+18*p+6*rows+p*(p-1)//2
        jw=rows+2*p
        return dict(workspace=(length+jw)*8,floating_work_array=length*8,python_jw_array=jw*8,
                    augmented_constraint_jacobian=rows*p*8)
    before=memory(m);after=memory(len(keep))
    assert before==actual['workspace_before_bytes'] and after==actual['workspace_if_represented_bytes']
    assert actual['static_workspace_saved_bytes']==before['workspace']-after['workspace']
    assert actual['static_augmented_J_saved_bytes']==before['augmented_constraint_jacobian']-after['augmented_constraint_jacobian']
    checks.extend(['independent_expanded_workspace_formula','workspace_and_dense_J_savings_recomputed'])
    # Check the two mathematical implications independently, not the primary algebra output.
    for rr in [Fraction(1,10),Fraction(2),Fraction(100)]:
        for old in [Fraction(i,8) for i in range(9)]:
            for new in [Fraction(j,8) for j in range(9)]:
                if new<=old:assert rr*new<=rr*old
    checks.append('independent_rational_singleton_implication')
    old=float.fromhex('0x1.999999999999ap-4');new=float.fromhex('0x1.999999999999bp-4')
    assert new>old and .1*new==.1*old;checks.append('independent_exact_binary_plateau_counterexample')
    c=-Fraction(3,4)*Fraction(1,10**9);tol=Fraction(1,10**9)
    assert max(-c,0)<tol and sum([max(-c,0),max(-c,0)])>=tol
    checks.append('independent_duplicate_violation_sum_counterexample_not_solver_result')
    assert Fraction(1,100)**2<Fraction(1,400)<=Fraction(1,100)**2+Fraction(1,20)**2
    checks.append('independent_radius_coupling_counterexample')
    trial=ROOT/cfg['trial'];events=[json.loads(line) for line in (trial/'telemetry'/f"{cfg['cell']}.jsonl").read_text(encoding='utf-8').splitlines()]
    returned=[];starts={}
    for event in events:
        if event.get('stage')=='slsqp_backend':
            if event['kind']=='enter':starts[event['id']]=event
            else:
                start=starts.pop(event['id']);returned.append(dict(id=event['id'],seconds=event['seconds'],
                    **start['details'],**event['after']))
    ledger=read(OUT/'backend_ledger.json');stop=read(trial/'supervision'/f"{cfg['cell']}.json")
    assert returned==ledger['returned_calls'] and len(starts)==1
    pending=next(iter(starts.values()))
    assert math.isclose(ledger['observed_backend_seconds'],sum(r['seconds'] for r in returned)+stop['stop_observed_at']-pending['since'],abs_tol=1e-9)
    assert all(r['constraints']==m and r['parameters']==n and r['Jacobian_shape']==[m,n+1] for r in returned)
    checks.extend(['all_12_returned_backend_records_and_pending_record_recomputed','backend_shape_and_timing_boundaries_verified'])
    assert not actual['original_SLSQP_finite_trace_equivalence'] and not actual['new_design_or_runtime_admitted']
    assert all(v==0 for v in actual['operations'].values())
    assert actual['runtime_speedup']==actual['global_feasibility']==actual['safe_correction']=='UNKNOWN'
    checks.extend(['no_mathematical_to_numerical_trace_claim','no_new_solver_network_or_checkpoint_read',
                   'no_speedup_correction_or_feasibility_upgrade'])
    verify(entry['bindings'],entry['external']);deadline(end)
    report=dict(passed=True,checks=len(checks),check_names=checks,independent_implementation=True,
        source_states=7680,protected_pairs=2996,all_relations_recomputed=len(relations),
        original_rows=m,represented_rows=len(keep),research_calls=0,solver_calls=0,
        binary_trace_equivalence_verified=False,old_trial_resumed=False,seconds=monotonic()-begin)
    write('review.json',report)
    print(dict(passed=True,checks=len(checks),all_relations_recomputed=len(relations),solver_calls=0),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        write('review_failure.json',dict(passed=False,type=type(error).__name__,message=str(error),solver_calls=0))
        raise

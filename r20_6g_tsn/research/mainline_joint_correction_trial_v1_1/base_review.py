# Independent full review extended with target rows; sealed ancestors are unchanged.
from time import monotonic
from unittest.mock import patch
from collections import Counter
import numpy as np
import torch
from .common import *
from ..mainline_baseline_cache_trial_v1.oracle import full_proxy,own_map,layout,deployed,signed_vector,own_coefficients,gate
from .oracle import joint_proxy,joint_map,joint_layout
from .selection_review import setup_review as joint_setup_review
from ..mainline_behavior_repair_trial_v1 import review as original
from ..mainline_constraint_representation_trial_v1.proxy_review import verify_screen
from ..mainline_behavior_repair_append_trial_v1.audit import audit_cell
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_binding_guard_repair_v1_1.constructor import tree_digest,token
from ..mainline_boundary_attribution.run import calculate
from ..mainline_interior_guard_v1.review import own as independent_inward
from ..mainline_behavior_repair_trial_v1.review import intervals
from fractions import Fraction as F
import hashlib,json

def baseline_review(rows,end):
    meta,_=original.load_metadata()
    for row in rows:
        if not row['completed']:continue
        deadline(end);cell=row['cell'];record=read(RUN/'baseline_runtime'/f'{cell}.json')
        plan=read(RUN/'representation'/f'{cell}.json')['baseline_risk_cache']
        assert record['normal_return'] and record['new_calculations']==0 and record['plan']==plan
        assert record['original_full_gates_unchanged'] and plan['guard_and_all_final_gates_unchanged']
        assert plan['all_parent_integrity_checks_retained'] and plan['full_forward_and_J_unchanged']
        assert plan['precisions']==[80,160] and 0<=record['preparation_seconds']<settings()['cell_seconds']
        with np.load(original.BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as z:old=z['logits_before'].copy()
        lay=joint_layout(cell,meta,old);ids=sorted(set(i for kind in ('expected','high') for i,k in lay[kind]));entries=[]
        for i in ids:
            if len(entries)%64==0:deadline(end)
            m=meta[i];legal=tuple(j for j,v in enumerate(m['mask']) if v);g=tuple(F(s) for s in m['guidance']);top=max(g[j] for j in legal)
            rr={j:top-g[j] for j in legal};relative=tuple(str(F(float(old[i,j]))-F(float(old[i,legal[0]]))) for j in legal)
            constant=tuple(len(set(rr[j] if kind=='expected' else int(rr[j]>F(1,20)) for j in legal))==1 for kind in ('expected','high'))
            ends=[]
            for precision in (80,160):
                answer=intervals(old[i],m,precision)
                ends.append(tuple(tuple(str(v) for v in answer[kind]) for kind in ('expected','high')))
            token=(tuple(m['mask']),tuple(str(v) for v in g),legal,relative,constant,tuple(ends));entries.append((i,token))
        token=(len(meta),tuple(tuple(pair) for pair in lay['expected']),tuple(tuple(pair) for pair in lay['high']),len(lay['witness']),tuple(entries))
        h=hashlib.sha256(json.dumps(token,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        assert h==record['table_hash']==plan['table_hash'] and len(entries)==plan['states']
        row.update(baseline_table_independently_verified=True,baseline_preparation_seconds=record['preparation_seconds'])
    return rows

def interior_review(rows,end):
    for row in rows:
        if not row['completed']:continue
        deadline(end);cell=row['cell'];record=read(RUN/'interior_runtime'/f'{cell}.json')
        plan=read(RUN/'representation'/f'{cell}.json');p=plan['interior_guard']
        assert record['normal_return'] and record['new_calculations']==0 and record['plan']==p
        assert p['original_ftol']==settings()['ftol']==1e-9 and p['guard']>=20*settings()['ftol']
        assert p['largest_native_feasibility_allowance']==10*settings()['ftol']
        assert p['Jacobian_unchanged'] and p['final_old_and_signed_and_stored_gates_unchanged']
        assert p['objective_and_norm_callbacks_unchanged'] and p['conservative_subset_not_equivalent_feasible_set']
        if record['cache_present']:
            with np.load(RUN/'interior_runtime'/f'{cell}.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
            assert a['indices'].tolist()==p['represented_ids']
            expected,eta=independent_inward(a['unshifted'],a['indices'],settings()['ftol'])
            assert expected.tobytes()==a['guarded'].tobytes() and eta==p['guard']
            assert digest(a['unshifted'])==record['base_hash'] and digest(a['guarded'])==record['guarded_hash']
            with np.load(RUN/'signed_runtime'/f'{cell}.npz',allow_pickle=False) as z:signed_u=z['cached_u'].copy()
            assert record['cache_matches_signed_cache']==np.array_equal(signed_u,a['cached_u'])
            if record['cache_matches_signed_cache']:
                with np.load(RUN/'signed'/f'{cell}.npz',allow_pickle=False) as z:full=z['full_signed'].copy()
                assert full[np.array(plan['retained_row_ids'])].tobytes()==a['unshifted'].tobytes()
            screen=read(RUN/'screen'/f'{cell}.json')
            raw=screen['raw_solver']['success']
            if raw:
                with np.load(RUN/'screen'/f'{cell}.npz',allow_pickle=False) as z:final=z['raw_final_x'].copy()
                assert record['cache_is_final_x']==np.array_equal(final,a['cached_u'])
            assert record['total_negative']==float(-np.minimum(a['guarded'],0).sum())
            if raw and record['cache_is_final_x']:
                assert record['total_negative']<10*settings()['ftol']
                assert np.all(a['unshifted'][a['indices']]>0)
            row.update(interior_cache_independently_verified=True,interior_cache_final=record['cache_is_final_x'],
                interior_cache_matches_signed=record['cache_matches_signed_cache'],interior_total_negative=record['total_negative'])
        else:row['interior_cache_independently_verified']=False
    return rows

def arrays_for(cell):
    with np.load(original.BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
    v,s,c=cell.split('_');l=original.Learner.load(original.OLD/v/s/f'checkpoint{int(c[2:])}.pt')
    b={k:torch.tensor(value) for k,value in a.items() if k in ('dx','dp','dm','dt','dw','x','p','mask','t','w','idx','ids','second','adv','targetv','action','oldlogp')}
    b['lam']=l.config['guide_schedule']['start']+(l.config['guide_schedule']['end']-l.config['guide_schedule']['start'])*int(c[2:])/(l.config['episodes']-1)
    with torch.no_grad():loss=float(calculate(l,b,v,l.config)['total'])
    return l,b,a,loss

def representation_and_signed_review(meta,end):
    e=read(RUN/'execution.json');complete=set(e['completed']);rows=[]
    for path in sorted((RUN/'representation').glob('*.json')):
        deadline(end);cell=path.stem;assert cell in cells();plan=read(path)
        with np.load(original.BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as z:baseline=z['logits_before'].copy()
        n,ids,relations=joint_map(cell,meta,baseline);lay=joint_layout(cell,meta,baseline)
        assert n==plan['original_rows'] and ids==plan['retained_row_ids'] and relations==plan['relations']
        assert plan['parameters']==2305 and plan['full_states']==7680 and plan['signed_risk']['layout_hash']==tree_digest(lay)
        assert plan['binding']['cell']==cell
        if (RUN/'setup'/f'{cell}.json').exists():
            s=read(RUN/'setup'/f'{cell}.json');assert s['constraints']==n and s['represented_constraints']==len(ids)
        row=dict(cell=cell,original_rows=n,represented_rows=len(ids),omitted_expected=len(relations),full_mapping_verified=True,
                 completed=cell in complete,proxy_recomputed=False,signed_cache_recomputed=False)
        if cell in complete:
            result=read(RUN/'cells'/f'{cell}.json');screen=read(RUN/'screen'/f'{cell}.json');sg=result['signed_risk_screen']
            assert result['representation_screen']==screen and screen['row_map_hash']==digest(plan) and screen['basis_binding']==plan['binding']['source_basis']
            assert result['solver']['success_role']=='proposal_branch_gate' and result['solver']['raw_solver']==screen['raw_solver']
            l,b,a,loss=arrays_for(cell);raw_ok=screen['raw_solver']['success'];old_ok=False
            if raw_ok:
                with np.load(RUN/'screen'/f'{cell}.npz',allow_pickle=False) as z:oldarchive={k:z[k].copy() for k in z.files}
                assert digest(oldarchive['raw_final_x'])==screen['raw_x_hash']
                old=joint_proxy(cell,l,b,meta,a['theta_before'],a['delta_predicted'],baseline,loss,oldarchive['raw_final_x'])
                # Old checker expects old-only permission; verify that scope separately, then actual dual permission below.
                legacy_scope=dict(screen,proposal_branch_permission=bool(np.all(old>=0)))
                old_status=verify_screen(legacy_scope,plan,oldarchive,old);old_ok=old_status=='FULL_PROXY_PASS'
                row.update(proxy_recomputed=True,full_proxy_status=old_status,all_old_full_values_bitwise=True)
            else:
                assert screen['full_proxy_status']=='NOT_RUN_NORMAL_NONCONVERGENCE' and not (RUN/'screen'/f'{cell}.npz').exists()
                row['full_proxy_status']='NOT_RUN_NORMAL_NONCONVERGENCE'
            if (RUN/'signed'/f'{cell}.npz').exists():
                with np.load(RUN/'signed'/f'{cell}.npz',allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
                with np.load(RUN/'signed_runtime'/f'{cell}.npz',allow_pickle=False) as z:u=z['cached_u'].copy()
                rec=read(RUN/'signed_runtime'/f'{cell}.json');assert rec['existing_cache_only_no_new_calculation'] and rec['parameters']==2305 and rec['full_input_states']==7680
                theta,new,weights=deployed(l,b,a['theta_before'],a['delta_predicted'],u)
                assert theta.tobytes()==data['stored_parameters'].tobytes() and new.tobytes()==data['logits'].tobytes() and weights.tobytes()==data['weights'].tobytes()
                old_cache=joint_proxy(cell,l,b,meta,a['theta_before'],a['delta_predicted'],baseline,loss,u)
                full,counts=signed_vector(old_cache,lay,meta,baseline,new,lambda:deadline(end))
                assert full.tobytes()==data['full_signed'].tobytes()
                expected_coeff=np.zeros((len(lay['active']),2,9),np.float64)
                for i,k in lay['expected']:
                    if k%64==0:deadline(end)
                    expected_coeff[k]=own_coefficients(new[i],meta[i])
                assert expected_coeff.tobytes()==data['coefficients'].tobytes()
                assert rec['signed_layout_hash']==tree_digest(lay)
                assert rec['cache_is_final_x']==(raw_ok and np.array_equal(u,oldarchive['raw_final_x']))
                row.update(signed_cache_recomputed=True,cached_point_is_final=rec['cache_is_final_x'],signed_risk_rows=counts['rows'],signed_directions=counts['directions'],
                    signed_all_full_rows_bitwise=True,actual_stored_parameter_and_deployment_verified=True,coefficient_rows_verified=len(lay['expected']))
                if sg is not None:
                    assert rec['cache_is_final_x'] and sg['values_hash']==tree_digest(token(full)) and sg['full_rows']==n
                    assert sg['minimum']==float(full.min()) and sg['negative_rows']==int((full<0).sum())
                    assert sg['status']==('SIGNED_FULL_PASS' if np.all(full>=0) else 'REJECT_SIGNED_FULL')
            else:assert sg is None
            signed_ok=sg is not None and sg['status']=='SIGNED_FULL_PASS';allowed=gate(old_ok,signed_ok,raw_ok)
            assert result['solver']['success']==allowed and screen['proposal_branch_permission']==allowed
            assert (sg is not None)==(raw_ok and old_ok)
            if not allowed:
                assert result['finite'] is None and result['counts']['final_parameter_proposals']==0
                if raw_ok and not old_ok:assert result['status']=='REJECT_FULL_PROXY'
                if old_ok and not signed_ok:assert result['status']=='REJECT_SIGNED_RISK'
            else:assert result['finite']['states']==7680
            counts=result['signed_interface_counts'];signed=read(RUN/'signed'/f'{cell}.json')
            assert signed['screen']==sg and signed['counts']==counts and signed['normal_return']
            assert counts['full_forward_states']==counts['full_state_forwards']*7680
            assert counts['coefficient_states']==counts['full_state_forwards']*len(lay['expected'])
            legal=sum(sum(meta[i]['mask']) for i in lay['active'])
            assert counts['extra_analytic_legal_actions']==counts['signed_J_calls']*legal
            k=read(RUN/'native'/f'{cell}.json');binding=read(RUN/'binding'/f'{cell}.json')
            assert k['normal_return'] and k['compiled_calls']==signed['native_calls']>0 and k['variant']=='batched' and k['pointer_arity']==36
            assert k['library_sha256']==plan['native_backend']['library_sha256'] and k['signed_risk_callbacks_changed']
            assert binding['normal_return'] and binding['checks']['legacy']>=4 and binding['checks']['binary']>0 and binding['no_fingerprint_result_cache']
            assert binding['source_basis']==signed['original_source_basis']==plan['binding']['source_basis']
            assert binding['legacy_source_basis']==signed['legacy_basis']==plan['binding']['legacy_source_basis']
            row.update(dual_gate_verified=True,compiled_calls=k['compiled_calls'],signed_extra_counts=counts,binding_lifecycle_verified=True)
        rows.append(row)
    return rows

def main():
    begin=monotonic();end=begin+settings()['review_seconds'];value=entry();torch.set_num_threads(1)
    with patch.object(original,'setup_review',joint_setup_review),patch.object(original,'CONFIG',SCIENTIFIC),patch.object(original,'OUT',RUN),patch.object(original,'write',lambda n,v:write_at(RUN,n,v)),patch.object(original,'check_bindings',lambda bindings:verify(bindings,value['external'])):
        original.main()
    meta,pairs=original.load_metadata();rows=representation_and_signed_review(meta,end);interior_review(rows,end);baseline_review(rows,end)
    execution=read(RUN/'execution.json');complete=set(execution['completed']);telemetry=[]
    for path in sorted((RUN/'telemetry').glob('*.jsonl')):
        deadline(end);cell=path.stem;assert cell in cells()
        if cell in complete:
            s=read(RUN/'supervision'/f'{cell}.json');assert s['exit_code']==0 and s['stop_reason'] is None
        telemetry.append(audit_cell(RUN,cell,cell in complete))
    assert complete=={r['cell'] for r in telemetry if r['normal_return']}
    assert complete=={r['cell'] for r in rows if r['completed']}
    for row in rows:
        if row['completed']:
            obs=next(x for x in telemetry if x['cell']==row['cell'])['event_review']['completed'];c=row['signed_extra_counts']
            assert c['signed_value_calls']==obs.get('signed_risk_values',{}).get('calls',0)
            assert c['signed_J_calls']==obs.get('signed_risk_Jacobian',{}).get('calls',0)
            assert obs.get('fixed_baseline_risk_preparation',{}).get('calls',0)==1
    verify(value['bindings'],value['external']);deadline(end)
    write_at(RUN,'representation_review.json',dict(passed=True,cells=rows,complete_proxy_oracle_calls=sum(r['proxy_recomputed'] for r in rows),full_mapping_independent=True,
        full_proxy_independent_bitwise=True,new_solver_calls=0,seconds=monotonic()-begin))
    write_at(RUN,'signed_review.json',dict(passed=True,cells=rows,new_solver_calls=0,full_cache_risk_rows=sum(r.get('signed_risk_rows',0) for r in rows),
        risk_J_all_columns_revalidated_on_research=False,independent_endpoint_and_forward=True,shared_Decimal_exp_kernel=True,reused_original_independent_certificate=True))
    write_at(RUN,'telemetry_review.json',dict(passed=True,cells=telemetry,new_solver_calls=0,counts_incomplete_are_lower_bounds=True,backend_internal_subprogram_observed=False))
    print(dict(signed_review_passed=True,completed=len(complete)),flush=True)

if __name__=='__main__':main()

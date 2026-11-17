"""Complete planned independent checks at existing points; no new experiment."""
from copy import deepcopy
from time import monotonic
from unittest.mock import patch
import torch
from .common import *
from .decoder import decode,typed_read
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_baseline_cache_trial_v1 import review as independent
from ..mainline_behavior_repair_append_trial_v1.audit import audit_cell
from ..mainline_exp_reuse_trial_v1_1 import review as extra

def main():
    begin=monotonic();c=read(PLAN);end=begin+c['review_seconds'];e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    torch.set_num_threads(1);parent=read(BASE/'artifacts/mainline_exp_reuse_adapter_v1/implementation_checks.json')['cases'][0]['exp_reuse']
    source=Path(next(p for p in parent['sources'] if p.endswith('constructor.py')))
    assert sha(source)==parent['sources'][str(source)]
    # Explicit source type evidence, rather than accepting arbitrary coercions.
    import ast
    nodes=[v for v in ast.walk(ast.parse(source.read_text(encoding='utf-8'))) if isinstance(v,ast.keyword) and v.arg=='precision']
    assert len(nodes)==1 and isinstance(nodes[0].value,ast.Tuple) and ast.literal_eval(nodes[0].value)==(80,160)
    names=[];records=[]
    for file in sorted((RUN/'representation').glob('*.json')):
        plan=read(file);typed=decode(plan,parent)
        if (RUN/'screen'/file.name).exists():
            screen=read(RUN/'screen'/file.name)
            assert digest(plan)!=screen['row_map_hash'] and digest(typed)==screen['row_map_hash']
            assert screen['basis_binding']==plan['binding']['source_basis']
            # Restoring the tuple in another location cannot pass the full digest.
            bad=deepcopy(typed);bad['exp_reuse']['precision']=[80,160]
            assert digest(bad)!=screen['row_map_hash'];names.append(file.stem+'_type_sensitive_full_hash')
        for key,value in [('precision',[160,80]),('flags_restored',False),('persistent_memos',True),('all_original_arithmetic_and_final_gates_retained',False)]:
            bad=deepcopy(plan);bad['exp_reuse'][key]=value
            try:decode(bad,parent)
            except ValueError:pass
            else:raise AssertionError('changed complete plan admitted')
            names.append(file.stem+'_'+key+'_rejected')
        records.append(dict(cell=file.stem,only_original_precision_tuple_restored=True,archived_bytes_changed=False,
            full_original_digest_verified=(RUN/'screen'/file.name).exists()))
    # The original independent finite certificate already succeeded and is frozen.
    # Do not call its main again; complete only the checks which did not run.
    prior=read(RUN/'review.json');assert prior['passed'];write_at(OUT,'review.json',dict(prior,reused_sealed_numeric_certificate=True))
    with patch.object(independent,'RUN',RUN),patch.object(independent,'read',typed_read):
        meta,_=independent.original.load_metadata()
        rows=independent.representation_and_signed_review(meta,end)
        independent.interior_review(rows,end);independent.baseline_review(rows,end)
    ex=read(RUN/'execution.json');complete=set(ex['completed']);telemetry=[]
    for file in sorted((RUN/'telemetry').glob('*.jsonl')):
        telemetry.append(audit_cell(RUN,file.stem,file.stem in complete))
    assert complete=={v['cell'] for v in telemetry if v['normal_return']}=={v['cell'] for v in rows if v['completed']}
    for row in rows:
        if row['completed']:
            obs=next(v for v in telemetry if v['cell']==row['cell'])['event_review']['completed'];counts=row['signed_extra_counts']
            assert counts['signed_value_calls']==obs.get('signed_risk_values',{}).get('calls',0)
            assert counts['signed_J_calls']==obs.get('signed_risk_Jacobian',{}).get('calls',0)
            assert obs.get('fixed_baseline_risk_preparation',{}).get('calls',0)==1
    write_at(OUT,'representation_review.json',dict(passed=True,cells=rows,new_solver_calls=0,typed_plan_only=True))
    write_at(OUT,'signed_review.json',dict(passed=True,cells=rows,new_solver_calls=0,
        full_cache_risk_rows=sum(v.get('signed_risk_rows',0) for v in rows),shared_Decimal_exp_kernel=True,
        existing_points_only=True,additional_parameter_points=0,risk_J_all_columns_revalidated_on_research=False))
    write_at(OUT,'telemetry_review.json',dict(passed=True,cells=telemetry,new_solver_calls=0))
    for name,fn in [('guard_review',extra.guard_review),('marshal_review',extra.marshal_review),('exp_review',extra.exp_review)]:
        data=fn(end);write_at(OUT,name+'.json',dict(passed=True,cells=data,new_solver_calls=0))
    verify(e['bindings'],e['external'])
    if monotonic()>=end:raise TimeoutError('aggregate original review budget')
    write_at(OUT,'typed_plan_review.json',dict(passed=True,checks=len(names),names=names,cells=records,
        original_source_tuple_verified=True,only_schema_type_restoration=True,no_old_artifact_changes=True,
        independent_numeric_certificate_reused_not_repeated=True,additional_parameter_points=0,new_solver_calls=0,
        planned_existing_final_and_cache_checks_completed=True,seconds=monotonic()-begin))
    print(dict(forensic_review_passed=True,checks=len(names),cache_risk_rows=sum(v.get('signed_risk_rows',0) for v in rows)),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as ex:write_at(OUT,'failure.json',dict(error=repr(ex),no_retry=True));raise

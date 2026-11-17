"""Create a prospective budget experiment. Never edit or resume an old trial."""
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
OLD=BASE/'research/mainline_signed_cache_marshal_trial_v1'
NEW=BASE/'research/mainline_budget_sensitivity_trial_v1'

def main():
    NEW.mkdir(exist_ok=False)
    for name in ('__init__.py','constructor.py','bridge.py','runtime.py','checks.py','review.py'):
        (NEW/name).write_text((OLD/name).read_text(encoding='utf-8'),encoding='utf-8')
    scientific=json.loads((BASE/'configs/mainline_behavior_repair_trial_v1.json').read_text(encoding='utf-8'))
    scientific['solver_seconds']=180
    # This field governs orchestration, not the numerical constructor.
    scientific['stop_on_integrity_resource_or_timeout']=False
    (BASE/'configs/mainline_budget_sensitivity_scientific_v1.json').write_text(json.dumps(scientific,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    plan=json.loads((BASE/'configs/mainline_signed_cache_marshal_trial_v1.json').read_text(encoding='utf-8'))
    plan.update(id='MAINLINE-BUDGET-SENSITIVITY-v1',solver_seconds=180,
        parent='r20_6g_tsn/artifacts/mainline_signed_cache_marshal_cost_audit_v1/delivery_manifest.json',
        scope='prospective 120/180 second budget sensitivity, same frozen compute and original18',
        authorization='2026-10-11 用户：按你的建议进行下一轮',
        scientific_config='r20_6g_tsn/configs/mainline_budget_sensitivity_scientific_v1.json',
        diagnostic_cutoff_seconds=120,continue_isolated_timeouts=True,
        continue_requires='owned process exited, valid status journal, frozen sources unchanged, resource caps intact',
        resource_integrity_errors_abort_batch=True,old_budget_trial_immutable=True)
    (BASE/'configs/mainline_budget_sensitivity_trial_v1.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    bridge=(NEW/'bridge.py').read_text(encoding='utf-8')
    bridge=bridge.replace("from ..mainline_signed_risk_adapter_v1 import bridge as inherited", "from ..mainline_signed_risk_adapter_v1 import bridge as inherited\nfrom ..mainline_behavior_repair_trial_v1 import worker")
    bridge=bridge.replace("patch.object(inherited.original,'Recorder',GuardRecorder):", "patch.object(inherited.original,'Recorder',GuardRecorder),patch.object(worker,'CONFIG',SCIENTIFIC):")
    (NEW/'bridge.py').write_text(bridge,encoding='utf-8')
    runtime=(NEW/'runtime.py').read_text(encoding='utf-8')
    runtime=runtime.replace('import sys','import sys\nfrom time import monotonic')
    runtime=runtime.replace("    with bridge.worker_context(RUN,cell,e) as holder:worker.main(cell)", """    holder={}
    try:
        with bridge.worker_context(RUN,cell,e) as holder:worker.main(cell)
    except TimeoutError as error:
        obj=holder.get('constructor');now=monotonic()
        # Never mistake parameter/J evaluation caps for elapsed-time expiration.
        if str(error)=='registered phase deadline':
            since=obj.observer.solver_since if obj is not None else None
            kind=('HARD_SOLVER_TIME_LIMIT' if since is not None and now-since>=settings()['solver_seconds']
                else 'HARD_PHASE_TIME_LIMIT' if obj is not None and now>=obj.end else None)
            if kind:
                write_at(RUN,'worker_deadlines/'+cell+'.json',dict(reason=kind,observed_at=now,
                    solver_since=since,exception=str(error),counts=dict(obj.counts),no_candidate_certification=True))
        raise""")
    (NEW/'runtime.py').write_text(runtime,encoding='utf-8')
    checks=(NEW/'checks.py').read_text(encoding='utf-8')
    checks=checks.replace('    source_control(names)','    source_control(names)\n    from .controls import check_budget\n    check_budget(names)')
    (NEW/'checks.py').write_text(checks,encoding='utf-8')
    review=(NEW/'review.py').read_text(encoding='utf-8')
    review=review.replace("with patch.object(inherited,'RUN',RUN),patch.object(inherited,'entry',entry):inherited.main()", "with patch.object(inherited,'RUN',RUN),patch.object(inherited,'entry',entry),patch.object(inherited,'settings',settings),patch.object(inherited.original,'CONFIG',SCIENTIFIC):inherited.main()")
    review=review.replace("    print(dict(guard_review_passed=True", "    from .budget_review import review_budget\n    review_budget(end)\n    print(dict(guard_review_passed=True")
    # Preparation-only timeout evidence must not be promoted to a solver/control pass.
    review=review.replace("        plan=read(RUN/'representation'/f'{cell}.json')['guarded_backend']", "        if not (RUN/'representation'/f'{cell}.json').exists():\n            assert cell not in complete and not starts\n            rows.append(dict(cell=cell,completed=False,preparation_only=True,guard_plan_verified=False));continue\n        plan=read(RUN/'representation'/f'{cell}.json')['guarded_backend']")
    review=review.replace("        assert solver and exits[0]['sequence']<solver[0]['sequence']", "        if not solver:\n            assert cell not in complete\n            rows.append(dict(cell=cell,completed=False,preparation_only=True,actual_marshal_plan_verified=True));continue\n        assert exits[0]['sequence']<solver[0]['sequence']")
    review=review.replace("        solver=[v for v in events if v['kind']=='enter' and v['stage']=='solver'];assert len(solver)==1", "        solver=[v for v in events if v['kind']=='enter' and v['stage']=='solver']\n        if not solver:\n            assert cell not in complete\n            rows.append(dict(cell=cell,completed=False,preparation_only=True,all_cache_plan_and_source_verified=True));continue\n        assert len(solver)==1")
    (NEW/'review.py').write_text(review,encoding='utf-8')
    print(dict(created=True,old_files_modified=False,research_executed=False))

if __name__=='__main__':main()

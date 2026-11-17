"""Prospective full coverage, isolated budget exhaustion, observation only."""
import json
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]

def main():
    old=BASE/'research/mainline_budget_sensitivity_trial_v1_1';new=BASE/'research/mainline_full_coverage_trial_v1'
    new.mkdir(exist_ok=False)
    for file in old.glob('*.py'):
        if file.name in ('common.py','budget_review.py','controls.py'):continue
        s=file.read_text(encoding='utf-8').replace('mainline_budget_sensitivity_trial_v1_1.runtime','mainline_full_coverage_trial_v1.runtime')
        if file.name=='constructor.py':
            s=s.replace('    def basis_hash(self):', '''    def represented_values(self,u,original_fun):
        out=super().represented_values(u,original_fun)
        archive=getattr(self.observer,'diagnostic_archive',None)
        if archive is not None:archive.record(self,u,out)
        return out

    def basis_hash(self):''')
        if file.name=='bridge.py':
            s=s.replace('from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder','from .observations import ObservationRecorder as GuardRecorder')
            s=s.replace("    with patch.object(inherited,'admission',admission)","    created=[]\n    def recorder(sink):\n        obj=GuardRecorder(sink);created.append(obj);return obj\n    try:\n        with patch.object(inherited,'admission',admission)")
            s=s.replace("patch.object(inherited.original,'Recorder',GuardRecorder)","patch.object(inherited.original,'Recorder',recorder)")
            s=s.replace("        with inherited.worker_context(out,cell,e,synthetic_only=synthetic_only) as holder:yield holder", "            with inherited.worker_context(out,cell,e,synthetic_only=synthetic_only) as holder:yield holder\n    finally:\n        for obj in created:obj.diagnostic_archive.close()")
        if file.name=='runtime.py':
            s=s.replace("        # Never mistake parameter/J evaluation caps for elapsed-time expiration.","""        if obj is not None and str(error) in ('parameter evaluation cap','Jacobian evaluation cap'):
            key='parameter_evaluations' if str(error)=='parameter evaluation cap' else 'jacobian_evaluations'
            maximum='max_parameter_evaluations' if key=='parameter_evaluations' else 'max_jacobian_evaluations'
            if obj.counts[key]==settings()[maximum] and obj.counts['solver_calls']==1 and obj.counts['final_parameter_proposals']==0:
                write_at(RUN,'worker_limits/'+cell+'.json',dict(reason='PARAMETER_EVALUATION_CAP' if key=='parameter_evaluations' else 'JACOBIAN_EVALUATION_CAP',
                    exception=str(error),count_key=key,count=obj.counts[key],maximum=settings()[maximum],
                    counts=dict(obj.counts),solver_since=obj.observer.solver_since,observed_at=now,no_candidate_certification=True))
        # Time exhaustion and count exhaustion remain distinct.""")
        if file.name=='run.py':
            s=s.replace("TIMEOUTS=('HARD_SOLVER_TIME_LIMIT','HARD_PHASE_TIME_LIMIT')", "TIMEOUTS=('HARD_SOLVER_TIME_LIMIT','HARD_PHASE_TIME_LIMIT')\nLIMITS=('PARAMETER_EVALUATION_CAP','JACOBIAN_EVALUATION_CAP')")
            s=s.replace('timed_out=[];stop=None','timed_out=[];limit_exhausted=[];stop=None')
            s=s.replace('if reason in TIMEOUTS and continuation_check(result,c):','if reason in TIMEOUTS+LIMITS and continuation_check(result,c):')
            s=s.replace('            timed_out.append(cell)','            (timed_out if reason in TIMEOUTS else limit_exhausted).append(cell)')
            s=s.replace("timeout_not_a_candidate_pass=True,post_stop_live_memory='UNKNOWN'", "timeout_not_a_candidate_pass=True,local_stop_reason=reason,post_stop_live_memory='UNKNOWN'")
            s=s.replace('timed_out=timed_out,expected_cells=cells(),','timed_out=timed_out,limit_exhausted=limit_exhausted,expected_cells=cells(),')
            s=s.replace("separate_attempt=True,old_attempt_resumed=False,training_permission=False)","separate_attempt=True,old_attempt_resumed=False,training_permission=False,coverage_requires='18 distinct registered cells attempted')")
        if file.name=='supervision.py':
            s=s.replace("    if result['sampled_peak_working_set_bytes']", """    limit=Path(out)/'worker_limits'/f'{cell}.json'
    if cell and result['exit_code'] and result['stop_reason'] is None and limit.exists():
        m=read(limit);j=result['journal'];assert j is not None
        field='parameter_evaluations' if m['reason']=='PARAMETER_EVALUATION_CAP' else 'jacobian_evaluations'
        maximum='max_parameter_evaluations' if field=='parameter_evaluations' else 'max_jacobian_evaluations'
        text='parameter evaluation cap' if field=='parameter_evaluations' else 'Jacobian evaluation cap'
        assert m['reason'] in ('PARAMETER_EVALUATION_CAP','JACOBIAN_EVALUATION_CAP')
        assert m['exception']==text and m['count_key']==field and m['count']==m['maximum']==settings()[maximum]
        assert m['counts']==j['last_state']['counts'] and m['counts'][field]==m['count']
        assert m['counts']['solver_calls']==1 and m['counts']['final_parameter_proposals']==0
        assert (Path(ROOT)/result['stderr']).read_text(encoding='utf-8').strip().splitlines()[-1]=='TimeoutError: '+text
        result.update(stop_reason=m['reason'],worker_limit_marker_verified=True)
    if result['sampled_peak_working_set_bytes']""")
        if file.name=='checks.py':
            s=s.replace('from .controls import check_budget','from .coverage_controls import check_budget')
            s=s.replace("    names.append('zero_checkpoint_or_solver_or_training_and_RNG_preserved')", "    from .observation_controls import check_observations\n    check_observations(names,end,e)\n    names.append('zero_checkpoint_or_solver_or_training_and_RNG_preserved')")
        if file.name=='review.py':
            s=s.replace('    print(dict(guard_review_passed=True', '    from .diagnostic_review import review_diagnostics\n    review_diagnostics(end)\n    print(dict(guard_review_passed=True')
            for folder in ('guard_runtime','marshal_runtime','exp_runtime','cache_runtime'):
                s=s.replace(f"assert not (RUN/'{folder}'/f'{{cell}}.json').exists()",f"inactive_archive(cell,RUN/'{folder}'/f'{{cell}}.json')")
            s=s.replace('def main():', """def inactive_archive(cell,path):
    if path.exists():
        s=read(RUN/'supervision'/f'{cell}.json')
        assert s['stop_reason']=='HARD_PHASE_TIME_LIMIT' and s['journal']['last_state']['phase']=='complete'
        # Archive production can finish before a post-worker phase watchdog fires.
        # It remains excluded from candidate admission unless the owned worker returned normally.
        assert read(path)['normal_return']

def main():""")
        (new/file.name).write_text(s,encoding='utf-8')
    c=json.loads((BASE/'configs/mainline_budget_sensitivity_scientific_v1.json').read_text(encoding='utf-8'))
    c.update(execution_seconds_including_preparation=7200,output_bytes=536870912)
    (BASE/'configs/mainline_full_coverage_scientific_v1.json').write_text(json.dumps(c,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    p=json.loads((BASE/'configs/mainline_budget_sensitivity_trial_v1_1.json').read_text(encoding='utf-8'))
    p.update(id='MAINLINE-FULL-COVERAGE-DIAGNOSTIC-v1',parent='r20_6g_tsn/artifacts/mainline_budget_boundary_audit_v1_1/delivery_manifest.json',
        authorization='2026-10-11 用户：按建议来做完整覆盖诊断，这次必须测完全部边界',
        scope='all original18 attempted; same per-cell search; observational arrays and isolated budget stops',
        scientific_config='r20_6g_tsn/configs/mainline_full_coverage_scientific_v1.json',preflight_seconds=600,
        execution_seconds_including_preparation=7200,output_bytes=536870912,
        continue_parameter_and_J_limits=True,diagnostic_arrays='each distinct successful constraint evaluation, u and represented constraint values',
        diagnostic_no_extra_forward_or_J=True,complete_coverage_requires='18 distinct registered cells attempted')
    (BASE/'configs/mainline_full_coverage_trial_v1.json').write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(dict(created=True,old_trials_unchanged=True,research_executed=False))

if __name__=='__main__':main()

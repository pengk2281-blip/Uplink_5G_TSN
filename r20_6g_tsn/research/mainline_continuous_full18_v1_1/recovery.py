"""Materialize audited current-issued adoptions; never adopt a serialized Step."""
import sys,shutil,json
from time import monotonic
from .common import *
from .counts import initial_counts
from ..mainline_behavior_repair_append_log_v1.transport import AppendOnlySink
from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder
POINTS=dict(zip(RECOVERED,[19,13,66]))

def copy(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    with source.open('rb') as src,target.open('xb') as dst:shutil.copyfileobj(src,dst)

def source_prefix(cell):
    n=POINTS[cell];solver=OLD/'origins'/cell/'path01/solver'
    mark=read(solver/f'accepted_positions/{cell}/position{n:03d}.json')
    assert mark['mode']==0 and mark['stage']=='restoration'
    events=[json.loads(line) for line in (OLD/'telemetry'/f'{cell}.jsonl').read_text(encoding='utf-8').splitlines()]
    native=next(a for a in events if a['sequence']==mark['event_sequence'])
    assert native['kind']=='exit' and native['stage']=='slsqp_backend' and native['after']['mode_after']==0
    counts=dict(native['counts']);counts['accepted_position_records']=n;counts['continuous_iterations']=mark['iteration']
    return counts,mark,solver

def main(cell):
    e=entry();assert cell in RECOVERED;begin=monotonic();counts=initial_counts();sink=AppendOnlySink(cell,OUT,65536);observer=GuardRecorder(sink)
    observer.external_phase('preparation',counts)
    try:
        source=CERT/'cells'/cell;row=next(r for r in read(CERT/'analysis.json')['rows'] if r['cell']==cell)
        assert row['genuine_current_issued_shadow_adoption'] and row['independent_review']['independent_finite_certificate']
        prefix,mark,solver=source_prefix(cell)
        for key in counts:counts[key]=prefix.get(key,0)+row['primary_certification_counts'].get(key,0)
        counts['recovered_native_iterations']=mark['iteration']
        assert counts['continuous_iterations']<=200 and counts['parameter_evaluations']<=1000 and counts['jacobian_evaluations']<=1000
        observer.external_phase('solver',counts);frame=observer.begin('solver')
        leaf=OUT/'origins'/cell/'path01'
        for file in sorted(source.rglob('*')):
            if file.is_file():copy(file,leaf/file.relative_to(source))
        # Preserve original native plan/epoch as provenance. It is not rebound
        # to the different current-issued certification epoch.
        copy(solver/'plan.json',leaf/'solver/plan.json');copy(solver/'basis.npz',leaf/'solver/basis.npz')
        copy(OLD/'bootstrap'/f'{cell}.npz',OUT/'bootstrap'/f'{cell}.npz')
        for folder in ['targets','selection','representation']:copy(OLD/folder/f'{cell}.json',OUT/folder/f'{cell}.json')
        write_at(leaf,'recovery.json',dict(source_certification=source.relative_to(ROOT).as_posix(),source_native=solver.relative_to(ROOT).as_posix(),
            source_mode0=mark,source_certification_manifest_sha=sha(CERT/'delivery_manifest.json'),
            already_executed_current_issued_adoption=True,serialized_Step_not_adopted=True,new_model_operations=0,new_solver_calls=0,
            native_plan_old_epoch_preserved=True,actual_independent_review_reused=True))
        write_at(leaf/'solver','solver.json',dict(stages=[dict(stage='restoration',iterations=mark['iteration'],
            mode0_return_verified=True,raw_auxiliary_value_not_reconstructed=True)],iterations=mark['iteration'],
            structural_gate_pass=True,terminal_after_restoration=True,recovered_common_prefix=True,new_solver_calls=0))
        observer.end(frame);observer.external_phase('certificate',counts)
        # A single step here compares precisely theta0 -> endpoint. Its complete
        # certificate is also the cumulative certificate; copy, do not recompute.
        cumulative=OUT/'cumulative'/cell
        for folder in ['source','proposals','states']:
            for file in sorted((source/folder).rglob('*')):
                if file.is_file():copy(file,cumulative/folder/file.relative_to(source/folder))
        original=read(source/'record.json');finite=original['finite'];assert finite['status']=='SAFE_CORRECTION' and row['terminal_pass']
        write_at(cumulative,'record.json',dict(cell=cell,status=finite['status'],finite=finite,cumulative_only=True,
            reused_identical_single_step_comparison=True,source_record_sha=sha(source/'record.json')))
        result=dict(cell=cell,path_attempted=['path01'],path_adopted=['path01'],path_stop=None,path_complete=True,
            final_fixed_target_pass=True,cumulative=finite,cumulative_non_norm_correction_pass=True,
            finite_step_shadow_correction_verified=True,unexecuted_suffix=MAX_STEPS-1,counts=counts,
            actual_live_hash_before=original['before_snapshot_hash'],actual_live_hash_after=original['before_snapshot_hash'],
            source_teacher_and_batch_frozen=True,original_single_step_acceptance_changed=False,original18_revalidated=False,
            original_single_step_passes=1,recovered_common_prefix=True,cumulative_reuses_identical_step_certificate=True,
            new_recovery_model_calls=0,new_recovery_solver_calls=0,source_certification_counts=row['primary_certification_counts'],
            source_prefix_counts=prefix,source_independent_forward_counts=row['independent_forward_counts'],
            source_independent_autograd_calls=row['independent_autograd_calls'],validation_counts=row['validation_counts'],
            extra_old_target_optimization_excluded_from_qualifying_cost_but_preserved=True,seconds=monotonic()-begin)
        write_at(OUT,f'cells/{cell}.json',result);observer.external_phase('complete',counts)
        write_at(OUT,f'timing/{cell}.json',observer.summary());print(dict(cell=cell,recovered=True,source_iterations=mark['iteration']),flush=True)
    finally:sink.close()

if __name__=='__main__':main(sys.argv[1])

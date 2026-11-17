import sys,traceback
from time import monotonic
from unittest.mock import patch
from .common import *
from ..mainline_full_coverage_trial_v1 import supervision
MODULE='r20_6g_tsn.research.mainline_batch_warm_seed_v1'

def bounded(argv,name,seconds,cell=None):
    with patch.object(supervision,'settings',settings):return supervision.bounded(argv,OUT,name,seconds,cell)

def main():
    begin=monotonic();e=None;stage='preflight'
    try:
        if PREP.exists() or OUT.exists():raise FileExistsError('one new full B5 window, no overwrite')
        from .controls import main as controls
        controls();stage='register';m=read(PREP/'delivery_manifest.json');verify(m['bindings'],m['external'])
        assert read(PREP/'decision.json')['passed']
        launch=CONTROL/'launch.ps1'
        e=dict(bindings={**m['bindings'],(PREP/'delivery_manifest.json').relative_to(ROOT).as_posix():sha(PREP/'delivery_manifest.json'),
                         launch.relative_to(ROOT).as_posix():sha(launch)},external=m['external'],cells=CELLS,shared_iterations_per_window=200,
               preflight_hash=sha(PREP/'delivery_manifest.json'),historical_replay_only=True,training_permission=False,automatic_retries=0)
        write_at(OUT,'entry.json',e);completed=[];stage='execute';cell=CELLS[0]
        r=bounded([sys.executable,'-u','-m',MODULE+'.runtime',cell],cell,settings()['cell_seconds'],cell)
        write_at(OUT,f'supervision/{cell}.json',r)
        if r['exit_code'] or r['stop_reason']:raise RuntimeError('WARM_WINDOW_WORKER_EXECUTION_OR_RESOURCE_FAILURE')
        completed.append(cell);write_at(OUT,'execution.json',dict(attempted=CELLS,completed=completed,resource_stopped=[],retries=0))
        stage='review';r=bounded([sys.executable,'-u','-m',MODULE+'.review'],'review',settings()['review_seconds'])
        write_at(OUT,'review_supervision.json',r)
        if r['exit_code'] or r['stop_reason']:raise RuntimeError('WARM_WINDOW_INDEPENDENT_REVIEW_FAILURE')
        row=read(OUT/f'cells/{cell}.json');c=row['counts'];review=read(OUT/'review.json');seed=read(OUT/'seed_review.json')
        stages=[stage for b in row['batches'] for role in b['path_attempted'] for stage in read(OUT/'windows'/cell/f"batch{b['epoch']:02d}/origins"/cell/role/'solver/solver.json')['stages']]
        costs=dict(restoration_iterations=sum(s['iterations'] for s in stages if s['stage']=='restoration'),
                   target_iterations=sum(s['iterations'] for s in stages if s['stage']=='target_progress'))
        assert sum(costs.values())==c['continuous_iterations']
        old=read(BASE/f'artifacts/mainline_batch_window_v1_3/cells/{cell}.json')
        # Verify the two unchanged cold prefix steps rather than splice them.
        for epoch in (0,1):
            a=OUT/'windows'/cell/f'batch{epoch:02d}/origins'/cell/'path01'
            b=BASE/'artifacts/mainline_batch_window_v1_3/windows'/cell/f'batch{epoch:02d}/origins'/cell/'path01'
            from ..mainline_continuous_full18_v1_1.review import arrays
            x=arrays(a/f'proposals/{cell}.npz');y=arrays(b/f'proposals/{cell}.npz');assert np.array_equal(x['stored_parameters'],y['stored_parameters'])
        d=dict(passed=review['passed'] and seed['passed'],status='B5_DETERMINISTIC_WARM_WINDOW_DIAGNOSTIC_CLOSED',
            coverage=1,completed_batches=row['completed_batches'],two_batch_success=row['two_batch_success'],
            counts=c,stage_costs=costs,old_cold_iterations=old['counts']['continuous_iterations'],old_cold_success=old['two_batch_success'],
            new_initial_point_only=True,unchanged_cold_prefix_reexecuted_and_bitwise_verified=True,
            independent_state_comparisons=review['independent_state_comparisons'],warm_seed_checks=len(seed['checks']),
            online_window_reliability_proven=False,original_acceptance_changed=False,training_permission=False,seconds=monotonic()-begin)
        write_at(OUT,'decision.json',d);verify(e['bindings'],e['external']);seal(OUT,e)
        write_at(CONTROL,'pipeline_complete.json',d);print(d,flush=True)
    except BaseException as exc:
        write_at(CONTROL,'pipeline_failure.json',dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),retries=0))
        if e is not None and not (OUT/'delivery_manifest.json').exists():write_at(OUT,'failure.json',dict(stage=stage,error=repr(exc)));seal(OUT,e)
        raise

if __name__=='__main__':main()

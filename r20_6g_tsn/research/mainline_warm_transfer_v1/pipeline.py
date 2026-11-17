import sys,traceback
from time import monotonic
from unittest.mock import patch
from .common import *
from .report import summarize
from ..mainline_full_coverage_trial_v1 import supervision
MODULE='r20_6g_tsn.research.mainline_warm_transfer_v1'

def bounded(argv,name,seconds,cell=None):
    with patch.object(supervision,'settings',settings):return supervision.bounded(argv,OUT,name,seconds,cell)

def main():
    begin=monotonic();e=None;stage='preflight'
    try:
        if PREP.exists() or OUT.exists():raise FileExistsError('one new prospective two-window trial')
        from .controls import main as controls
        controls();stage='register';m=read(PREP/'delivery_manifest.json');verify(m['bindings'],m['external'])
        launch=CONTROL/'launch.ps1'
        e=dict(bindings={**m['bindings'],(PREP/'delivery_manifest.json').relative_to(ROOT).as_posix():sha(PREP/'delivery_manifest.json'),
                         launch.relative_to(ROOT).as_posix():sha(launch)},external=m['external'],cells=CELLS,epochs=list(EPOCHS),
               shared_iterations_per_window=200,preflight_hash=sha(PREP/'delivery_manifest.json'),
               historical_replay_only=True,training_permission=False,automatic_retries=0)
        write_at(OUT,'entry.json',e);completed=[];attempted=[];resource=[];stage='execute'
        for cell in CELLS:
            attempted.append(cell);r=bounded([sys.executable,'-u','-m',MODULE+'.runtime',cell],cell,settings()['cell_seconds'],cell)
            write_at(OUT,f'supervision/{cell}.json',r)
            if r['exit_code'] or r['stop_reason']:
                if r['stop_reason'] in {'HARD_SOLVER_TIME_LIMIT','HARD_PHASE_TIME_LIMIT','WORKING_SET_LIMIT','OUTPUT_LIMIT','PARAMETER_EVALUATION_CAP','JACOBIAN_EVALUATION_CAP'}:resource.append(cell);continue
                raise RuntimeError('TRANSFER_WORKER_INTEGRITY_OR_EXECUTION_FAILURE')
            completed.append(cell);print(dict(cell=cell,completed=len(completed)),flush=True)
        write_at(OUT,'execution.json',dict(attempted=attempted,completed=completed,resource_stopped=resource,retries=0))
        stage='review';r=bounded([sys.executable,'-u','-m',MODULE+'.review'],'review',settings()['review_seconds'])
        write_at(OUT,'review_supervision.json',r)
        if r['exit_code'] or r['stop_reason']:raise RuntimeError('TRANSFER_INDEPENDENT_REVIEW_FAILURE')
        rows=[]
        for cell in completed:
            result=read(OUT/f'cells/{cell}.json')
            st=[s for b in result['batches'] for role in b['path_attempted'] for s in read(OUT/'windows'/cell/f"batch{b['epoch']:02d}/origins"/cell/role/'solver/solver.json')['stages']]
            rows.append(summarize(result,st,len(EPOCHS)))
        review=read(OUT/'review.json');seed=read(OUT/'seed_review.json')
        d=dict(passed=review['passed'] and seed['passed'],status='THREE_BATCH_WARM_TRANSFER_DIAGNOSTIC_CLOSED',
            attempted_windows=len(attempted),completed_windows=len(completed),window_successes=sum(r['window_success'] for r in rows),
            completed_batches=sum(r['completed_batches'] for r in rows),registered_batches=len(CELLS)*len(EPOCHS),resource_stopped=resource,
            rows=rows,independent_state_comparisons=review['independent_state_comparisons'],warm_seed_checks=len(seed['checks']),
            G8_original=False,G8_claims_closure=True,online_reliability_proven=False,training_permission=False,seconds=monotonic()-begin)
        write_at(OUT,'decision.json',d);verify(e['bindings'],e['external']);seal(OUT,e)
        write_at(CONTROL,'pipeline_complete.json',d);print(d,flush=True)
    except BaseException as exc:
        write_at(CONTROL,'pipeline_failure.json',dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),retries=0))
        if e is not None and not (OUT/'delivery_manifest.json').exists():write_at(OUT,'failure.json',dict(stage=stage,error=repr(exc)));seal(OUT,e)
        raise

if __name__=='__main__':main()

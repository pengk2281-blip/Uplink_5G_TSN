import argparse
import sys
from time import monotonic
from .common import *
from .supervision import bounded
MODULE='r20_6g_tsn.research.mainline_full_coverage_trial_v1.runtime'
TIMEOUTS=('HARD_SOLVER_TIME_LIMIT','HARD_PHASE_TIME_LIMIT')
LIMITS=('PARAMETER_EVALUATION_CAP','JACOBIAN_EVALUATION_CAP')

def continuation_check(result,c):
    if not result.get('owned_process_exited') or result.get('journal') is None:return False
    if result['sampled_peak_working_set_bytes']>c['worker_memory_bytes']:return False
    if result['output_size_after_cleanup']>c['output_bytes']:return False
    if result['stop_reason'] in LIMITS and not result.get('worker_limit_marker_verified'):return False
    return True

def registered_loop(out,c,begin,supervise=bounded,clock=monotonic,integrity=lambda:None,writer=write_at):
    complete=[];attempted=[];timed_out=[];limit_exhausted=[];stop=None
    for cell in cells():
        integrity();remaining=c['execution_seconds_including_preparation']-(clock()-begin)
        if remaining<=0:stop='TOTAL_EXECUTION_TIME_LIMIT';break
        attempted.append(cell)
        result=supervise([sys.executable,'-m',MODULE,cell],out,cell,min(c['cell_seconds'],remaining),cell)
        integrity();writer(out,'supervision/'+cell+'.json',result)
        if clock()-begin>=c['execution_seconds_including_preparation']:stop='TOTAL_EXECUTION_TIME_LIMIT';break
        reason=result['stop_reason']
        if reason in TIMEOUTS+LIMITS and continuation_check(result,c):
            (timed_out if reason in TIMEOUTS else limit_exhausted).append(cell)
            writer(out,'continuation/'+cell+'.json',dict(owned_pid=result['owned_pid'],process_exited=True,
                sources_verified=True,resource_caps_intact=True,next_cell_uses_fresh_process=True,
                timeout_not_a_candidate_pass=True,local_stop_reason=reason,post_stop_live_memory='UNKNOWN'))
            print(dict(cell=cell,isolated_timeout=reason,continue_after_verified_cleanup=True),flush=True)
            continue
        if result['exit_code'] or reason:stop=reason or 'WORKER_ERROR';break
        if not continuation_check(result,c):stop='CLEANUP_OR_JOURNAL_NOT_VERIFIED';break
        complete.append(cell)
        print(dict(cell=cell,normal_return=True,completed=len(complete),attempted=len(attempted)),flush=True)
    return dict(completed=complete,attempted=attempted,timed_out=timed_out,limit_exhausted=limit_exhausted,expected_cells=cells(),
        complete=len(complete)==18,all_cells_attempted=len(attempted)==18,stop_reason=stop,
        seconds=clock()-begin,attempts=1,retries=0,training_permission=False)

def execute(authorization):
    if not isinstance(authorization,str) or not authorization.strip():raise PermissionError('direct authorization required')
    configuration()
    if RUN.exists():raise FileExistsError('one new trial; no overwrite/resume/retry')
    begin=monotonic();m=read(PREP/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(PREP/'decision.json')['status']==ENTRANCE
    bindings={**m['bindings'],(PREP/'delivery_manifest.json').relative_to(ROOT).as_posix():sha(PREP/'delivery_manifest.json')}
    e=dict(bindings=bindings,external=m['external'],direct_user_authorization=authorization,scientific_settings=settings(),
        marshal_preflight_hash=sha(ADAPTER/'delivery_manifest.json'),entrance_preflight_hash=sha(PREP/'delivery_manifest.json'),
        separate_attempt=True,old_attempt_resumed=False,training_permission=False,coverage_requires='18 distinct registered cells attempted')
    write_at(RUN,'entry.json',e)
    result=registered_loop(RUN,settings(),begin,integrity=lambda:verify(bindings,m['external']))
    verify(bindings,m['external']);write_at(RUN,'execution.json',result)
    print(dict(completed=len(result['completed']),attempted=len(result['attempted']),timeouts=len(result['timed_out']),stop=result['stop_reason']),flush=True)

def review():
    assert (RUN/'execution.json').exists() and not (RUN/'review_supervision.json').exists()
    result=bounded([sys.executable,'-m',MODULE,'review'],RUN,'review',settings()['review_seconds'])
    write_at(RUN,'review_supervision.json',result)
    if result['exit_code'] or result['stop_reason']:raise RuntimeError('bounded independent review stopped')
    print(dict(review_completed=True),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','checks','execute','review','finalize']);p.add_argument('--authorization');a=p.parse_args()
    if a.mode=='prepare':freeze();print(dict(prepared=True,research_executed=False),flush=True)
    elif a.mode=='checks':
        from .checks import main
        try:main()
        except BaseException as e:write_at(PREP,'failure.json',dict(error=repr(e),no_retry=True));raise
    elif a.mode=='execute':execute(a.authorization)
    elif a.mode=='review':review()
    else:
        from .finalize import main
        main()

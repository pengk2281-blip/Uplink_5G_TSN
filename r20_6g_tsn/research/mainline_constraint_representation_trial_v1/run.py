import argparse
import sys
from time import monotonic
from .common import *
from ..mainline_behavior_repair_append_log_v1.supervision import bounded

MODULE='r20_6g_tsn.research.mainline_constraint_representation_trial_v1.runtime'


def require_authorization(text):
    if not isinstance(text,str) or not text.strip():raise PermissionError('direct user instruction required')


def registered_loop(out,c,begin,supervise=bounded,clock=monotonic):
    complete=[];stop=None
    for cell in cells():
        remaining=c['execution_seconds_including_preparation']-(clock()-begin)
        if remaining<=0:stop='TOTAL_EXECUTION_TIME_LIMIT';break
        result=supervise([sys.executable,'-m',MODULE,cell],out,cell,min(c['cell_seconds'],remaining),cell)
        write_at(out,'supervision/'+cell+'.json',result)
        if result['exit_code'] or result['stop_reason']:
            stop=result['stop_reason'] or 'WORKER_ERROR';break
        complete.append(cell)
    if clock()-begin>=c['execution_seconds_including_preparation']:stop='TOTAL_EXECUTION_TIME_LIMIT'
    return dict(completed=complete,expected_cells=cells(),complete=len(complete)==len(cells()),stop_reason=stop,
                seconds=clock()-begin,attempts=1,retries=0,training_permission=False)


def execute(user_authorization):
    require_authorization(user_authorization)
    if RUN.exists():raise FileExistsError('one separately registered trial; no resume/overwrite/retry')
    begin=monotonic();pre=read(PREP/'delivery_manifest.json');verify(pre['bindings'],pre['external'])
    assert read(PREP/'decision.json')['status']=='REPRESENTATION_TRIAL_ENTRANCE_PREFLIGHT_PASSED'
    assert read(ADAPTER/'decision.json')['status']=='REPRESENTATION_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_EXECUTED'
    hashes={p.relative_to(ROOT).as_posix():sha(p) for p in (PREP/'delivery_manifest.json',ADAPTER/'delivery_manifest.json')}
    bindings={**pre['bindings'],**hashes};c=settings()
    write_at(RUN,'entry.json',dict(bindings=bindings,external=pre['external'],direct_user_authorization=user_authorization,
        frozen_preflight_hash=sha(ADAPTER/'delivery_manifest.json'),entrance_preflight_hash=sha(PREP/'delivery_manifest.json'),
        scientific_settings=c,separate_attempt=True,old_attempt_resumed=False,training_permission=False))
    result=registered_loop(RUN,c,begin)
    verify(bindings,pre['external']);write_at(RUN,'execution.json',result)
    print(dict(completed=len(result['completed']),stop_reason=result['stop_reason']),flush=True)


def review():
    assert (RUN/'execution.json').exists() and not (RUN/'review_supervision.json').exists()
    result=bounded([sys.executable,'-m',MODULE,'review'],RUN,'review',settings()['review_seconds'])
    write_at(RUN,'review_supervision.json',result)
    if result['exit_code'] or result['stop_reason']:raise RuntimeError('independent bounded review stopped')
    print(dict(review_completed=True),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['execute','review']);p.add_argument('--user-authorization');a=p.parse_args()
    if a.mode=='execute':execute(a.user_authorization)
    else:review()

import argparse
import sys
from time import monotonic
from .common import *
from ..mainline_behavior_repair_append_log_v1.supervision import bounded

MODULE='r20_6g_tsn.research.mainline_behavior_repair_append_trial_v1.runtime'


def require_authorization(text):
    if not isinstance(text,str) or not text.strip():
        raise PermissionError('record direct user instruction; preflight provides no execution authorization')


def registered_loop(out,c,begin,supervise=bounded,clock=monotonic):
    completed=[];stop=None
    for cell in cells():
        remaining=c['execution_seconds_including_preparation']-(clock()-begin)
        if remaining<=0:stop='TOTAL_EXECUTION_TIME_LIMIT';break
        result=supervise([sys.executable,'-m',MODULE,cell],out,cell,min(c['cell_seconds'],remaining),cell)
        write_at(out,'supervision/'+cell+'.json',result)
        if result['exit_code'] or result['stop_reason']:
            stop=result['stop_reason'] or 'WORKER_ERROR';break
        completed.append(cell)
    if clock()-begin>=c['execution_seconds_including_preparation']:stop='TOTAL_EXECUTION_TIME_LIMIT'
    return dict(completed=completed,expected_cells=cells(),complete=len(completed)==len(cells()),
        stop_reason=stop,seconds=clock()-begin,attempts=1,retries=0,training_permission=False)


def execute(user_authorization):
    require_authorization(user_authorization)
    if RUN.exists():raise FileExistsError('one independent attempt; no resume, retry or overwrite')
    begin=monotonic();design=read(DESIGN/'delivery_manifest.json');verify(design['bindings'],design['external'])
    decision=read(DESIGN/'decision.json')
    assert decision['status']=='APPEND_TRIAL_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_EXECUTED'
    c=settings();design_hash=sha(DESIGN/'delivery_manifest.json')
    bindings={**design['bindings'],(DESIGN/'delivery_manifest.json').relative_to(ROOT).as_posix():design_hash}
    write_at(RUN,'entry.json',dict(bindings=bindings,external=design['external'],
        direct_user_authorization=user_authorization,frozen_design_hash=design_hash,scientific_settings=c,
        separate_attempt=True,old_attempt_resumed=False,training_permission=False))
    execution=registered_loop(RUN,c,begin)
    verify(bindings,design['external']);write_at(RUN,'execution.json',execution)
    print(dict(completed=len(execution['completed']),stop_reason=execution['stop_reason']),flush=True)


def review():
    assert (RUN/'execution.json').exists() and not (RUN/'review_supervision.json').exists()
    result=bounded([sys.executable,'-m',MODULE,'review'],RUN,'review',settings()['review_seconds'])
    write_at(RUN,'review_supervision.json',result)
    if result['exit_code'] or result['stop_reason']:raise RuntimeError('bounded independent review stopped')
    print(dict(review_closed=True),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','execute','review']);p.add_argument('--user-authorization')
    a=p.parse_args()
    if a.mode=='preflight':
        from .checks import checked_main
        checked_main()
    elif a.mode=='execute':execute(a.user_authorization)
    else:review()

import argparse
import sys
from time import monotonic
from unittest.mock import patch
from .common import *
from ..mainline_constraint_representation_trial_v1 import run as prior
from ..mainline_behavior_repair_append_log_v1.supervision import bounded
MODULE='r20_6g_tsn.research.mainline_signed_cache_marshal_trial_v1.runtime'

def execute(authorization):
    prior.require_authorization(authorization);configuration()
    if RUN.exists():raise FileExistsError('one original-budget trial; no resume/overwrite/retry')
    begin=monotonic();m=read(PREP/'delivery_manifest.json');verify(m['bindings'],m['external'])
    if read(PREP/'decision.json')['status']!=ENTRANCE:raise PermissionError('entrance not passed')
    bindings={**m['bindings'],(PREP/'delivery_manifest.json').relative_to(ROOT).as_posix():sha(PREP/'delivery_manifest.json')}
    e=dict(bindings=bindings,external=m['external'],direct_user_authorization=authorization,scientific_settings=settings(),
        marshal_preflight_hash=sha(ADAPTER/'delivery_manifest.json'),entrance_preflight_hash=sha(PREP/'delivery_manifest.json'),
        separate_attempt=True,old_attempt_resumed=False,training_permission=False)
    write_at(RUN,'entry.json',e)
    with patch.object(prior,'MODULE',MODULE):result=prior.registered_loop(RUN,settings(),begin)
    verify(bindings,m['external']);write_at(RUN,'execution.json',result)
    print(dict(completed=len(result['completed']),stop_reason=result['stop_reason'],seconds=result['seconds']),flush=True)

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

import argparse
import sys
from time import monotonic
from unittest.mock import patch
from .common import *
from ..mainline_constraint_representation_trial_v1 import run as prior
from ..mainline_behavior_repair_append_log_v1.supervision import bounded
MODULE='r20_6g_tsn.research.mainline_native_guidance_adapter_v1.runtime'

def execute(authorization):
    prior.require_authorization(authorization)
    if RUN.exists():raise FileExistsError('one independent attempt; no resume/overwrite/retry')
    begin=monotonic();p=read(PREP/'delivery_manifest.json');verify(p['bindings'],p['external'])
    if read(PREP/'decision.json')['status']!='NATIVE_GUIDANCE_ADAPTER_PREFLIGHT_PASSED':raise PermissionError('preflight not passed')
    bindings={**p['bindings'],(PREP/'delivery_manifest.json').relative_to(ROOT).as_posix():sha(PREP/'delivery_manifest.json')}
    value=dict(bindings=bindings,external=p['external'],direct_user_authorization=authorization,scientific_settings=settings(),
        native_preflight_hash=sha(PREP/'delivery_manifest.json'),separate_attempt=True,old_attempt_resumed=False,training_permission=False)
    write_at(RUN,'entry.json',value)
    with patch.object(prior,'MODULE',MODULE):result=prior.registered_loop(RUN,settings(),begin)
    verify(bindings,p['external']);write_at(RUN,'execution.json',result)
    print(dict(completed=len(result['completed']),stop_reason=result['stop_reason']),flush=True)

def review():
    assert (RUN/'execution.json').exists() and not (RUN/'review_supervision.json').exists()
    result=bounded([sys.executable,'-m',MODULE,'review'],RUN,'review',settings()['review_seconds'])
    write_at(RUN,'review_supervision.json',result)
    if result['exit_code'] or result['stop_reason']:raise RuntimeError('bounded independent review stopped')
    print(dict(review_completed=True),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['execute','review']);p.add_argument('--authorization');a=p.parse_args()
    if a.mode=='execute':execute(a.authorization)
    else:review()

import sys
from time import monotonic
from unittest.mock import patch
from .common import *
from ..mainline_full_coverage_trial_v1 import run as inherited
from ..mainline_full_coverage_trial_v1.supervision import bounded

MODULE='r20_6g_tsn.research.mainline_norm_reserve_trial_v1.runtime'


def execute():
    begin=monotonic();e=freeze()
    from .entrance import main as entrance
    try:
        from .counter_checks import main as counter_checks
        counter_checks(e)
        entrance(e)
        from .norm_checks import main as norm_checks
        norm_checks(e)
    except BaseException as error:
        write_at(RUN,'entrance_failure.json',dict(error=repr(error),research_executed=False))
        seal(RUN,e);raise
    with patch.object(inherited,'MODULE',MODULE):
        result=inherited.registered_loop(RUN,settings(),begin,integrity=lambda:verify(e['bindings'],e['external']))
    verify(e['bindings'],e['external']);write_at(RUN,'execution.json',result)
    print(dict(attempted=len(result['attempted']),completed=len(result['completed']),stop=result['stop_reason']),flush=True)


def review():
    e=entry();assert (RUN/'execution.json').exists() and not (RUN/'review_supervision.json').exists()
    result=bounded([sys.executable,'-m',MODULE,'review'],RUN,'review',settings()['review_seconds'])
    write_at(RUN,'review_supervision.json',result)
    if result['exit_code'] or result['stop_reason']:raise RuntimeError('joint independent review stopped')


if __name__=='__main__':
    if sys.argv[1]=='execute':execute()
    elif sys.argv[1]=='review':review()
    else:
        from .finalize import main
        main()

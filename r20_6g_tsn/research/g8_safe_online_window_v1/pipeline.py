import sys
from unittest.mock import patch
from .common import *
from ..mainline_full_coverage_trial_v1 import supervision

def main():
    entry=freeze()
    try:
        with patch.object(supervision,'settings',settings):
            result=supervision.bounded([sys.executable,'-u','-m',MODULE+'.runtime'],OUT,CELL,7500,CELL)
        write_at(OUT,'supervision.json',result)
        if result['exit_code'] or result['stop_reason']:write_at(OUT,'decision.json',dict(passed=False,status='WORKER_STOPPED',supervision=result,G8_original=False))
        else:write_at(OUT,'decision.json',dict(passed=True,status='NEW_ONLINE_WINDOW_EXECUTED_PENDING_INDEPENDENT_REVIEW',result=read(OUT/'result.json'),G8_original=False))
        verify(entry['bindings'],entry['external'])
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,entry)

if __name__=='__main__':main()

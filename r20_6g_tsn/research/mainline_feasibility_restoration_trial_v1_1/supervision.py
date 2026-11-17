"""Reuse owned-PID watchdog with this registration's settings."""
from unittest.mock import patch
from .common import settings
from .common import read
from ..mainline_full_coverage_trial_v1 import supervision as parent


validate_limit=parent.validate_limit


def bounded(*a,**k):
    with patch.object(parent,'settings',settings):result=parent.bounded(*a,**k)
    if len(a)>=5 and a[4] and result['exit_code'] and result['stop_reason'] is None:
        marker=a[1]/'composite_limits'/f'{a[4]}.json'
        if marker.exists():
            m=read(marker);c=result['journal']['last_state']['counts']
            assert m['reason']=='COMPOSITE_OBJECTIVE_EVALUATION_CAP' and m['maximum']==1000
            assert m['counts']==c and c['restoration_objective_calls']+c['distance_objective_calls']==1000
            result['stop_reason']=m['reason'];result['worker_limit_marker_verified']=True
    return result

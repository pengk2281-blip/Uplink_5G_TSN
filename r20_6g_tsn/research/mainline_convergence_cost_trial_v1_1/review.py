"""All original final gates plus independent target/mapping verification."""
from time import monotonic
from unittest.mock import patch
from .common import *
from . import base_review
from . import selection_review
from ..mainline_full_coverage_trial_v1 import review as full
from . import budget_review
from ..mainline_full_coverage_trial_v1 import diagnostic_review


def main():
    begin=monotonic();end=begin+settings()['review_seconds'];e=entry()
    base_review.main()
    meta,_=base_review.original.load_metadata();selection_review.main(meta,end)
    with patch.object(full,'RUN',RUN):
        for file,fn in [('guard_review',full.guard_review),('marshal_review',full.marshal_review),
                        ('exp_review',full.exp_review),('cache_review',full.cache_review)]:
            rows=fn(end);write_at(RUN,file+'.json',dict(passed=True,cells=rows,new_solver_calls=0,
                                                       inherited_immutable_checks=True))
    with patch.object(budget_review,'RUN',RUN):budget_review.review_budget(end)
    with patch.object(diagnostic_review,'RUN',RUN),patch.object(diagnostic_review,'settings',settings):diagnostic_review.review_diagnostics(end)
    from .norm_review import main as norm_review
    norm_review(end)
    verify(e['bindings'],e['external']);deadline(end)
    print(dict(joint_independent_review_passed=True),flush=True)

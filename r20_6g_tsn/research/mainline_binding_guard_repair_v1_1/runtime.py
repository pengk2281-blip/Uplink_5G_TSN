import sys
from unittest.mock import patch
from .common import *
from . import bridge
from ..mainline_constraint_representation_trial_v1 import runtime as prior
from ..mainline_behavior_repair_trial_v1 import worker


def entry():
    value=read(RUN/'entry.json');verify(value['bindings'],value['external'])
    if not value.get('direct_user_authorization','').strip():raise PermissionError('direct instruction required')
    if value['scientific_settings']!=settings():raise ValueError('scientific settings changed')
    if value['binding_preflight_hash']!=sha(PREP/'delivery_manifest.json'):raise ValueError('preflight changed')
    assert read(PREP/'decision.json')['status']=='BINDING_GUARD_PREFLIGHT_PASSED'
    return value


def cell_main(cell):
    if cell not in cells():raise ValueError('outside registered order')
    value=entry()
    with bridge.worker_context(RUN,cell,value):worker.main(cell)
    verify(value['bindings'],value['external'])


def review_main():
    value=entry()
    with patch.object(prior,'RUN',RUN),patch.object(prior,'entry',entry):prior.review_main()
    execution=read(RUN/'execution.json');rows=[]
    for path in sorted((RUN/'representation').glob('*.json')):
        p=read(path);cell=path.stem;b=p['binding']
        assert b['binding_algorithm']=='full-binary-tree-sha256-v1.1/marshal2' and b['derived_static_buffers_bound']
        assert len(b['legacy_source_basis'])==len(b['source_basis'])==64
        complete=cell in execution['completed']
        if complete:
            r=read(RUN/'binding'/f'{cell}.json')
            assert r['normal_return'] and r['legacy_source_basis']==b['legacy_source_basis'] and r['source_basis']==b['source_basis']
            assert r['checks']['legacy']>=4 and r['checks']['binary']>0 and r['no_fingerprint_result_cache']
            if read(RUN/'cells'/f'{cell}.json')['finite'] is not None:assert r['checks']['legacy']>=5
        rows.append(dict(cell=cell,completed=complete,binary_algorithm_bound=True,original_legacy_basis_bound=True,
                         lifecycle_complete=complete,not_a_finite_candidate_certificate=True))
    verify(value['bindings'],value['external'])
    write_at(RUN,'binding_review.json',dict(passed=True,cells=rows,new_solver_calls=0,
             binding_lifecycle_unknown_for_hard_terminated_worker=True))


if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='review':review_main()
    else:cell_main(sys.argv[1])

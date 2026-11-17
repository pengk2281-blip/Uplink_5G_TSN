from pathlib import Path
from ..mainline_joint_correction_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,deadline,settings,PROXY
from ..mainline_full_coverage_trial_v1.common import cells

RUN=BASE/'artifacts/mainline_norm_reserve_trial_v1'
PARENT=BASE/'artifacts/mainline_joint_correction_trial_v1_1'
PREP=BASE/'artifacts/mainline_joint_correction_adapter_v1'
PLAN=BASE/'configs/mainline_norm_reserve_trial_v1.json'
PROTO=BASE/'docs/MAINLINE_NORM_RESERVE_TRIAL_V1_PROTOCOL.md'
SCIENTIFIC=BASE/'configs/mainline_full_coverage_scientific_v1.json'


def configuration():
    c=read(PLAN);s=settings()
    for k in ('solver_seconds','cell_seconds','maxiter','max_parameter_evaluations','max_jacobian_evaluations',
              'execution_seconds_including_preparation','review_seconds','worker_memory_bytes','output_bytes'):
        assert c[k]==s[k],k
    assert c['expected_cells']==len(cells())==18 and c['selection_derivative_passes']==1
    assert c['scientific_attempts']==1 and c['automatic_retries']==0
    return c


def entry():
    from ..mainline_joint_correction_adapter_v1.bridge import admission
    e=read(RUN/'entry.json');configuration();
    from unittest.mock import patch
    from ..mainline_joint_correction_adapter_v1 import bridge
    with patch.object(bridge,'RUN',RUN):admission(RUN,cells()[0],e,False)
    return e


def freeze():
    if RUN.exists():raise FileExistsError('one new joint trial; no overwrite/resume/retry')
    c=configuration();p=PARENT/'delivery_manifest.json';m=read(p);verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['status']=='JOINT_CORRECTION_TRIAL_CLOSED'
    assert read(PREP/'decision.json')['status']=='JOINT_CORRECTION_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_EXECUTED'
    dev=BASE/'artifacts/mainline_norm_reserve_development_checks_v1/delivery_manifest.json'
    dm=read(dev);verify(dm['bindings'],dm['external'])
    assert read(dev.parent/'norm_checks.json')['passed']
    files=[PLAN,PROTO,p,dev,*sorted(Path(__file__).parent.glob('*.py'))]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
           direct_user_authorization=c['authorization'],scientific_settings=settings(),joint_preflight_hash=sha(PREP/'delivery_manifest.json'),
           separate_attempt=True,old_attempt_resumed=False,training_permission=False,
           coverage_requires='18 distinct original boundaries attempted once')
    write_at(RUN,'entry.json',e);return e

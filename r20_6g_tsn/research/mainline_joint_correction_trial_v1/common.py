from pathlib import Path
from ..mainline_joint_correction_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,deadline,settings,PROXY
from ..mainline_full_coverage_trial_v1.common import cells

RUN=BASE/'artifacts/mainline_joint_correction_trial_v1'
PREP=BASE/'artifacts/mainline_joint_correction_adapter_v1'
PLAN=BASE/'configs/mainline_joint_correction_trial_v1.json'
PROTO=BASE/'docs/MAINLINE_JOINT_CORRECTION_TRIAL_V1_PROTOCOL.md'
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
    e=read(RUN/'entry.json');configuration();admission(RUN,cells()[0],e,False);return e


def freeze():
    if RUN.exists():raise FileExistsError('one new joint trial; no overwrite/resume/retry')
    c=configuration();p=PREP/'delivery_manifest.json';m=read(p);verify(m['bindings'],m['external'])
    assert read(PREP/'decision.json')['status']=='JOINT_CORRECTION_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_EXECUTED'
    files=[PLAN,PROTO,p,*sorted(Path(__file__).parent.glob('*.py'))]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
           direct_user_authorization=c['authorization'],scientific_settings=settings(),joint_preflight_hash=sha(p),
           separate_attempt=True,old_attempt_resumed=False,training_permission=False,
           coverage_requires='18 distinct original boundaries attempted once')
    write_at(RUN,'entry.json',e);return e

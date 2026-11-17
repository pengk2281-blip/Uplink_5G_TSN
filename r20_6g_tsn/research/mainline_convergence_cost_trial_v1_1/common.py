from pathlib import Path
from ..mainline_joint_correction_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,deadline,PROXY
from ..mainline_full_coverage_trial_v1.common import cells

RUN=BASE/'artifacts/mainline_convergence_cost_trial_v1_1'
PARENT=BASE/'artifacts/mainline_convergence_cost_trial_v1'
PREP=OUT=BASE/'artifacts/mainline_joint_correction_adapter_v1'
PLAN=BASE/'configs/mainline_convergence_cost_trial_v1_1.json'
SCIENTIFIC=BASE/'configs/mainline_convergence_cost_scientific_v1.json'
PROTO=BASE/'docs/MAINLINE_CONVERGENCE_COST_TRIAL_V1_1_PROTOCOL.md'
RESOURCE_KEYS={'maxiter','max_parameter_evaluations','max_jacobian_evaluations','solver_seconds','cell_seconds',
    'execution_seconds_including_preparation','review_seconds','worker_memory_bytes','output_bytes'}


def settings():return read(SCIENTIFIC)


def configuration():
    c=read(PLAN);s=settings();old=read(BASE/'configs/mainline_full_coverage_scientific_v1.json')
    assert {k for k in set(s)|set(old) if s.get(k)!=old.get(k)}==RESOURCE_KEYS
    for k in RESOURCE_KEYS:assert c[k]==s[k],k
    assert (s['maxiter'],s['max_parameter_evaluations'],s['max_jacobian_evaluations'])==(100,1000,1000)
    assert (s['solver_seconds'],s['cell_seconds'])==(7200,7500)
    assert c['expected_cells']==len(cells())==18 and c['scientific_attempts']==1 and c['automatic_retries']==0
    assert s['ftol']==old['ftol']==1e-9 and c['no_automatic_budget_escalation']
    return c


def entry():
    from .bridge import admission
    configuration();e=read(RUN/'entry.json');admission(RUN,cells()[0],e,False);return e


def freeze():
    if RUN.exists():raise FileExistsError('one separate full coverage cost trial; no overwrite/resume')
    c=configuration();p=PARENT/'delivery_manifest.json';m=read(p);verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['status']=='CONVERGENCE_COST_ORCHESTRATION_INTERRUPTION_CLOSED'
    dev=BASE/'artifacts/mainline_convergence_cost_development_controls_v1/delivery_manifest.json'
    dm=read(dev);verify(dm['bindings'],dm['external'])
    assert read(dev.parent/'budget_checks.json')['passed']
    launch=BASE/'artifacts/mainline_convergence_cost_control_v1_1/launch.ps1'
    files=[PLAN,SCIENTIFIC,PROTO,p,dev,launch,*sorted(Path(__file__).parent.glob('*.py'))]
    e=dict(bindings={**m['bindings'],**{f.relative_to(ROOT).as_posix():sha(f) for f in files}},external=m['external'],
        stage='HIGH_BUDGET_CONVERGENCE_COST_TRIAL',orchestration_mode='detached parent with output files',direct_user_authorization=c['authorization'],
        scientific_settings=settings(),joint_preflight_hash=sha(PREP/'delivery_manifest.json'),
        separate_attempt=True,old_attempt_resumed=False,training_permission=False,
        coverage_requires='18 original boundaries attempted once; bounded failure never called complete convergence cost')
    write_at(RUN,'entry.json',e);return e

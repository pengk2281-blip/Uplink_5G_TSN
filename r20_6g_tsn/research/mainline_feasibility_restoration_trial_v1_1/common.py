from pathlib import Path
from ..mainline_convergence_cost_trial_v1_1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal,deadline,cells

RUN=BASE/'artifacts/mainline_feasibility_restoration_trial_v1_1'
PARENT=BASE/'artifacts/mainline_budget_calibration_review_v1'
PREP=BASE/'artifacts/mainline_feasibility_restoration_controls_v1_1'
OUT=BASE/'artifacts/mainline_joint_correction_adapter_v1'
PROTO=BASE/'docs/MAINLINE_FEASIBILITY_RESTORATION_TRIAL_V1_1_PROTOCOL.md'
SCIENTIFIC=BASE/'configs/mainline_feasibility_restoration_scientific_v1_1.json'

def settings():return read(SCIENTIFIC)
REPRESENTATIVES=['B4_seed19_cp0','B4_seed7_cp3']
PROXY='r20_6g_tsn/research/mainline_behavior_repair_trial_v1/constructor.py'


def configuration():
    cfg=settings()
    assert (cfg['maxiter'],cfg['max_parameter_evaluations'],cfg['max_jacobian_evaluations'])==(200,1000,1000)
    assert cfg['ftol']==1e-9 and cfg['worker_memory_bytes']==3221225472
    return dict(**cfg,representatives=REPRESENTATIVES)


def freeze_preflight():
    if PREP.exists() or RUN.exists():raise FileExistsError('one additive representative registration')
    manifest=BASE/'artifacts/mainline_feasibility_restoration_controls_v1/delivery_manifest.json';m=read(manifest);verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['status']=='EXACT_ARCHIVED_NORM_BUDGET_REVIEW_CLOSED'
    files=[PROTO,SCIENTIFIC,manifest,*sorted(Path(__file__).parent.glob('*.py'))]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        stage='RESTORATION_PREFLIGHT_ONLY',scientific_settings=settings(),research_executed=False)
    write_at(PREP,'entry.json',e);return e


def freeze():
    if RUN.exists():raise FileExistsError('no overwrite or resume')
    manifest=PREP/'delivery_manifest.json';m=read(manifest);verify(m['bindings'],m['external'])
    assert read(PREP/'decision.json')['status']=='RESTORATION_PREFLIGHT_PASSED'
    e=dict(bindings={**m['bindings'],manifest.relative_to(ROOT).as_posix():sha(manifest)},external=m['external'],
        stage='FEASIBILITY_RESTORATION_REPRESENTATIVE_TRIAL',scientific_settings=settings(),
        direct_user_authorization='用户：按你的建议来执行；可行性恢复与预定代表点验证',
        joint_preflight_hash=sha(OUT/'delivery_manifest.json'),restoration_preflight_hash=sha(manifest),
        representatives=REPRESENTATIVES,training_permission=False,automatic_retries=0,
        numerical_stages_per_constructor_at_most=2,shared_iteration_cap=200)
    write_at(RUN,'entry.json',e);return e


def entry():
    e=read(RUN/'entry.json');verify(e['bindings'],e['external'])
    assert e['representatives']==REPRESENTATIVES and e['scientific_settings']==settings()
    return e

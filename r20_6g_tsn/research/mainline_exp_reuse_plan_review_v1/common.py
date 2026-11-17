from pathlib import Path
from time import monotonic
from ..mainline_zero_guard_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,seal,settings
RUN=BASE/'artifacts/mainline_exp_reuse_trial_v1_1'
OUT=BASE/'artifacts/mainline_exp_reuse_plan_review_v1'
PLAN=BASE/'configs/mainline_exp_reuse_plan_review_v1.json'
PROTO=BASE/'docs/MAINLINE_EXP_REUSE_PLAN_REVIEW_V1_PROTOCOL.md'

def freeze():
    if OUT.exists():raise FileExistsError('one new forensic review, no old review retry')
    e=read(RUN/'entry.json');verify(e['bindings'],e['external'])
    failed=read(RUN/'review_supervision.json');assert failed['exit_code']==1 and failed['stop_reason'] is None
    prior=read(RUN/'review.json');assert prior['passed'] and prior['complete_numeric_cells']==2 and prior['new_solver_calls']==0
    assert not (RUN/'decision.json').exists() and not (RUN/'signed_review.json').exists()
    c=read(PLAN);remaining=settings()['review_seconds']-failed['seconds']
    if c['review_seconds']>remaining:raise ValueError('original aggregate review budget exceeded')
    files=[PLAN,PROTO,*sorted(Path(__file__).parent.glob('*.py')),*sorted(p for p in RUN.rglob('*') if p.is_file())]
    own=dict(bindings={**e['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=e['external'],
        stage='READ_ONLY_FORENSIC_TYPED_PLAN_REVIEW',original_trial_unchanged=True,
        old_review_unchanged=True,original_review_seconds=failed['seconds'],remaining_review_seconds=remaining,
        scientific_attempts=1,new_solver_calls=0,new_parameter_points=0,training_permission=False,
        authorization='2026-10-11 用户：继续推进打通整体可靠纠错的工作')
    write_at(OUT,'entry.json',own);return own

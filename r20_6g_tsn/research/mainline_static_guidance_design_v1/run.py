import sys
import time
from datetime import datetime,timezone
from .common import *


def main():
    if '--verify' in sys.argv:
        bindings();m=read(OUT/'evidence_manifest.json')
        assert not [p for p,h in m['files'].items() if sha(REPO/p)!=h]
        assert read(OUT/'completion.json')['sealed'] and read(OUT/'review.json')['passed']
        print(dict(read_only=True,mismatches=0,design_complete=True,static_candidate_executed=False,training_permission=False,original_G8=False));return
    assert not OUT.exists(),'Single design run; do not overwrite or restart.'
    e=read(PARENT/'entry.json');m=read(PARENT/'evidence_manifest.json')
    bound={**e['bindings'],**m['files']};ext=dict(e['external'])
    own=list(Path(__file__).parent.glob('*.py'))+[CONFIG,PROTOCOL,
        ROOT/'docs/MAINLINE_AFTER_SAMPLE_GUIDANCE_NEXT_STEP_20261008.md',
        ROOT/'docs/STAGE8_FINAL_RL_METHOD_FREEZE.md',
        ROOT/'research/stage8c4n/runtime.py',
        ROOT/'artifacts/mainline_repair_feasibility_v1_1/decision.json']
    for p in own:bound[p.relative_to(REPO).as_posix()]=sha(p)
    assert not [p for p,h in bound.items() if sha(REPO/p)!=h]
    assert not [p for p,h in ext.items() if sha(Path(p))!=h]
    c=read(CONFIG);assert not c['real_candidate_evaluation_authorized'] and not c['loss_change_execution_authorized'] and not c['training_permission']
    write('entry.json',dict(bindings=bound,external=ext,config=c,
        user_authorization='按建议顺序推进',authorization_interpretation='design and readiness only',
        utc=datetime.now(timezone.utc).isoformat(),frozen_before_synthetic_execution=True,
        historical_exceptions=e['historical_exceptions'],original_G8=False,G8_claims_closure=True,
        original_loss_change_authorized=False,original_candidate_execution_authorized=False,training_permission=False))
    start=time.monotonic()
    try:
        write('input_readiness.json',readiness())
        from .cases import check
        write('synthetic_design_checks.json',check())
        bindings();assert time.monotonic()-start<=c['design_only_seconds']
        write('execution_complete.json',dict(complete=True,seconds=time.monotonic()-start,
            static_inputs_checked=7680,original_candidate_forward_calls=0,
            original_candidate_gradient_calls=0,optimizer_step_calls=0,parameter_updates=0,
            environment_replays=0,exact_O_calls=0,solver_calls=0,checkpoint_saves=0,
            certification_semantic_reads=0,training_permission=False,original_G8=False))
        print(dict(design_checks_complete=True,static_inputs=7680,original_candidate_execution=False,training_permission=False))
    except Exception as ex:
        write('design_failure.json',dict(error=repr(ex),seconds=time.monotonic()-start,stopped=True,no_retry=True,training_permission=False));raise


if __name__=='__main__':main()

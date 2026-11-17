"""Seal results and an explicit gate decision, including incomplete attempts."""
from .common import *


def main():
    check_bindings();execution=read(OUT/'execution_complete.json');review=read(OUT/'review.json')
    assert review['passed'] and (OUT/'RESULTS.md').is_file()
    decision=read(OUT/'decision.json')
    assert decision['first_gate_passed']==execution['first_gate_passed']
    assert not decision['second_gate_executed'] and not decision['training_permission']
    write('completion.json',dict(sealed=True,complete=bool(execution['complete'] and review['complete']),
        independent_review_passed=True,cells_completed=execution['cells_completed'],pair_rows=execution['pair_rows'],
        first_gate_passed=execution['first_gate_passed'],second_gate_executed=False,
        new_policy_forwards=0,new_autograd_calls=0,parameter_updates=0,optimizer_step_calls=0,checkpoint_saves=0,
        training_permission=False,original_G8=False,G8_claims_closure=True))
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<read(CONFIG)['output_bytes_limit']
    write('evidence_manifest.json',dict(files=files,entry_sha=sha(OUT/'entry.json'),
        first_gate_passed=execution['first_gate_passed'],original_G8=False,G8_claims_closure=True))
    from .run import verify
    verify()


if __name__=='__main__':
    main()

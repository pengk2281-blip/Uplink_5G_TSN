"""Seal only after the independent review and a concrete evidence-based decision."""
from .common import *


def main():
    integrity()
    execution = read(OUT / 'execution_complete.json'); review = read(OUT / 'review.json')
    assert execution['complete'] and review['passed']
    decision = read(OUT / 'repair_selection.json')
    assert decision['implemented_training'] is False and len(decision['selected_repairs']) <= 1
    assert (OUT / 'RESULTS.md').is_file()
    write('completion.json',dict(complete=True,independent_review_passed=True,
        cells=execution['cells'],rows=execution['rows'],original_policy_forwards=execution['original_policy_forwards'],
        margin_autograd_calls=execution['margin_autograd_calls'],optimizer_step_calls=0,checkpoint_saves=0,
        training_permission=False,selected_repairs=decision['selected_repairs'],original_G8=False,G8_claims_closure=True))
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) < read(CONFIG)['output_bytes_limit']
    write('evidence_manifest.json',dict(files=files,source_entry_sha=sha(OUT/'entry.json'),
        source_bindings_checked=True,posthoc=True,original_G8=False,G8_claims_closure=True,
        delta_is_derived_not_historically_measured=True))
    from .run import verify
    verify()


if __name__ == '__main__':
    main()

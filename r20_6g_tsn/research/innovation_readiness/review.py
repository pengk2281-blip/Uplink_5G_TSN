"""Read-only numerical/accounting review, then seal only the new diagnostic."""
from itertools import product
import json
import math
from .run import REPO, ROOT, OUT, CONFIG, PROTOCOL, sha, write


def main():
    entry = json.loads((OUT/'entry.json').read_text(encoding='utf-8'))
    c = entry['config']
    results = json.loads((OUT/'checkpoint_diagnosis.json').read_text(encoding='utf-8'))
    reprs = json.loads((OUT/'representation.json').read_text(encoding='utf-8'))
    complete = json.loads((OUT/'completion.json').read_text(encoding='utf-8'))
    expected = set(product(c['variants'], c['seeds'], c['checkpoints']))
    observed = [(r['variant'],r['seed'],r['checkpoint']) for r in results]
    assert len(observed) == len(set(observed)) == len(expected) == 45 and set(observed) == expected
    assert complete['complete'] and all(complete[k] == 0 for k in ('policy_updates','environment_steps','held_out_reads'))
    assert complete['G8'] is False and complete['original_No_Go_unchanged']
    assert reprs['all_train']['rows'] == 7680 and not reprs['all_train']['target_mask_violations']
    for r in results:
        assert r['optimizer_steps_added'] == 0 and r['policy_hash_unchanged']
        assert math.isfinite(r['teacher_CE_gradient_norm']) and r['teacher_CE_gradient_norm'] >= 0
        for cfg, strata in r['metrics'].items():
            assert strata['all']['n'] == (7680 if cfg == 'all_train' else 2560)
            assert strata['multi_legal_weight1']['n']+strata['multi_legal_weight0.1']['n'] == strata['multi_legal']['n']
            for s in strata.values():
                if not s['n']:continue
                assert 0 <= s['strict_top1_agreement'] <= s['optimistic_argmax_set_coverage'] <= 1
                assert 0 <= s['argmax_tie_fraction'] <= 1
                assert 0 <= s['mean_teacher_probability'] <= 1
                assert math.isfinite(s['mean_cross_entropy']) and s['mean_cross_entropy'] >= 0
                assert math.isfinite(s['mean_weighted_CE']) and s['mean_weighted_CE'] >= 0
    mismatches = [p for p,h in entry['bindings'].items() if sha(REPO/p) != h]
    assert not mismatches
    write('review.json',dict(passed=True,checks=['all_45_registered_cells','zero_updates_and_environment_steps',
          'zero_certification_reads','label_legality','probability_and_tie_metrics',
          'stratum_accounting','all_input_and_protocol_hashes'],input_mismatches=mismatches))
    extras = [__import__('pathlib').Path(__file__),ROOT/'docs/EXPERIMENT_FIRST_INNOVATION_TASKS.md']
    files = {p.relative_to(REPO).as_posix():sha(p) for p in OUT.iterdir() if p.is_file()}
    bindings = dict(entry['bindings'])
    bindings.update({p.relative_to(REPO).as_posix():sha(p) for p in extras})
    write('evidence_manifest.json',dict(files=files,source_and_input_bindings=bindings,
          prior_seals_untouched=True,diagnostic_only=True,G8=False))
    print(dict(passed=True,artifact_files=len(files),source_and_input_bindings=len(bindings),policy_updates=0))


if __name__ == '__main__':
    main()

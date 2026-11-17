"""Extract already audited C/E indices; no logit or risk recomputation."""
from fractions import Fraction
from pathlib import Path
from time import monotonic
from .common import ROOT, BASE, OUT, CONFIG, PARENT, SORT, read, sha, write, rows, write_rows
from .prepared_deadline import fixture_checks


def main():
    start = monotonic()
    cfg = read(CONFIG)
    prior = read(OUT / 'partial_review_manifest.json')
    assert not [p for p, h in prior['bindings'].items() if sha(ROOT / p) != h]
    spent = read(OUT / 'partial_review.json')['seconds']
    direct = [*Path(__file__).parent.glob('*.py')]
    write('set_restoration_entry.json', dict(bindings={**prior['bindings'], **{p.relative_to(ROOT).as_posix(): sha(p) for p in direct}},
                                             scope='extract and cross-check previously audited state labels only; no new snapshot/risk comparison',
                                             review_seconds_remaining=cfg['review_seconds'] - spent))
    inp = rows(SORT / 'inputs.jsonl.gz')
    catalogue = read(OUT / 'baseline_catalogue.json')['rows']
    output = []
    for cell in catalogue:
        assert monotonic() - start + spent < cfg['review_seconds']
        name = cell['cell']
        original = rows(SORT / f'rows/{name}.jsonl.gz')
        pool = rows(PARENT / f'states/{name}.jsonl.gz')
        correct, errors = [], []
        for i, (m, a, b) in enumerate(zip(inp, original, pool)):
            assert a['global_index'] == b['global_index'] == i
            assert a['input_hash'] == b['input_hash'] == m['input_hash']
            assert a['regret_before'] == b['regret_before']
            is_correct = Fraction(a['regret_before']) == 0
            assert is_correct == a['optimal_before'] == b['flags']['scalar_optimal_before']
            (correct if is_correct else errors).append(i)
        assert len(original) == len(pool) == len(inp) == len(correct) + len(errors) == 7680
        assert len(correct) == cell['correct'] and len(errors) == cell['errors']
        output.append(dict(cell=name, correct_global_indices=correct, error_global_indices=errors,
                           index_mapping='global_index => original inputs.jsonl.gz config + record_index + input_hash',
                           original_source=f'{SORT.relative_to(ROOT).as_posix()}/rows/{name}.jsonl.gz',
                           original_source_sha=sha(SORT / f'rows/{name}.jsonl.gz'),
                           cross_source=f'{PARENT.relative_to(ROOT).as_posix()}/states/{name}.jsonl.gz',
                           cross_source_sha=sha(PARENT / f'states/{name}.jsonl.gz')))
    assert len(output) == 18
    write_rows('baseline_sets.jsonl.gz', output)
    write('prepared_deadline_checks.json', fixture_checks())
    elapsed = monotonic() - start
    assert elapsed + spent < cfg['review_seconds']
    write('set_restoration_review.json', dict(passed=True, cells=18, restored_state_labels=138240,
                                              independent_archived_sources_agree=True, new_policy_snapshots_or_risk_comparisons=0,
                                              seconds=elapsed, cumulative_review_seconds=elapsed + spent,
                                              full_new_metric_audit_complete=False))
    print('ARCHIVED C/E SETS RESTORED 18/18; no new risk comparisons; cumulative review', elapsed + spent)


if __name__ == '__main__':
    main()

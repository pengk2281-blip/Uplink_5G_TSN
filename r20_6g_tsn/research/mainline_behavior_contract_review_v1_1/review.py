from collections import Counter
from fractions import Fraction as F
from time import monotonic
import numpy as np
from .common import ROOT, BASE, OLD, OUT, CONFIG, PARENT, BOUND, SORT, read, sha, write, rows, deadline, checked_bindings, cell_names
from ..mainline_behavior_contract_review_20261008.review import verify_view


def main():
    start = monotonic(); cfg = read(CONFIG); end = start + cfg['review_seconds']
    manifest = read(OUT / 'manifest.json'); checked_bindings(manifest['bindings'], end)
    entrybindings = {**manifest['bindings'], **{p.relative_to(ROOT).as_posix(): sha(p) for p in OUT.rglob('*') if p.is_file() and p.suffix != '.log'}}
    for name in ('execution.out.log', 'execution.err.log', 'design_timeout.out.log', 'design_timeout.err.log'):
        p = OUT / name; entrybindings[p.relative_to(ROOT).as_posix()] = sha(p)
    write('review_entry.json', dict(bindings=entrybindings, full_review_cells=18, old_failure_preserved=True))
    inp = rows(SORT / 'inputs.jsonl.gz'); index = {(m['config'], m['record_index']): i for i, m in enumerate(inp)}
    pairs = read(BASE / 'artifacts/innovation_guard_feasibility/pairs.json'); assert len(pairs) == 2996
    bystate = [[] for _ in inp]
    for pair in pairs:
        assert len(pair['occurrences']) == 1; o = pair['occurrences'][0]; i = index[o['config'], o['record_index']]
        t, c = pair['target'], pair['competitor']
        assert F(inp[i]['guidance'][t]) - F(inp[i]['guidance'][c]) == F(o['gap']) > F(1, 20)
        bystate[i].append((t, c))
    totals = {name: Counter() for name in cfg['views']}; margins = Counter(); maximum = 0.; reviews = []
    for cell in cell_names(cfg):
        deadline(end)
        with np.load(BOUND / f'bundles/{cell}.npz', allow_pickle=False) as z:
            old, new = z['logits_before'], z['logits_after']
        pool = rows(PARENT / f'states/{cell}.jsonl.gz'); output = rows(OUT / f'states/{cell}.jsonl.gz')
        assert len(pool) == len(output) == len(inp) == 7680
        grouped = {name: {} for name in cfg['views']}; baseline = []
        for i, (m, p, r) in enumerate(zip(inp, pool, output)):
            if i % 64 == 0: deadline(end)
            assert (r['cell'], r['global_index'], r['config'], r['record_index'], r['input_hash'], r['critical'], r['region']) == (cell, i, m['config'], m['record_index'], m['input_hash'], m['critical'], m['region'])
            pp = [np.asarray([s if s is not None else -np.inf for s in p[key]]) for key in ('logits_before', 'logits_candidate')]
            for name, scores in zip(cfg['views'], ((old[i], new[i]), pp)):
                b, a, flags, md, error = verify_view(r['views'][name], *scores, m, bystate[i], cfg['numeric_resolution'])
                maximum = max(maximum, error)
                if name == cfg['views'][0]: baseline.append(b)
                for key in ('all', 'config:' + m['config'], 'critical:' + str(m['critical']), 'region:' + m['region'],
                            'legal:' + ('single' if sum(m['mask']) == 1 else 'multiple'),
                            'config:' + m['config'] + '|legal:' + ('single' if sum(m['mask']) == 1 else 'multiple')):
                    q = grouped[name].setdefault(key, dict(n=0, flags=Counter(), margin=0, b=F(0), a=F(0)))
                    q['n'] += 1; q['flags'].update({k: int(v) for k, v in flags.items()}); q['margin'] += md
                    if flags['error_before']: q['b'] += F(b['regret']); q['a'] += F(a['regret'])
        result = read(OUT / f'cells/{cell}.json')
        assert result['baseline_correct'] == sum(b['regret'] == '0' for b in baseline)
        assert result['baseline_errors'] == sum(b['regret'] != '0' for b in baseline)
        assert result['wrong_exact_ties'] == sum(b['error_exact_tie'] for b in baseline)
        assert result['single_legal'] == sum(b['single_legal'] for b in baseline)
        assert result['all_legal_G_tied'] == sum(b['all_legal_G_tied'] for b in baseline)
        distances = [-b['boundary_gap'] for b in baseline if b['regret'] != '0' and b['boundary_gap'] is not None and b['boundary_gap'] < 0]
        assert result['errors_behind_strict_boundary'] == len(distances)
        assert result['required_strict_crossing_distance_min'] == (min(distances) if distances else None)
        assert result['required_strict_crossing_distance_max'] == (max(distances) if distances else None)
        for name in cfg['views']:
            for key, q in grouped[name].items():
                ref = result['views'][name][key]
                assert ref['states'] == q['n'] and ref['counts'] == dict(q['flags']) and ref['protected_margin_declines'] == q['margin']
                assert (ref['original_error_G_sum'], ref['after_entry_error_G_sum']) == (str(q['b']), str(q['a']))
                assert ref['state_error_ratio'] == q['flags']['error_before'] / q['n']
            totals[name].update(grouped[name]['all']['flags']); margins[name] += grouped[name]['all']['margin']
        if cell in cfg['inherited_cells']:
            for folder, suffix in (('cells', '.json'), ('states', '.jsonl.gz')):
                assert sha(OUT / folder / (cell + suffix)) == sha(OLD / folder / (cell + suffix))
        reviews.append(dict(cell=cell, states=7680, views=2, original_pairs=2996)); print('verified', cell, flush=True)
    summary = read(OUT / 'summary.json')
    assert len(reviews) == 18 and summary['new_state_comparisons'] == 261120 and summary['state_comparisons'] == 276480
    for name in cfg['views']:
        assert dict(totals[name]) == summary['totals'][name]['counts'] and margins[name] == summary['totals'][name]['protected_margin_declines']
        for cp in (0, 3):
            cc = Counter(); mm = 0
            for cell in cell_names(cfg):
                if cell.endswith('cp' + str(cp)):
                    g = read(OUT / f'cells/{cell}.json')['views'][name]['all']; cc.update(g['counts']); mm += g['protected_margin_declines']
            assert dict(cc) == summary['by_checkpoint'][name]['cp' + str(cp)]['counts']
            assert mm == summary['by_checkpoint'][name]['cp' + str(cp)]['protected_margin_declines']
    assert summary['totals']['stopped_pool_candidate']['counts']['action_changed'] == 0
    assert summary['by_checkpoint']['stopped_pool_candidate']['cp3']['protected_margin_declines'] == 15591
    checked_bindings(entrybindings, end)
    write('review.json', dict(passed=True, cells=18, state_comparisons=276480, pairs_per_view=53928, inherited_bytes_equal=True,
                             implementation='independent scalar exact argmax/Fraction G/math.exp/math.fsum',
                             max_risk_absolute_difference=maximum, seconds=monotonic() - start, rows=reviews,
                             limitation='two floating implementations agreeing is not a rigorous interval certificate or a shared-parameter feasibility proof'))
    write('decision.json', dict(status='FULL_DIAGNOSTIC_REVIEW_COMPLETE_REPAIR_NOT_READY', full_quantitative_review=True,
                               parent_timeout_preserved=True, inherited_cells=1, newly_calculated_cells=17, original_learner_modified=False,
                               old_acceptance_changed=False, prospective_contract_adopted=False, new_candidate_feasibility_resolved=False,
                               candidate_constructor_implemented=False, learner_transaction_adapter_implemented=False,
                               repair_implemented=False, training_permission=False, G8_original=False, G8_claims_closure=True,
                               V3=False, Stage8C5_allowed=False, Learning_Benefit=False, Amortization_Benefit=False,
                               Closed_loop_Benefit=False, RL_independent_necessity=False))
    files = [p for p in OUT.rglob('*') if p.is_file() and p.suffix != '.log']
    write('review_manifest.json', dict(bindings={**entrybindings, **{p.relative_to(ROOT).as_posix(): sha(p) for p in files}}))


if __name__ == '__main__': main()

from collections import Counter
from time import monotonic
from pathlib import Path
import numpy as np
from .common import ROOT, BASE, OUT, CONFIG, PROTO, PARENT, BOUND, SORT, read, sha, write, rows, write_rows, load_metadata, compare, groups
from .checks import main as design_checks


def main():
    if (OUT / 'entry.json').exists():
        raise FileExistsError('one attempt; preserve original outputs')
    cfg = read(CONFIG)
    start = monotonic()
    parent = PARENT / 'delivery_manifest.json'
    bindings = dict(read(parent)['bindings'])
    bindings[parent.relative_to(ROOT).as_posix()] = sha(parent)
    direct = [CONFIG, PROTO, *Path(__file__).parent.glob('*.py'), BASE / 'configs/stage8c4n.json']
    bindings.update({p.relative_to(ROOT).as_posix(): sha(p) for p in direct})
    for p, h in bindings.items():
        assert sha(ROOT / p) == h, p
        assert monotonic() - start < cfg['execution_seconds']
    write('entry.json', dict(config=cfg, bindings=bindings, authorization='front-review only',
                             posthoc_metrics_not_new_repair_trial=True, old_4N_binding_exception_retained=True))
    write('design_checks.json', design_checks())
    inp, bystate = load_metadata()
    # Read the previously sealed plain-number teacher data; no torch unpickling or execution.
    from ..mainline_sorting_audit_v1_1.common import teacher_data, canonical
    data = teacher_data()
    import hashlib
    assert len(data['demos']) == len(inp) == 7680
    for m, d in zip(inp, data['demos']):
        assert m['features'] == d['features'] and m['mask'] == list(d['mask']) and m['target'] == d['target'] and m['weight'] == d['weight']
        assert m['input_hash'] == hashlib.sha256(canonical(d)).hexdigest()
    learning = read(BASE / 'configs/stage8c4n.json')
    assert learning['episodes'] == 6 and learning['epochs'] == 2 and learning['minibatch'] == 128
    assert 2 * ((2560 + 127) // 128) == cfg['future_window_proposal']['max_scheduled_attempts'] == 40
    raw = []
    for cp in cfg['checkpoints']:
        for variant in cfg['variants']:
            for seed in cfg['seeds']:
                assert monotonic() - start < cfg['execution_seconds']
                cell = f'{variant}_seed{seed}_cp{cp}'
                with np.load(BOUND / f'bundles/{cell}.npz', allow_pickle=False) as z:
                    old = z['logits_before']; after = z['logits_after']
                    assert old.shape == after.shape == (7680, 9)
                    for i, m in enumerate(inp):
                        k = len(m['features'])
                        assert np.array_equal(z['dx'][i, :k], m['features']) and not z['dx'][i, k:].any()
                        assert np.array_equal(z['dm'][i, :k], m['mask']) and not z['dm'][i, k:].any()
                        assert int(z['dt'][i]) == m['target'] and float(z['dw'][i]) == m['weight']
                pool = rows(PARENT / f'states/{cell}.jsonl.gz')
                original_rows = rows(SORT / f'rows/{cell}.jsonl.gz')
                assert len(pool) == len(original_rows) == 7680
                ss = []
                for i, (m, pr, sr) in enumerate(zip(inp, pool, original_rows)):
                    assert (pr['global_index'], pr['input_hash']) == (i, m['input_hash'])
                    po = np.asarray([q if q is not None else -np.inf for q in pr['logits_before']])
                    pn = np.asarray([q if q is not None else -np.inf for q in pr['logits_candidate']])
                    q = compare(old[i], after[i], m, bystate[i], cfg['numeric_resolution'])
                    qp = compare(po, pn, m, bystate[i], cfg['numeric_resolution'])
                    assert (q['before']['action'], q['after']['action'], q['before']['regret'], q['after']['regret']) == (sr['before_index'], sr['after_index'], sr['regret_before'], sr['regret_after'])
                    assert (qp['before']['action'], qp['after']['action'], qp['before']['regret'], qp['after']['regret']) == (pr['action_before'], pr['action_candidate'], pr['regret_before'], pr['regret_candidate'])
                    assert q['before']['optimal'] == sr['teacher_optimal_indices']
                    assert q['before']['action'] == qp['before']['action'] and q['before']['regret'] == qp['before']['regret']
                    ss.append(dict(cell=cell, global_index=i, config=m['config'], record_index=m['record_index'],
                                   input_hash=m['input_hash'], critical=m['critical'], region=m['region'],
                                   legal_candidates=sum(m['mask']), teacher=m['target'], views=dict(zip(cfg['views'], (q, qp)))))
                summaries = {view: groups(ss, view) for view in cfg['views']}
                before = [r['views'][cfg['views'][0]]['before'] for r in ss]
                negative = [-s['boundary_gap'] for s in before if s['regret'] != '0' and s['boundary_gap'] is not None and s['boundary_gap'] < 0]
                result = dict(cell=cell, variant=variant, seed=seed, checkpoint=cp, baseline_states=7680,
                              baseline_correct=sum(s['regret'] == '0' for s in before), baseline_errors=sum(s['regret'] != '0' for s in before),
                              wrong_exact_ties=sum(s['error_exact_tie'] for s in before),
                              errors_behind_strict_boundary=len(negative), required_strict_crossing_distance_min=min(negative) if negative else None,
                              required_strict_crossing_distance_max=max(negative) if negative else None,
                              single_legal=sum(s['single_legal'] for s in before), all_legal_G_tied=sum(s['all_legal_G_tied'] for s in before),
                              views=summaries)
                write_rows(f'states/{cell}.jsonl.gz', ss)
                write(f'cells/{cell}.json', result)
                raw.append(result)
                print(cell, 'errors', result['baseline_errors'], 'wrong ties', result['wrong_exact_ties'],
                      'strict distance max', result['required_strict_crossing_distance_max'], flush=True)
    assert len(raw) == cfg['cells']
    total = {}
    for view in cfg['views']:
        counts = Counter()
        for r in raw:
            counts.update(r['views'][view]['all']['counts'])
        total[view] = dict(state_comparisons=138240, counts=dict(counts),
                           protected_margin_declines=sum(r['views'][view]['all']['protected_margin_declines'] for r in raw))
    static = Counter()
    for m in inp:
        legal = [j for j, ok in enumerate(m['mask']) if ok]
        g = m['guidance']; best = max(__import__('fractions').Fraction(g[j]) for j in legal)
        static.update(dict(single_legal=len(legal) == 1, multiple_legal=len(legal) > 1,
                           all_legal_G_tied=all(__import__('fractions').Fraction(g[j]) == best for j in legal),
                           original_critical=m['critical']))
    write('summary.json', dict(cells=18, unique_teacher_records=7680, baseline_record_occurrences=138240,
                              comparisons=36, state_comparisons=276480, dataset=dict(static), totals=total,
                              elapsed_seconds=monotonic() - start,
                              counts=dict(network_forwards=0, gradients=0, solver_calls=0, new_parameter_proposals=0,
                                          optimizer_steps=0, checkpoint_saves=0, environment_replays=0, new_teacher_queries=0),
                              significance='correlated saved-state occurrences, not independent traffic or closed-loop trajectories'))
    bad = [p for p, h in bindings.items() if sha(ROOT / p) != h]
    assert not bad, bad
    assert monotonic() - start < cfg['execution_seconds']
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) < cfg['output_bytes']
    write('execution_complete.json', dict(completed=True, seconds=monotonic() - start, original_changes=bad,
                                          old_gate_changes=0, repair_implementation=False, training=False))
    files = [p for p in OUT.rglob('*') if p.is_file()]
    write('manifest.json', dict(bindings={**bindings, **{p.relative_to(ROOT).as_posix(): sha(p) for p in files}}))


if __name__ == '__main__':
    main()

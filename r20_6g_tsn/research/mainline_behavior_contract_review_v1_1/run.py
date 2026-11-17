from collections import Counter
from fractions import Fraction as F
from time import monotonic
import hashlib
import shutil
import numpy as np
from .common import ROOT, BASE, OLD, OUT, CONFIG, PARENT, BOUND, SORT, read, sha, write, rows, write_rows, deadline, checked_bindings, cell_names
from ..mainline_behavior_contract_review_20261008.common import load_metadata, compare, groups
from ..mainline_behavior_contract_review_20261008.prepared_reader import cached_inputs


def summarize(cell, ss, cfg):
    before = [r['views'][cfg['views'][0]]['before'] for r in ss]
    gaps = [-b['boundary_gap'] for b in before if b['regret'] != '0' and b['boundary_gap'] is not None and b['boundary_gap'] < 0]
    return dict(cell=cell, variant=cell.split('_')[0], seed=int(cell.split('_')[1][4:]), checkpoint=int(cell.split('_')[2][2:]), baseline_states=7680,
                baseline_correct=sum(b['regret'] == '0' for b in before), baseline_errors=sum(b['regret'] != '0' for b in before),
                wrong_exact_ties=sum(b['error_exact_tie'] for b in before), errors_behind_strict_boundary=len(gaps),
                required_strict_crossing_distance_min=min(gaps) if gaps else None, required_strict_crossing_distance_max=max(gaps) if gaps else None,
                single_legal=sum(b['single_legal'] for b in before), all_legal_G_tied=sum(b['all_legal_G_tied'] for b in before),
                views={view: groups(ss, view) for view in cfg['views']})


def main():
    start = monotonic(); cfg = read(CONFIG); end = start + cfg['execution_seconds']
    entry = read(OUT / 'entry.json'); checked_bindings(entry['bindings'], end)
    inp, bystate = load_metadata(); deadline(end)
    from ..mainline_sorting_audit_v1_1.common import teacher_data, canonical
    data = teacher_data()
    assert len(inp) == len(data['demos']) == 7680
    for i, (m, d) in enumerate(zip(inp, data['demos'])):
        if i % 64 == 0: deadline(end)
        assert m['features'] == d['features'] and m['mask'] == list(d['mask']) and m['target'] == d['target'] and m['weight'] == d['weight']
        assert m['input_hash'] == hashlib.sha256(canonical(d)).hexdigest()
    results = []; inherited = []; newly = []
    for cell in cell_names(cfg):
        deadline(end)
        if cell in cfg['inherited_cells']:
            for folder, suffix in (('cells', '.json'), ('states', '.jsonl.gz')):
                source = OLD / folder / (cell + suffix); dest = OUT / folder / (cell + suffix)
                dest.parent.mkdir(parents=True, exist_ok=True)
                assert not dest.exists(); shutil.copyfile(source, dest); assert sha(source) == sha(dest)
            results.append(read(OUT / f'cells/{cell}.json')); inherited.append(cell)
            print('inherited', cell, 'unchanged bytes', flush=True); continue
        with np.load(BOUND / f'bundles/{cell}.npz', allow_pickle=False) as archive:
            cache = cached_inputs(archive)
            old, new = archive['logits_before'], archive['logits_after']
        old.setflags(write=False); new.setflags(write=False)
        assert old.shape == new.shape == (7680, 9)
        for i, m in enumerate(inp):
            if i % 64 == 0: deadline(end)
            k = len(m['features'])
            assert np.array_equal(cache['dx'][i, :k], m['features']) and not cache['dx'][i, k:].any()
            assert np.array_equal(cache['dm'][i, :k], m['mask']) and not cache['dm'][i, k:].any()
            assert int(cache['dt'][i]) == m['target'] and float(cache['dw'][i]) == m['weight']
        pool = rows(PARENT / f'states/{cell}.jsonl.gz'); archived = rows(SORT / f'rows/{cell}.jsonl.gz')
        assert len(pool) == len(archived) == len(inp)
        ss = []
        for i, (m, pr, sr) in enumerate(zip(inp, pool, archived)):
            if i % 64 == 0: deadline(end)
            assert (pr['global_index'], pr['config'], pr['record_index'], pr['input_hash']) == (i, m['config'], m['record_index'], m['input_hash'])
            po = np.asarray([v if v is not None else -np.inf for v in pr['logits_before']])
            pn = np.asarray([v if v is not None else -np.inf for v in pr['logits_candidate']])
            q = compare(old[i], new[i], m, bystate[i], cfg['numeric_resolution'])
            p = compare(po, pn, m, bystate[i], cfg['numeric_resolution'])
            assert (q['before']['action'], q['after']['action'], q['before']['regret'], q['after']['regret']) == (sr['before_index'], sr['after_index'], sr['regret_before'], sr['regret_after'])
            assert (p['before']['action'], p['after']['action'], p['before']['regret'], p['after']['regret']) == (pr['action_before'], pr['action_candidate'], pr['regret_before'], pr['regret_candidate'])
            assert q['before']['optimal'] == sr['teacher_optimal_indices']
            assert q['before']['action'] == p['before']['action'] and q['before']['regret'] == p['before']['regret']
            ss.append(dict(cell=cell, global_index=i, config=m['config'], record_index=m['record_index'], input_hash=m['input_hash'],
                           critical=m['critical'], region=m['region'], legal_candidates=sum(m['mask']), teacher=m['target'], views=dict(zip(cfg['views'], (q, p)))))
        deadline(end); result = summarize(cell, ss, cfg); deadline(end)
        write_rows(f'states/{cell}.jsonl.gz', ss); write(f'cells/{cell}.json', result)
        results.append(result); newly.append(cell)
        print('computed', cell, 'errors', result['baseline_errors'], 'risk+', result['views'][cfg['views'][0]]['all']['counts']['expected_increased'], flush=True)
    assert len(results) == 18 and len(newly) == 17 and inherited == cfg['inherited_cells']
    totals = {}; by_checkpoint = {}
    for view in cfg['views']:
        for scope in ('all', 'cp0', 'cp3'):
            chosen = [r for r in results if scope == 'all' or r['checkpoint'] == int(scope[2:])]
            c = Counter()
            for r in chosen: c.update(r['views'][view]['all']['counts'])
            value = dict(state_comparisons=len(chosen) * 7680, counts=dict(c), protected_margin_declines=sum(r['views'][view]['all']['protected_margin_declines'] for r in chosen))
            if scope == 'all': totals[view] = value
            else: by_checkpoint.setdefault(view, {})[scope] = value
    dataset = Counter()
    for m in inp:
        legal = [j for j, ok in enumerate(m['mask']) if ok]; best = max(F(m['guidance'][j]) for j in legal)
        dataset.update(dict(single_legal=len(legal) == 1, multiple_legal=len(legal) > 1, all_legal_G_tied=all(F(m['guidance'][j]) == best for j in legal), original_critical=m['critical']))
    write('summary.json', dict(cells=18, newly_computed_cells=newly, inherited_cells=inherited, unique_teacher_records=7680,
                              comparisons=36, state_comparisons=276480, new_state_comparisons=261120, dataset=dict(dataset), totals=totals,
                              by_checkpoint=by_checkpoint, elapsed_seconds=monotonic() - start,
                              counts=dict(network_forwards=0, gradients=0, solver_calls=0, new_parameter_proposals=0, optimizer_steps=0, checkpoint_saves=0, environment_replays=0, new_teacher_queries=0),
                              meaning='posthoc fixed-state action distribution, not closed-loop harm or training outcome'))
    checked_bindings(entry['bindings'], end)
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) < cfg['output_bytes']
    write('execution_complete.json', dict(completed=True, seconds=monotonic() - start, inherited=1, new_cells=17, all_cells=18, old_changes=0))
    files = [p for p in OUT.rglob('*') if p.is_file() and p.suffix != '.log']
    write('manifest.json', dict(bindings={**entry['bindings'], **{p.relative_to(ROOT).as_posix(): sha(p) for p in files}}))


if __name__ == '__main__': main()

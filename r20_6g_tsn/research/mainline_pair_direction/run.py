import sys
import time
from datetime import datetime, timezone
from .common import *


def freeze():
    if OUT.exists():
        raise FileExistsError('Already started: no overwrite or second attempt')
    formal = read(ROOT / 'artifacts/g8_claims_adjudication/evidence_manifest.json')
    parent = read(PARENT / 'entry.json')
    sort = read(SORT / 'entry.json')
    affine = read(ROOT / 'artifacts/mainline_initial_affine_check_v1/evidence_manifest.json')
    bindings = {**formal['files'], **formal['source_and_input_bindings'], **parent['bindings'],
                **read(PARENT / 'evidence_manifest.json')['files'], **sort['bindings'],
                **read(SORT / 'evidence_manifest.json')['files'], **affine['source_bindings'], **affine['files']}
    ext = {**formal['external_runtime_bindings'], **parent['external'], **sort['external']}
    extra = list(Path(__file__).parent.glob('*.py')) + [CONFIG, PROTOCOL, PAIR_PATH,
        ROOT / 'docs/MAINLINE_PAIR_DIRECTION_NEXT_STEP_20261008.md', PARENT / 'entry.json',
        PARENT / 'evidence_manifest.json', SORT / 'entry.json', SORT / 'evidence_manifest.json',
        ROOT / 'artifacts/mainline_initial_affine_check_v1/evidence_manifest.json']
    for p in extra:
        bindings[p.relative_to(REPO).as_posix()] = sha(p)
    assert not [p for p, h in bindings.items() if sha(REPO / p) != h]
    assert not [p for p, h in ext.items() if sha(Path(p)) != h]
    assert read(PARENT / 'review.json')['passed'] and read(SORT / 'review.json')['passed']
    write('entry.json', dict(bindings=bindings, external=ext, config=read(CONFIG),
        utc=datetime.now(timezone.utc).isoformat(), posthoc=True, frozen_before_new_metrics=True,
        user_authorization='查清原更新在哪一层反转了关键债务排序，再据此选择一项修复。',
        historical_exceptions=sort['historical_exceptions'], training_permission=False,
        original_G8=False, G8_claims_closure=True))


def jacobian(theta, old, data, pairs, index, torch, deadline):
    from rl_training.stage8c4n_learning import Policy, pack, phash
    rng_before = torch.random.get_rng_state().clone()
    policy = Policy(old['seed']); params = list(policy.parameters())
    offset = 0
    with torch.no_grad():
        for (name, parameter), (expected, shape, n) in zip(policy.named_parameters(), old['layout']):
            assert name == expected and list(parameter.shape) == shape and parameter.numel() == n
            parameter.copy_(torch.from_numpy(theta[offset:offset+n].reshape(shape)))
            offset += n
    assert offset == 2305
    before = phash(policy)
    A = np.zeros((len(pairs), 2305), dtype=np.float64)
    for i, pair in enumerate(pairs):
        assert time.monotonic() < deadline, 'Per-position time limit'
        rep = pair['representative']; demo = data['demos'][index[rep['config'], rep['record_index']]]
        x, p, m = pack([demo]); z = policy(x, p, m)
        margin = z[0, pair['target']] - z[0, pair['competitor']]
        gs = torch.autograd.grad(margin, params)
        A[i] = torch.cat([g.detach().reshape(-1) for g in gs]).numpy()
    assert phash(policy) == before and all(p.grad is None for p in params)
    assert torch.equal(rng_before, torch.random.get_rng_state())
    return A, before


def metrics(cell, a, old, A, pairs, inp, index, config):
    guide, ppo = weighted(a, old); tol = config['engineering_tolerance']
    assert np.allclose(guide + ppo, a['g_total'], atol=tol['absolute'], rtol=tol['relative'])
    history, current = adam(a, old, config)
    columns = dict(raw_total=A @ (-a['g_total']), raw_guide=A @ (-guide), raw_ppo=A @ (-ppo),
        raw_own=A @ (-a['g_own']), raw_static_a=A @ (-a['g_static_a']),
        raw_static_b=A @ (-a['g_static_b']), adam=A @ a['delta_predicted'],
        adam_history=A @ history, adam_current=A @ current)
    assert np.allclose(columns['raw_total'], columns['raw_guide'] + columns['raw_ppo'],
                       atol=tol['absolute'], rtol=tol['relative'])
    layers = {}; offset = 0
    for name, shape, n in old['layout']:
        s = slice(offset, offset+n); offset += n
        layers[name] = dict(raw_total=A[:, s] @ (-a['g_total'][s]),
                            raw_guide=A[:, s] @ (-guide[s]), adam=A[:, s] @ a['delta_predicted'][s])
    result = []
    for pid, pair in enumerate(pairs):
        for occ in pair['occurrences']:
            gi = index[occ['config'], occ['record_index']]; r = inp[gi]
            t, c = pair['target'], pair['competitor']
            before, after = a['logits_before'][gi], a['logits_after'][gi]
            b, z = choice(before, r), choice(after, r)
            G = [F(v) for v in r['guidance']]; rb, ra = G[t]-G[b], G[t]-G[z]
            bm = float(before[t]-before[c]); am = float(after[t]-after[c]); finite = am-bm
            v = {k:float(x[pid]) for k, x in columns.items()}
            v['finite'] = finite; v['remainder'] = finite-v['adam']
            d = {k:direction(x, config) for k, x in v.items()}
            raw, opt, fin = d['raw_total'], d['adam'], d['finite']
            flags = dict(raw_total_harm=raw == 'negative', raw_guide_harm=d['raw_guide'] == 'negative',
                raw_ppo_harm=d['raw_ppo'] == 'negative', adam_harm=opt == 'negative', finite_harm=fin == 'negative',
                raw_good_adam_bad=raw == 'positive' and opt == 'negative',
                raw_bad_adam_bad=raw == 'negative' and opt == 'negative',
                raw_bad_adam_good=raw == 'negative' and opt == 'positive',
                adam_good_finite_bad=opt == 'positive' and fin == 'negative',
                current_good_history_makes_bad=d['adam_current'] == 'positive' and opt == 'negative',
                guide_good_total_bad=d['raw_guide'] == 'positive' and raw == 'negative',
                behavior_worse_selected=z == c and ra > rb,
                behavior_better_selected=z == c and ra < rb,
                correcting_negative_margin=bm < 0 and fin == 'positive',
                damaging_nonnegative_margin=bm >= 0 and fin == 'negative')
            result.append(dict(cell=cell, pair_index=pid, global_index=gi, config=r['config'],
                record_index=r['record_index'], input_hash=r['input_hash'], critical=r['critical'], region=r['region'],
                teacher_index=t, competitor_index=c, teacher_action=r['actions'][t], competitor_action=r['actions'][c],
                G_gap=str(G[t]-G[c]), before_choice=b, after_choice=z,
                competitor_selected_after=z == c, regret_before=str(rb), regret_after=str(ra),
                regret_change='increase' if ra > rb else 'decrease' if ra < rb else 'unchanged',
                margin_before=bm, margin_after=am, values=v, directions=d,
                exact_signs={k:exact_sign(x) for k,x in v.items()},
                layer_contributions={name:{k:float(x[pid]) for k,x in ls.items()} for name,ls in layers.items()},
                zero_J=not np.any(A[pid]), jacobian_norm=float(np.linalg.norm(A[pid])), flags=flags))
    if old['checkpoint'] == 0:
        assert np.count_nonzero(a['moment_m_before']) == np.count_nonzero(a['moment_v_before']) == 0
        assert np.count_nonzero(A[:, :2288]) == np.count_nonzero(a['delta_predicted'][:2288]) == 0
        assert max(abs(r['values']['remainder']) for r in result) <= tol['absolute']
    return result


def verify():
    integrity(); manifest = read(OUT / 'evidence_manifest.json')
    bad = [p for p,h in manifest['files'].items() if sha(REPO / p) != h]
    assert not bad, bad
    assert read(OUT / 'review.json')['passed'] and read(OUT / 'completion.json')['complete']
    print(dict(read_only=True, independent_review_passed=True, original_G8=False, mismatches=[]))


def main():
    if '--verify' in sys.argv:
        verify(); return
    freeze(); start = time.monotonic(); config = read(CONFIG)
    counters = dict(original_policy_forwards=0, margin_autograd_calls=0, unique_parameter_positions=0)
    try:
        write('design_checks.json', design_checks())
        import torch
        torch.set_num_threads(config['threads'])
        inp, data, pairs, index = bound_inputs()
        A_paths = {}; initial_theta = {}; cell_summaries = []
        for variant in config['variants']:
            for seed in config['seeds']:
                for cp in config['checkpoints']:
                    assert time.monotonic()-start < config['execution_seconds'], 'Execution time limit'
                    cell = f'{variant}_seed{seed}_cp{cp}'; old = read(PARENT / f'cells/{cell}.json'); a = bundle(cell)
                    position = f'seed{seed}_cp0' if cp == 0 else cell
                    if cp == 0 and seed in initial_theta:
                        assert np.array_equal(initial_theta[seed], a['theta_before'])
                    if position not in A_paths:
                        pos_start = time.monotonic()
                        A, h = jacobian(a['theta_before'], old, data, pairs, index, torch,
                                        min(pos_start + config['seconds_per_position'], start + config['execution_seconds']))
                        counters['original_policy_forwards'] += len(pairs)
                        counters['margin_autograd_calls'] += len(pairs)
                        counters['unique_parameter_positions'] += 1
                        path = OUT / f'jacobians/{position}.npy'; path.parent.mkdir(parents=True, exist_ok=True)
                        with path.open('xb') as f:
                            np.save(f, A, allow_pickle=False)
                        seconds = time.monotonic()-pos_start
                        assert seconds < config['seconds_per_position'], 'Per-position time limit'
                        A_paths[position] = path
                        write(f'positions/{position}.json', dict(position=position, source_cell=cell,
                            seconds=seconds, policy_memory_hash=h, rows=len(pairs), parameters=2305,
                            policy_unchanged=True, RNG_unchanged=True, accumulated_grad_fields_unchanged=True,
                            original_policy_forwards=len(pairs), margin_autograd_calls=len(pairs),
                            jacobian_sha=sha(path)))
                        if cp == 0:
                            initial_theta[seed] = a['theta_before'].copy()
                    else:
                        A = np.load(A_paths[position], allow_pickle=False)
                    r = metrics(cell, a, old, A, pairs, inp, index, config)
                    assert len(r) == config['expected_occurrences']
                    write_rows(f'rows/{cell}.jsonl.gz', r)
                    s = dict(cell=cell, position=position, original_update=old['original_update'],
                        delta_is_derived_not_historically_measured=True, groups=summary(r),
                        max_absolute_remainder=max(abs(q['values']['remainder']) for q in r))
                    write(f'cells/{cell}.json', s); cell_summaries.append(s)
                    print(cell, s['groups']['all']['counts'], flush=True)
                    del A, a, r
        assert len(cell_summaries) == config['expected_cells']
        for key in ('unique_parameter_positions', 'original_policy_forwards', 'margin_autograd_calls'):
            assert counters[key] == config['expected_'+key]
        assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) <= config['output_bytes_limit']
        integrity(); assert time.monotonic()-start < config['execution_seconds']
        write('execution_complete.json', dict(complete=True, cells=len(cell_summaries), rows=config['expected_rows'],
            seconds=time.monotonic()-start, **counters, optimizer_step_calls=0, Learner_update_calls=0,
            new_parameter_perturbation_forwards=0, new_environment_replays=0, new_exact_O_calls=0,
            checkpoint_saves=0, certification_numeric_reads=0, training_permission=False, original_G8=False))
    except Exception as ex:
        write('execution_failure.json', dict(complete=False, error=repr(ex), seconds=time.monotonic()-start,
            **counters, stopped=True, no_retry=True, training_permission=False, original_G8=False))
        raise


if __name__ == '__main__':
    main()

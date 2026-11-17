import sys
import time
from .common import *


def main():
    start = time.monotonic(); cell = sys.argv[1]; deadline = float(sys.argv[2])
    c = read(CONFIG); old = read(BOUNDARY / f'cells/{cell}.json'); variant = old['variant']; seed = old['seed']
    assert old['checkpoint'] == 0 and old['original_update'] == 1 and old['lambda_guide'] == 1.
    inp, data, pairs, index = bound_inputs(); teacher = pack(data['demos']); x, p, m, t, w = teacher
    keys = np.array([numeric_key(*[v[i] for v in teacher]) for i in range(len(t))])
    b = load_bundle(cell); theta = b['theta_before']
    assert np.array_equal(b['dx'], x) and np.array_equal(b['dp'], p) and np.array_equal(b['dm'], m)
    assert np.array_equal(b['dt'], t) and np.array_equal(b['dw'], w)
    seedpath = OUT / f'cache/seed{seed}.npz'; teacher_states = own_states = 0
    if seedpath.exists():
        cache = read(OUT / f'cache/seed{seed}.json'); assert sha(seedpath) == cache['sha']
        with np.load(seedpath, allow_pickle=False) as z:
            assert np.array_equal(z['theta'], theta) and np.array_equal(z['keys'], keys)
            reference_gradients = z['gradients']
    else:
        h = hidden(theta, x, p); reference_gradients = sample_gradient(h, m, t, w)
        teacher_states = len(t)
        save(f'cache/seed{seed}.npz', theta=theta, keys=keys, gradients=reference_gradients)
        write(f'cache/seed{seed}.json', dict(sha=sha(seedpath), states=len(t), candidate_slots=len(t)*9,
              parameter_source=cell, teacher_sha=sha(ROOT / 'artifacts/stage8c4n/teacher_data.pt')))
    assert time.monotonic() < deadline
    samples = []; qparts = []; reconstructed = {}; sample_groups = {}
    for role, selected in sources(variant, b):
        assert len(selected) == 128
        coefficient = .5  # original cp0 lambda=1, or original BC/B6 fixed coefficient
        if role == 'own':
            arrays = (b['x'][selected], b['p'][selected], b['mask'][selected], b['t'][selected], b['w'][selected])
            sh = hidden(theta, arrays[0], arrays[1]); q = sample_gradient(sh, *arrays[2:])
            own_states += len(selected)
        else:
            arrays = tuple(a[selected] for a in teacher); q = reference_gradients[selected]
        full = np.zeros(2305); full[2288:] = q.sum(axis=0) / len(selected)
        original = b['g_' + role]; assert not original[:2288].any()
        assert np.allclose(full, original, atol=1e-10, rtol=1e-8), (cell, role)
        reconstructed[role] = full
        qparts.append(q)
        for k, selected_index in enumerate(selected):
            gi = None if role == 'own' else int(selected_index)
            sk = numeric_key(*[a[k] for a in arrays]); legal = int(arrays[2][k].sum())
            config = old['config'] if gi is None else inp[gi]['config']
            sample = dict(occurrence_index=len(samples), role=role, stream_index=k,
                original_index=int(selected_index), static_global_index=gi, config=config, numeric_key=sk,
                teacher_index=int(arrays[3][k]), weight=float(arrays[4][k]), legal_candidates=legal,
                coefficient=coefficient, denominator=len(selected),
                physical_identity='original_teacher_record' if gi is not None else 'own_trajectory_record_not_matched_to_teacher_physical_state')
            samples.append(sample)
            group = sample_groups.setdefault(role + '|' + config + '|' + ('single' if legal == 1 else 'multiple'),
                dict(occurrences=0, exact_zero_gradient=0))
            group['occurrences'] += 1; group['exact_zero_gradient'] += int(not q[k].any())
    unscaled = np.concatenate(qparts); scaled = unscaled * (.5 / 128.)
    guide = .5 * (reconstructed['static_a'] + reconstructed['static_b']) if variant == 'B5' else .5 * (reconstructed['own'] + reconstructed['static_a'])
    original_guide = .5 * (b['g_static_a'] + b['g_static_b']) if variant == 'B5' else .5 * (b['g_own'] + b['g_static_a'])
    assert np.allclose(guide, original_guide, atol=1e-10, rtol=1e-8)
    assert np.allclose(original_guide + (b['g_ppo'] if variant == 'B4' else 0.), b['g_total'], atol=1e-10, rtol=1e-8)
    parent = read(PAIRS / f'cells/{cell}.json')
    J = np.load(PAIRS / f"jacobians/{parent['position']}.npy", mmap_mode='r', allow_pickle=False)
    assert J.shape == (2996, 2305) and not J[:, :2288].any() and not J[:, -1].any()
    jr = np.array(J[:, 2288:]); D = -jr @ scaled.T
    previous = rows(PAIRS / f'rows/{cell}.jsonl.gz'); assert len(previous) == len(pairs) == 2996
    skeys = np.array([s['numeric_key'] for s in samples]); ids = [s['static_global_index'] for s in samples]
    records = []; pairrefs = []; max_pair_residual = 0.
    for i, (pair, oldrow) in enumerate(zip(pairs, previous)):
        if i % 128 == 0: assert time.monotonic() < deadline, 'Cell time exhausted'
        gi = oldrow['global_index']; meta = inp[gi]; target, competitor = pair['target'], pair['competitor']
        assert oldrow['pair_index'] == i and target == meta['target'] and meta['mask'][competitor]
        assert Fraction(meta['guidance'][target]) - Fraction(meta['guidance'][competitor]) == Fraction(oldrow['G_gap']) > Fraction('1/20')
        same = skeys == keys[gi]; exact = np.array([v == gi for v in ids], dtype=bool)
        reference = -float(jr[i] @ reference_gradients[gi]); pairrefs.append(reference)
        guide_value = float(D[i].sum()); self_value = float(D[i, same].sum()); external_value = float(D[i, ~same].sum())
        cached_value = -float(jr[i] @ original_guide[2288:]); max_pair_residual = max(max_pair_residual, abs(guide_value - cached_value))
        assert math.isclose(cached_value, oldrow['values']['raw_guide'], abs_tol=1e-10, rel_tol=1e-8)
        assert math.isclose(guide_value, cached_value, abs_tol=1e-10, rel_tol=1e-8)
        magnitudes = dict(guide=float(np.abs(D[i]).sum()), self=float(np.abs(D[i, same]).sum()),
                          external=float(np.abs(D[i, ~same]).sum()),
                          reference=float(np.abs(jr[i] * reference_gradients[gi]).sum()))
        values = dict(guide=guide_value, self=self_value, external=external_value, reference=reference,
                      exact_record_self=float(D[i, exact].sum()), cached_guide=cached_value,
                      PPO=-float(jr[i] @ b['g_ppo'][2288:]) if variant == 'B4' else 0.)
        directions = {k: sign(values[k], magnitudes[k]) for k in ('guide', 'self', 'external', 'reference')}
        role_d = {role: float(D[i, q*128:(q+1)*128].sum()) for q, (role, _) in enumerate(sources(variant, b))}
        source_config_d = {sid: float(D[i, [s['config'] == sid for s in samples]].sum()) for sid in sorted({s['config'] for s in samples})}
        records.append(dict(cell=cell, pair_index=i, global_index=gi, config=meta['config'],
            record_index=meta['record_index'], input_hash=meta['input_hash'], numeric_key=str(keys[gi]),
            critical=meta['critical'], region=meta['region'], legal_candidates=sum(meta['mask']),
            multiplicity='single' if sum(meta['mask']) == 1 else 'multiple',
            teacher_index=target, competitor_index=competitor, G_gap=oldrow['G_gap'],
            numeric_occurrences=int(same.sum()), exact_record_occurrences=int(exact.sum()),
            same_numeric_own_occurrences=sum(s['role']=='own' and s['numeric_key']==keys[gi] for s in samples),
            same_numeric_different_static_records=sum(s['static_global_index'] is not None and s['static_global_index']!=gi and s['numeric_key']==keys[gi] for s in samples),
            new_worse_selected=oldrow['flags']['behavior_worse_selected'], values=values, magnitudes=magnitudes,
            directions=directions, raw_signs={k:raw_sign(v) for k,v in values.items()},
            category=category(directions['guide'], directions['self'], directions['external'], int(same.sum())),
            role_contributions=role_d, source_configuration_contributions=source_config_d,
            reference_is_actual_batch_contribution=False, own_physical_identity_confirmed=False))
    save(f'vectors/{cell}.npz', sample_unweighted_grad_readout=unscaled,
        sample_scaled_grad_readout=scaled, contributions=D, pair_reference=np.asarray(pairrefs),
        reconstructed_source_gradients=np.stack(list(reconstructed.values())), original_guide=original_guide,
        reconstructed_guide=guide)
    write(f'samples/{cell}.json', dict(samples=samples, source_roles=list(reconstructed), groups=sample_groups))
    write_rows(f'rows/{cell}.jsonl.gz', records)
    assert time.monotonic() < deadline
    write(f'cells/{cell}.json', dict(cell=cell, complete=True, pairs=len(records), sample_occurrences=len(samples),
        groups=aggregate(records), sample_groups=sample_groups, max_pair_gradient_sum_residual=max_pair_residual,
        max_source_gradient_residual={k:float(np.max(np.abs(v-b['g_'+k]))) for k,v in reconstructed.items()},
        analytic_teacher_states=teacher_states, analytic_own_states=own_states,
        analytic_candidate_embeddings=9*(teacher_states+own_states),
        seconds=time.monotonic()-start, policy_module_calls=0, autograd_calls=0,
        solver_calls=0, environment_replays=0, exact_O_calls=0, optimizer_step_calls=0,
        parameter_updates=0, checkpoint_saves=0, training_permission=False, original_G8=False))
    print(cell, 'pairs', len(records), 'occurrences', len(samples), flush=True)


if __name__ == '__main__': main()

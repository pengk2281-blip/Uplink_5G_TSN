"""Independent chain-rule/Adam/choice/count verification; no torch import."""
import math
import time
from .common import REPO, ROOT, OUT, PARENT, CONFIG, read, rows, write, sha, integrity, bound_inputs, F, np


def chain_jacobian(theta, pairs, inp, index, deadline):
    W1 = theta[:1728].reshape(32, 54); b1 = theta[1728:1760]
    W2 = theta[1760:2272].reshape(16, 32); b2 = theta[2272:2288]
    W3 = theta[2288:2304]; b3 = theta[2304]
    result = np.empty((len(pairs), 2305), dtype=np.float64)
    for i, pair in enumerate(pairs):
        assert time.monotonic() < deadline, 'Review time limit'
        rep = pair['representative']; r = inp[index[rep['config'], rep['record_index']]]
        features = np.asarray(r['features'], dtype=np.float64)
        # Every actual candidate contributes to pooling, including illegal/idle ones.
        pooled = np.sum(features, axis=0) / len(features)
        derivatives = []
        for action in (pair['target'], pair['competitor']):
            u = np.r_[features[action], pooled]
            h1 = np.tanh(W1 @ u + b1)
            h2 = np.tanh(W2 @ h1 + b2)
            dz2 = W3 * (1. - h2 * h2)
            dz1 = (W2.T @ dz2) * (1. - h1 * h1)
            derivative = np.r_[np.outer(dz1, u).ravel(), dz1,
                               np.outer(dz2, h1).ravel(), dz2, h2, 1.]
            assert derivative.shape == (2305,)
            derivatives.append(derivative)
        result[i] = derivatives[0] - derivatives[1]
    return result


def compare(a, b, c):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), (a.keys(), b.keys())
        for k in a:
            compare(a[k], b[k], c)
    elif isinstance(a, float):
        assert math.isclose(a, b, abs_tol=c['engineering_tolerance']['absolute'],
                            rel_tol=c['engineering_tolerance']['relative']), (a, b)
    else:
        assert a == b, (a, b)


def label(value, config):
    return 'unresolved' if abs(value) <= config['engineering_tolerance']['absolute'] else (
        'positive' if value > 0 else 'negative')


def independent_values(A, a, old, config):
    if old['variant'] == 'B4':
        guide = (a['g_own'] + a['g_static_a']) * (old['lambda_guide'] / 2.)
        ppo = a['g_ppo']
    else:
        first = a['g_static_a'] if old['variant'] == 'B5' else a['g_own']
        second = a['g_static_b'] if old['variant'] == 'B5' else a['g_static_a']
        guide = (first + second) / 2.; ppo = np.zeros(2305)
    tol = config['engineering_tolerance']
    assert np.allclose(guide + ppo, a['g_total'], atol=tol['absolute'], rtol=tol['relative'])
    norm = np.linalg.norm(a['g_total']); expected_clip = min(1., .5 / (norm + 1e-6))
    assert math.isclose(expected_clip, old['clip_scale'], abs_tol=tol['absolute'], rel_tol=tol['relative'])
    beta1, beta2 = .9, .999; step = old['original_update']; grad = a['g_total'] * expected_clip
    first_moment = beta1 * a['moment_m_before'] + (1-beta1) * grad
    second_moment = beta2 * a['moment_v_before'] + (1-beta2) * grad ** 2
    denominator = np.sqrt(second_moment / (1-beta2**step)) + 1e-8
    delta = -.001 * (first_moment / (1-beta1**step)) / denominator
    history = -.001 * (beta1*a['moment_m_before'] / (1-beta1**step)) / denominator
    current = -.001 * ((1-beta1)*grad / (1-beta1**step)) / denominator
    for observed, expected in ((a['moment_m_predicted'], first_moment),
                               (a['moment_v_predicted'], second_moment), (a['delta_predicted'], delta)):
        assert np.allclose(observed, expected, atol=tol['absolute'], rtol=tol['relative'])
    vals = {name: A @ vector for name, vector in dict(raw_total=-a['g_total'], raw_guide=-guide,
        raw_ppo=-ppo, raw_own=-a['g_own'], raw_static_a=-a['g_static_a'], raw_static_b=-a['g_static_b'],
        adam=delta, adam_history=history, adam_current=current).items()}
    contributions = {}; lo = 0
    for name, shape, size in old['layout']:
        hi = lo + size
        contributions[name] = dict(raw_total=A[:,lo:hi] @ -a['g_total'][lo:hi],
                                  raw_guide=A[:,lo:hi] @ -guide[lo:hi], adam=A[:,lo:hi] @ delta[lo:hi])
        lo = hi
    assert lo == 2305
    return vals, contributions


def selected(logits, meta):
    legal = [j for j, ok in enumerate(meta['mask']) if ok]
    assert all(math.isfinite(float(logits[j])) if j in legal else logits[j] == -math.inf for j in range(9))
    return sorted(legal, key=lambda j: (-float(logits[j]), meta['deadlines'].get(meta['actions'][j], 10**30),
                                       meta['actions'][j]))[0]


def accumulate(r, aggregates):
    keylist = ['all', f"config:{r['config']}", f"critical:{r['critical']}", f"region:{r['region']}",
               f"selected_after:{r['competitor_selected_after']}", f"regret:{r['regret_change']}", f"zero_J:{r['zero_J']}"]
    for key in keylist:
        if key not in aggregates:
            aggregates[key] = {'pairs':0, 'counts':{}, 'cross':{}}
        group = aggregates[key]; group['pairs'] += 1
        for name in r['flags']:
            group['counts'][name] = group['counts'].get(name, 0) + int(r['flags'][name])
        ck = '|'.join(r['directions'][name] for name in ['raw_total','raw_guide','adam','finite'])
        group['cross'][ck] = group['cross'].get(ck,0) + 1


def original_G(r):
    G = []
    for xs, us in zip(r['delta_X'], r['delta_U']):
        value = F(0)
        for debt, x, u in zip(r['exact_debt'], xs, us):
            value += F(debt['Z']) * F(x)
            if debt['Y'] is not None:
                value -= F(debt['Y']) * F(u) / debt['period']**2
        G.append(value)
    assert list(map(str, G)) == r['guidance']
    return G


def main():
    start = time.monotonic(); config = read(CONFIG)
    assert not (OUT / 'review.json').exists() and not (OUT / 'review_failure.json').exists()
    try:
        integrity(); assert read(OUT / 'execution_complete.json')['complete']
        inp, data, pairs, index = bound_inputs()
        G = {i:original_G(inp[i]) for i in {index[o['config'],o['record_index']] for p in pairs for o in p['occurrences']}}
        matrices = {}; verified = []; max_J_error = 0.; analytic_pairs = 0
        for variant in config['variants']:
            for seed in config['seeds']:
                for cp in config['checkpoints']:
                    assert time.monotonic()-start < config['review_seconds'], 'Review time limit'
                    cell = f'{variant}_seed{seed}_cp{cp}'; old = read(PARENT / f'cells/{cell}.json')
                    with np.load(PARENT / f'bundles/{cell}.npz', allow_pickle=False) as source:
                        a = {k:source[k] for k in ('theta_before','g_ppo','g_own','g_static_a','g_static_b','g_total',
                            'moment_m_before','moment_v_before','moment_m_predicted','moment_v_predicted',
                            'delta_predicted','logits_before','logits_after')}
                    position = f'seed{seed}_cp0' if cp == 0 else cell
                    if position not in matrices:
                        J = chain_jacobian(a['theta_before'], pairs, inp, index, start + config['review_seconds'])
                        observed = np.load(OUT / f'jacobians/{position}.npy', allow_pickle=False)
                        error = float(np.max(np.abs(J-observed))); max_J_error = max(max_J_error, error)
                        assert np.allclose(J, observed, atol=config['engineering_tolerance']['absolute'],
                                           rtol=config['engineering_tolerance']['relative'])
                        matrices[position] = J; analytic_pairs += len(pairs)
                        del observed
                    J = matrices[position]
                    values, layers = independent_values(J, a, old, config)
                    saved = rows(OUT / f'rows/{cell}.jsonl.gz'); assert len(saved) == config['expected_occurrences']
                    groups = {}; cursor = 0; max_remainder = 0.
                    for pid, pair in enumerate(pairs):
                        for occ in pair['occurrences']:
                            assert time.monotonic()-start < config['review_seconds'], 'Review time limit'
                            record = saved[cursor]; cursor += 1; gi = index[occ['config'],occ['record_index']]; r = inp[gi]
                            t, c = pair['target'], pair['competitor']
                            b = selected(a['logits_before'][gi], r); z = selected(a['logits_after'][gi], r)
                            rb, ra = G[gi][t]-G[gi][b], G[gi][t]-G[gi][z]
                            mb = float(a['logits_before'][gi,t])-float(a['logits_before'][gi,c])
                            ma = float(a['logits_after'][gi,t])-float(a['logits_after'][gi,c])
                            v = {k:float(col[pid]) for k,col in values.items()}
                            v['finite'] = ma-mb; v['remainder'] = v['finite']-v['adam']
                            directions = {k:label(x, config) for k,x in v.items()}
                            flags = {
                                'raw_total_harm':directions['raw_total']=='negative',
                                'raw_guide_harm':directions['raw_guide']=='negative',
                                'raw_ppo_harm':directions['raw_ppo']=='negative',
                                'adam_harm':directions['adam']=='negative', 'finite_harm':directions['finite']=='negative',
                                'raw_good_adam_bad':directions['raw_total']=='positive' and directions['adam']=='negative',
                                'raw_bad_adam_bad':directions['raw_total']=='negative' and directions['adam']=='negative',
                                'raw_bad_adam_good':directions['raw_total']=='negative' and directions['adam']=='positive',
                                'adam_good_finite_bad':directions['adam']=='positive' and directions['finite']=='negative',
                                'current_good_history_makes_bad':directions['adam_current']=='positive' and directions['adam']=='negative',
                                'guide_good_total_bad':directions['raw_guide']=='positive' and directions['raw_total']=='negative',
                                'behavior_worse_selected':z==c and ra>rb, 'behavior_better_selected':z==c and ra<rb,
                                'correcting_negative_margin':mb<0 and directions['finite']=='positive',
                                'damaging_nonnegative_margin':mb>=0 and directions['finite']=='negative'}
                            expected = dict(cell=cell,pair_index=pid,global_index=gi,config=r['config'],record_index=r['record_index'],
                                input_hash=r['input_hash'],critical=r['critical'],region=r['region'],teacher_index=t,competitor_index=c,
                                teacher_action=r['actions'][t],competitor_action=r['actions'][c],G_gap=str(G[gi][t]-G[gi][c]),
                                before_choice=b,after_choice=z,competitor_selected_after=z==c,regret_before=str(rb),regret_after=str(ra),
                                regret_change='increase' if ra>rb else 'decrease' if ra<rb else 'unchanged',
                                margin_before=mb,margin_after=ma,values=v,directions=directions,
                                layer_contributions={name:{key:float(col[pid]) for key,col in ls.items()} for name,ls in layers.items()},
                                zero_J=bool(np.count_nonzero(J[pid])==0),jacobian_norm=float(np.sqrt(J[pid] @ J[pid])),flags=flags)
                            without_signs = {k:x for k,x in record.items() if k!='exact_signs'}
                            compare(expected, without_signs, config)
                            for name, x in record['values'].items():
                                sign = 'positive' if x>0 else 'negative' if x<0 else 'zero'
                                assert sign == record['exact_signs'][name]
                            accumulate(expected, groups); max_remainder = max(max_remainder,abs(v['remainder']))
                    stored = read(OUT / f'cells/{cell}.json')
                    compare(groups, stored['groups'], config); compare(max_remainder, stored['max_absolute_remainder'], config)
                    if cp == 0:
                        assert not J[:,:2288].any() and not a['moment_m_before'].any()
                        assert max_remainder <= config['engineering_tolerance']['absolute']
                    verified.append(dict(cell=cell,pairs=cursor,independent_counts=groups['all'],passed=True))
                    print('independent chain/Adam/count review', cell, flush=True)
                    if cp == 3:
                        del matrices[position]
        assert analytic_pairs == config['expected_margin_autograd_calls']
        integrity(); assert time.monotonic()-start < config['review_seconds']
        write('review.json', dict(passed=True,cells=verified,rows=config['expected_rows'],seconds=time.monotonic()-start,
            independent_chain_pairs=analytic_pairs,independent_analytic_action_evaluations=2*analytic_pairs,
            max_absolute_J_error=max_J_error,original_policy_forwards=0,autograd_calls=0,optimizer_step_calls=0,
            independent_fraction_G=True,independent_Adam_and_components=True,independent_aggregation=True,
            full_training_failure_cause_proved=False,original_G8=False))
    except Exception as ex:
        write('review_failure.json',dict(passed=False,error=repr(ex),seconds=time.monotonic()-start,
            stopped=True,no_retry=True,training_permission=False,original_G8=False))
        raise


if __name__ == '__main__':
    main()

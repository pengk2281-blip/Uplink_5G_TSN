"""Synthetic mathematical witnesses only; no network, environment or step()."""
from copy import deepcopy
import numpy as np
from .witness import validate, ARRAYS, BINDS


def fixture(config, variant='B4', large=False):
    meta = dict(variant=variant, seed=42, episode_index=0, epoch_index=0,
                batch_index=0, step_before=0, step_after=1, lambda_guide=1.)
    meta.update({key: '0' * 64 for key in BINDS})
    a = {key: np.zeros(2, dtype=np.float64) for key in ARRAYS}
    a['theta_before'][:] = [1., -2.]
    factor = 100. if large else 1.
    if variant == 'B4':
        a['g_ppo'][:] = np.array([.02, -.01]) * factor
        a['g_own_ce'][:] = np.array([-.04, .03]) * factor
        a['g_static_a'][:] = np.array([.06, -.05]) * factor
        a['g_total'] = a['g_ppo'] + .5 * (a['g_own_ce'] + a['g_static_a'])
    elif variant == 'B5':
        a['g_static_a'][:] = [.06, -.05]
        a['g_static_b'][:] = [-.04, .03]
        a['g_total'] = .5 * (a['g_static_a'] + a['g_static_b'])
    else:
        a['g_own_ce'][:] = [-.04, .03]
        a['g_static_a'][:] = [.06, -.05]
        a['g_total'] = .5 * (a['g_own_ce'] + a['g_static_a'])
    o = config['optimizer']; b1, b2 = o['betas']
    scale = min(1., o['max_grad_norm'] / (np.linalg.norm(a['g_total']) + o['clip_norm_epsilon']))
    a['g_clipped'] = a['g_total'] * scale
    a['m_after'] = (1 - b1) * a['g_clipped']
    a['v_after'] = (1 - b2) * a['g_clipped'] ** 2
    a['theta_after'] = a['theta_before'] - o['learning_rate'] * (
        a['m_after'] / (1 - b1)) / (np.sqrt(a['v_after'] / (1 - b2)) + o['eps'])
    return meta, a


def check(config):
    passed = []
    for variant in ('B4', 'B5', 'B6'):
        m, a = fixture(config, variant)
        saved = {key: value.copy() for key, value in a.items()}
        validate(m, a, config, synthetic=True)
        assert all(np.array_equal(saved[key], a[key]) for key in a)
        passed.append(variant + '_objective_and_no_mutation')
    m, a = fixture(config, large=True)
    assert validate(m, a, config, synthetic=True)['clip_scale'] < 1
    passed.append('active_clip_math_only')
    def reject(name, edit):
        m, a = fixture(config)
        edit(m, a)
        try:
            validate(m, a, config, synthetic=True)
        except ValueError:
            passed.append(name)
        else:
            raise AssertionError('Invalid witness accepted: ' + name)
    reject('missing_array', lambda m, a: a.pop('g_total'))
    reject('nonfinite_gradient', lambda m, a: a['g_ppo'].__setitem__(0, np.nan))
    reject('wrong_dtype', lambda m, a: a.__setitem__('g_total', a['g_total'].astype('float32')))
    reject('changed_schedule', lambda m, a: m.__setitem__('lambda_guide', .5))
    reject('missing_binding', lambda m, a: m.pop('input_bundle_sha256'))
    reject('wrong_weighted_sum', lambda m, a: a['g_total'].__setitem__(0, .2))
    reject('wrong_Adam_moment', lambda m, a: a['m_after'].__setitem__(0, .2))
    reject('wrong_actual_delta', lambda m, a: a['theta_after'].__setitem__(0, 9.))
    reject('over_budget_episode', lambda m, a: m.__setitem__('episode_index', 6))
    reject('misidentified_update', lambda m, a: m.__setitem__('step_after', 2))
    m, a = fixture(config, 'B5'); a['g_ppo'][0] = .1
    try:
        validate(m, a, config, synthetic=True)
    except ValueError:
        passed.append('BC_cannot_use_RL_gradient')
    else:
        raise AssertionError('BC accepted PPO gradient')
    m, a = fixture(config)
    try:
        validate(m, a, config)
    except ValueError:
        passed.append('synthetic_shape_cannot_certify_production')
    else:
        raise AssertionError('Synthetic vector accepted as real policy')
    return dict(passed=True, cases=passed, synthetic_only=True,
                real_policy_forwards=0, optimizer_steps_executed=0,
                method_improvement_certified=False)

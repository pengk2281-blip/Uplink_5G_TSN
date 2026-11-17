"""Check supplied update witnesses; never run a policy or an optimizer.

Consistency of a supplied witness is not proof that it came from a real run.
Independent source/input recomputation and historical replay bindings are
required by the prospective observation protocol.
"""
import hashlib
import re
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[3]
ARRAYS = ('theta_before', 'theta_after', 'g_ppo', 'g_own_ce',
          'g_static_a', 'g_static_b', 'g_total', 'g_clipped',
          'm_before', 'v_before', 'm_after', 'v_after')
BINDS = ('execution_source_sha256', 'input_bundle_sha256',
         'parameter_layout_sha256', 'sampling_sha256',
         'rng_before_sha256', 'rng_after_sha256')


def validate(meta, arrays, config, *, synthetic=False):
    if set(arrays) != set(ARRAYS):
        raise ValueError('Incomplete or extra update arrays')
    variant = meta['variant']
    if variant not in config['variants'] or meta['seed'] not in config['seeds']:
        raise ValueError('Unregistered method or seed')
    episode, epoch, batch = (meta[k] for k in ('episode_index', 'epoch_index', 'batch_index'))
    if any(type(q) is not int for q in (episode, epoch, batch)):
        raise ValueError('Noninteger update identity')
    if not (0 <= episode < config['episodes'] and 0 <= epoch < config['epochs']
            and 0 <= batch < config['minibatches_per_epoch']):
        raise ValueError('Out of budget')
    index = (episode * config['epochs'] + epoch) * config['minibatches_per_epoch'] + batch + 1
    if meta['step_before'] != index - 1 or meta['step_after'] != index:
        raise ValueError('Missing or misidentified update')
    for key in BINDS:
        if not isinstance(meta.get(key), str) or not re.fullmatch('[0-9a-f]{64}', meta[key]):
            raise ValueError('Missing provenance: ' + key)
    n = len(arrays['theta_before'])
    if n != config['policy_parameters'] and not synthetic:
        raise ValueError('Wrong parameter layout')
    if n == 0:
        raise ValueError('Empty parameter vector')
    before_hashes = {}
    for key, value in arrays.items():
        if not isinstance(value, np.ndarray) or value.dtype != np.dtype('float64'):
            raise ValueError('Expected float64 array: ' + key)
        if value.shape != (n,) or not np.isfinite(value).all():
            raise ValueError('Nonfinite or wrong-shaped array: ' + key)
        before_hashes[key] = hashlib.sha256(value.tobytes()).hexdigest()
    for key in ('v_before', 'v_after'):
        if np.any(arrays[key] < 0):
            raise ValueError('Negative Adam second moment')
    c = config['guide_schedule']
    lam = c['start'] + (c['end'] - c['start']) * episode / (config['episodes'] - 1)
    if meta['lambda_guide'] != lam:
        raise ValueError('Changed guidance schedule')
    z = np.zeros(n, dtype=np.float64)
    if variant == 'B4':
        if np.any(arrays['g_static_b'] != 0):
            raise ValueError('Unexpected second static batch')
        expected = arrays['g_ppo'] + lam * .5 * (arrays['g_own_ce'] + arrays['g_static_a'])
        guide = lam * .5 * (arrays['g_own_ce'] + arrays['g_static_a'])
    elif variant == 'B5':
        if np.any(arrays['g_ppo'] != 0) or np.any(arrays['g_own_ce'] != 0):
            raise ValueError('BC must not use PPO or own trajectory CE')
        expected = .5 * (arrays['g_static_a'] + arrays['g_static_b'])
        guide = expected
    else:
        if np.any(arrays['g_ppo'] != 0) or np.any(arrays['g_static_b'] != 0):
            raise ValueError('B6 must not use PPO or second static batch')
        expected = .5 * (arrays['g_own_ce'] + arrays['g_static_a'])
        guide = expected
    tol = config['numerical_review']
    def same(actual, reference, label):
        if not np.allclose(actual, reference, atol=tol['absolute_tolerance'],
                           rtol=tol['relative_tolerance']):
            raise ValueError('Update consistency failed: ' + label)
    same(arrays['g_total'], expected, 'weighted objective gradient')
    opt = config['optimizer']
    norm = float(np.linalg.norm(arrays['g_total']))
    scale = min(1., opt['max_grad_norm'] / (norm + opt['clip_norm_epsilon']))
    same(arrays['g_clipped'], arrays['g_total'] * scale, 'clipped gradient')
    b1, b2 = opt['betas']
    m = b1 * arrays['m_before'] + (1 - b1) * arrays['g_clipped']
    v = b2 * arrays['v_before'] + (1 - b2) * arrays['g_clipped'] ** 2
    same(arrays['m_after'], m, 'Adam first moment')
    same(arrays['v_after'], v, 'Adam second moment')
    delta = -opt['learning_rate'] * (m / (1 - b1 ** index)) / (
        np.sqrt(v / (1 - b2 ** index)) + opt['eps'])
    same(arrays['theta_after'] - arrays['theta_before'], delta, 'actual Adam delta')
    for key, value in arrays.items():
        if hashlib.sha256(value.tobytes()).hexdigest() != before_hashes[key]:
            raise ValueError('Validator mutated input')
    return dict(consistency_passed=True, variant=variant, step=index,
                synthetic=synthetic, gradient_norm=norm, clip_scale=scale,
                delta_norm=float(np.linalg.norm(delta)),
                guide_descent_alignment=float(-np.dot(guide, delta)),
                ppo_descent_alignment=float(-np.dot(arrays['g_ppo'], delta)),
                provenance_origin_certified=False, RL_value_certified=False)

"""Event-timed nonlinear two-cart controller, one independently controlled car per row.

Source model (equations, gains and initial conditions):
DETERMINISTIC6G/InvertedPendulumSimulator, commit
41ca7255f25fa86f8124378633f071fad5c94060. The upstream CSV carries only sample
and return times. This adapter implements the four separate clocks described
in D4.5, storing the state at physical sample time and the command by sequence.
The paired scheduler operates outside this module.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import numpy as np


COUNT_NAMES = (
    'sampled', 'ul_received', 'ul_late', 'discarded_late', 'ul_overtaken', 'accepted',
    'computed', 'compute_overtaken', 'applied', 'dl_overtaken',
)


def simulate(generated_ns, uplink_end_ns, command_ready_ns, applied_ns, *, side,
             controller='lqr', sem='latest', omega=0.2, horizon_ns=60_000_000_000,
             record_ns=100_000_000, max_step_ns=1_000_000, deadline_ns=2_500_000,
             initial_error_m=None):
    """Simulate one or more timestamp sequences with the same clock units.

    Arrays are (rows, sequence numbers), or 1D for one car; -1 indicates an
    absent event. Generation clocks increase strictly, optional padding at end.
    Each present event needs its causally preceding event (timestamps may tie).
    Initial cart position = side/2 + initial_error_m, default side*0.05 error.
    side, omega (rad/s) and initial_error_m may be scalars or row vectors.
    The rest state has zero velocity and angle. Both controllers use the same
    10*sin(omega*t)+side/2 reference, evaluated at the sample time.

    'latest' accepts uplink updates with newer numbers, including late ones.
    'deadline' additionally drops uplink updates strictly past the deadline.
    The controller and actuator reject obsolete sequence numbers at their own
    stage. The actuator holds its force until a newer valid command reaches it.
    All clocks are absolute integer nanoseconds; tied events process sample,
    uplink, preparation, actuation, then observation. Late = UL end - sample
    > deadline_ns, regardless of the downstream return time.

    position[:,0] is the initial location. Subsequent samples are on the
    common record_ns clock. max_abs_angle (rad) and first_tip_ns (-1 if none)
    are per car. After the pole reaches horizontal the remaining observations
    are NaN. counts contains one integer per car for each name in COUNT_NAMES;
    an unissued downlink for a dropped or uncomputed sample counts no return.
    """
    raw_clocks = [np.asarray(c) for c in (generated_ns, uplink_end_ns, command_ready_ns, applied_ns)]
    if any(c.ndim not in (1, 2) or c.dtype.kind not in 'iu' for c in raw_clocks):
        raise ValueError('timestamps must be one- or two-dimensional integer nanoseconds')
    clocks = [np.atleast_2d(c) for c in raw_clocks]
    rows, samples = clocks[0].shape
    if rows == 0 or any(c.shape != (rows, samples) for c in clocks):
        raise ValueError('all four clocks must have the same nonempty row count')
    if any(np.any((c < -1) | (c > 2**53 - 1)) for c in clocks):
        raise ValueError('timestamps must be -1 or nonnegative exact integers below 2**53')
    birth = clocks[0]
    if np.any((birth[:, 1:] >= 0) & ((birth[:, :-1] < 0) | (birth[:, 1:] <= birth[:, :-1]))):
        raise ValueError('samples must be in strictly increasing sequence order')
    for before, after in zip(clocks, clocks[1:]):
        if np.any((after >= 0) & ((before < 0) | (after < before))):
            raise ValueError('invalid four-stage event ordering')
    for name, value in (('horizon', horizon_ns), ('record', record_ns), ('step', max_step_ns),
                        ('deadline', deadline_ns)):
        if not isinstance(value, (int, np.integer)) or not 0 < value < 2**53:
            raise ValueError(f'{name} must be positive integer nanoseconds below 2**53')
    if str(controller).lower() not in ('lqr', 'pid') or sem not in ('latest', 'deadline'):
        raise ValueError('unknown controller or receiver semantics')
    sides = np.broadcast_to(np.asarray(side, dtype=float), (rows,))
    frequencies = np.broadcast_to(np.asarray(omega, dtype=float), (rows,))
    errors = sides * .05 if initial_error_m is None else np.broadcast_to(initial_error_m, (rows,))
    if not np.all(np.abs(sides) == 1) or not np.isfinite(frequencies).all() or not np.isfinite(errors).all():
        raise ValueError('side must be -1 or 1; reference frequencies and offsets must be finite')
    engine = shutil.which('node')
    if not engine:
        raise RuntimeError('Node.js is required to execute the control kernel')
    helper = Path(__file__).with_suffix('.js')
    n_records = horizon_ns // record_ns + 1
    out = np.empty((rows, n_records + 2 + len(COUNT_NAMES)), dtype='<f8')
    # Bound the single-message memory for long traces while amortizing Node startup.
    chunk_rows = max(1, (64 * 1024 * 1024) // max(1, (3 + 4*samples)*8))
    for first in range(0, rows, chunk_rows):
        end = min(rows, first + chunk_rows)
        n = end - first
        data = np.empty(8 + n * (3 + 4*samples), dtype='<f8')
        data[:8] = (n, samples, str(controller).lower() == 'pid', sem == 'deadline',
                    horizon_ns, record_ns, max_step_ns, deadline_ns)
        tables = data[8:].reshape(n, -1)
        tables[:, 0] = sides[first:end]
        tables[:, 1] = frequencies[first:end]
        tables[:, 2] = errors[first:end]
        for k, clock in enumerate(clocks):
            tables[:, 3 + k*samples:3 + (k+1)*samples] = clock[first:end]
        proc = subprocess.run([engine, str(helper)], input=data.tobytes(),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode:
            raise RuntimeError(proc.stderr.decode(errors='replace'))
        out[first:end] = np.frombuffer(proc.stdout, dtype='<f8').reshape(n, -1)
    return {
        'time_ns': np.arange(n_records, dtype=np.int64)*record_ns,
        'position': out[:, :n_records],
        'max_abs_angle': out[:, n_records],
        'first_tip_ns': out[:, n_records+1].astype(np.int64),
        'counts': {name: out[:, n_records+2+k].astype(np.int64) for k, name in enumerate(COUNT_NAMES)},
    }


def verify_kernel():
    """Check an independent ODE solution, out-of-order updates and long-run step convergence."""
    from scipy.integrate import solve_ivp

    t0 = np.array([0], dtype=np.int64)
    pulse = simulate(t0, t0 + 1_000_000, t0 + 1_500_000, t0 + 4_000_000, side=1,
                     horizon_ns=100_000_000, record_ns=1_000_000)
    force = 3.162277660168483 * .05

    def dynamics(t, y):
        # Independent mass-matrix form, solved with SciPy's higher-order adaptive integrator.
        _, v, angle, w = y
        m, cart, l, inertia, gravity = .2, .5, .3, .006, 9.8067
        coupling = m*l*np.cos(angle)
        matrix = [[cart + m, -coupling], [-coupling, inertia + m*l*l]]
        rhs = [force - m*l*np.sin(angle)*w*w, m*gravity*l*np.sin(angle)]
        a, alpha = np.linalg.solve(matrix, rhs)
        return [v, a, w, alpha]

    times = np.arange(4, 101)*.001
    ref = solve_ivp(dynamics, (.004, .1), [.55, 0, 0, 0], t_eval=times, method='DOP853',
                    rtol=1e-12, atol=1e-14)
    point_error = float(np.max(np.abs(ref.y[0] - pulse['position'][0, 4:])))
    assert point_error < 1e-11
    generated = np.array([0, 5_000_000], dtype=np.int64)
    for sem, old_ul, late_drop in [('latest', 1, 0), ('deadline', 0, 1)]:
        out = simulate(generated, [9_000_000, 6_000_000], [9_000_000, 6_000_000],
                       [10_000_000, 7_000_000], side=1, sem=sem, horizon_ns=30_000_000)
        c = out['counts']
        assert (c['applied'][0], c['ul_overtaken'][0], c['discarded_late'][0]) == (1, old_ul, late_drop)
    out = simulate(generated, [1_000_000, 6_000_000], [1_000_000, 6_000_000],
                   [15_000_000, 7_000_000], side=1, horizon_ns=30_000_000)
    assert (out['counts']['applied'][0], out['counts']['dl_overtaken'][0]) == (1, 1)

    generated = np.tile(np.arange(12_000, dtype=np.int64)*5_000_000, (4, 1))
    generated += np.array([1_125_000, 2_375_000, 1_125_000, 2_375_000])[:, None]
    received = generated + 1_500_000
    received[:, 2] += [500_000, 1_500_000, 1_500_000, 500_000]
    ready = received + 100_000
    returned = ready + np.resize([1_900_000, 2_250_000, 1_800_000, 2_550_000, 2_010_000], ready.shape)
    max_position_change = max_mse_delta_change = 0.
    for sem in ('latest', 'deadline'):
        for h in (1_000_000, 100_000, 50_000):
            out = simulate(generated, received, ready, returned, side=[-1, 1, -1, 1], omega=.1,
                           max_step_ns=h, sem=sem)
            position = out['position']
            errors = position[1::2, 1:] - position[::2, 1:] - 1
            mse = (errors**2).mean(axis=1)
            change = mse[0] - mse[1]
            assert np.all(out['first_tip_ns'] < 0)
            if h == 1_000_000:
                coarse_position, coarse_change = position.copy(), change
            max_position_change = max(max_position_change, np.max(np.abs(position - coarse_position)))
            max_mse_delta_change = max(max_mse_delta_change, abs(change - coarse_change))
    assert max_position_change < 1e-10 and max_mse_delta_change < 1e-14
    return {'dop853_max_difference_m': point_error, 'rk4_max_position_difference_m': float(max_position_change),
            'rk4_max_paired_mse_difference_m2': float(max_mse_delta_change)}


if __name__ == '__main__':
    import json
    print(json.dumps(verify_kernel(), indent=2))

from pathlib import Path
from dataclasses import replace
from fractions import Fraction as F
from time import monotonic
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
import numpy as np
from .core import BASE, ROOT, SOURCE, PARENT, OUT, PRE, CONFIG, PROTO, METHODS
from .core import read, write, sha, parameter_hash, tapes, policies, run_trial, Estimator, numerical
from ..g8_three_arm_mvp_v1 import core as engine
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_bc_continuation_v1.run import paired


def bindings():
    parent = read(PARENT / 'delivery_manifest.json')
    verify(parent['bindings'])
    frozen = dict(parent['bindings'])
    for path in (PARENT / 'delivery_manifest.json', CONFIG, PROTO, *sorted(Path(__file__).parent.glob('*.py'))):
        frozen[path.relative_to(ROOT).as_posix()] = sha(path)
    return frozen


def values(trace):
    return {k: float(v) for k, v in from_packets(trace['packet_outcomes'], trace['metrics']).items()}


def preflight():
    assert not PRE.exists()
    frozen = bindings(); config = read(CONFIG); begin = monotonic()
    write(PRE / 'entry.json', dict(bindings=frozen, config=config, new_training=False))
    try:
        ps = policies(); anchors = {k: parameter_hash(p) for k, p in ps.items()}
        bundle = tapes(config, -1); tape = bundle['worlds']['1/10']
        sim, stale = run_trial(tape, '1/10', 'stale', config)
        _, adaptive = run_trial(tape, '1/10', 'adaptive', config)
        _, zh = run_trial(tape, '1/10', 'Z_H', config)
        bc_sim, bc = run_trial(tape, '1/10', 'C42', config, ps['C42'])
        with patch.object(engine, 'numerical', numerical):
            _, _, old_teacher = engine.run(tape, teacher=True)
            _, _, old_bc = engine.run(tape, NS(arm='C', policy=ps['C42']), greedy=True)
        for new, old in ((stale, old_teacher), (bc, old_bc)):
            assert new['packet_outcomes'] == old['packet_outcomes']
            assert [(r['tick'], r['action']) for r in new['actions']] == [(r['tick'], r['action']) for r in old['actions']]
            assert all(new['metrics'][k] == old['metrics'][k] for k in new['metrics'])
        for obs, ctx in bc_sim.scheduler.states:
            a, _ = numerical(bc_sim.scheduler.nominal, obs, ctx, 'C')
            b, _ = numerical(replace(bc_sim.scheduler.nominal, tb_failure_probability=F(1, 5)), obs, ctx, 'C')
            assert all(np.array_equal(a[k], b[k]) for k in a), 'p leaked into frozen BC input'
        obs, ctx = sim.scheduler.states[-1]
        future = replace(ctx, feedback_history=ctx.feedback_history + (replace(ctx.feedback_history[0], tick=ctx.tick + 1),))
        try:
            Estimator(config).observe(future)
        except AssertionError:
            pass
        else:
            raise AssertionError('future feedback accepted')
        _, shifted = run_trial(bundle['worlds']['1/5'], '1/5', 'stale', config, shadow=True)
        for trace in (stale, adaptive, zh, bc, shifted):
            values(trace)
        assert zh['exact_O_calls'] == bc['exact_O_calls'] == 0
        assert all(parameter_hash(ps[k]) == anchors[k] for k in ps)
        write(PRE / 'bundle.json', bundle)
        for name, tr in (('stale', stale), ('adaptive', adaptive), ('Z_H', zh), ('C42', bc), ('shifted_shadow', shifted)):
            write(PRE / f'{name}.json', tr)
        write(PRE / 'decision.json', dict(passed=True, original_teacher_semantics=True,
            original_BC_semantics=True, BC_input_probability_invariant=True, future_ACK_rejected=True,
            O_free_Z_H_and_BC=True, full_business_integral_checked=True, policies_unchanged=True,
            diagnostic_executions=7, new_training=False, seconds=monotonic()-begin, G8_original=False))
        print(read(PRE / 'decision.json'), flush=True)
    except BaseException as exc:
        write(PRE / 'failure.json', dict(error=repr(exc))); raise
    finally:
        seal(PRE, frozen)


def aggregate(rows):
    keys = ('on_time_ratio', 'average_excess', 'worst_flow_miss', 'time_excess', 'satisfied_ratio', 'business_J')
    means = {p: {m: {k: float(np.mean([r[k] for r in vv])) for k in keys}
                 for m, vv in methods.items()} for p, methods in rows.items()}
    comparisons = {p: {f'{a}_minus_{b}': paired(methods[a], methods[b]) for a, b in (
        ('oracle', 'stale'), ('adaptive', 'stale'), ('adaptive', 'oracle'),
        ('Z_H', 'stale'), ('C42', 'stale'), ('C43', 'stale'), ('C44', 'stale'))}
        for p, methods in rows.items()}
    drift = {m: paired(rows['1/5'][m], rows['1/10'][m]) for m in METHODS}
    return dict(means=means, paired=comparisons, shift_minus_baseline=drift)


def main():
    assert not OUT.exists() and read(PRE / 'decision.json')['passed']
    verify(read(PRE / 'delivery_manifest.json')['bindings'])
    frozen = bindings(); frozen[(PRE / 'delivery_manifest.json').relative_to(ROOT).as_posix()] = sha(PRE / 'delivery_manifest.json')
    config = read(CONFIG); ps = policies(); anchors = {k: parameter_hash(p) for k, p in ps.items()}
    write(OUT / 'entry.json', dict(bindings=frozen, config=config, frozen_policy_hashes=anchors,
        new_training=False, old_confirmation_access=False, phase_worlds_not_continuous_switch=True, G8_original=False))
    begin = monotonic(); actual = reused = shadow_count = calls = 0
    try:
        bundles = [tapes(config, i) for i in range(config['tapes'])]
        write(OUT / 'private_tapes.json', bundles)
        rows = {p: {m: [] for m in METHODS} for p in config['probabilities']}
        shadows = {p: [] for p in config['probabilities']}
        estimates = {p: [] for p in config['probabilities']}
        for p in config['probabilities']:
            for m in METHODS:
                for i, bundle in enumerate(bundles):
                    assert monotonic()-begin <= config['wall_seconds'], 'frozen wall protection'
                    path = OUT / 'runs' / p.replace('/', '_') / m / f'tape{i}.json'
                    if p == '1/10' and m == 'oracle':
                        tr = read(OUT / 'runs/1_10/stale' / f'tape{i}.json')
                        write(path, dict(reused_from=f'runs/1_10/stale/tape{i}.json', source_sha256=sha(
                            OUT / 'runs/1_10/stale' / f'tape{i}.json'), method='oracle'))
                        reused += 1
                    else:
                        _, tr = run_trial(bundle['worlds'][p], p, m, config, ps.get(m), shadow=m == 'stale')
                        write(path, tr); actual += 1; calls += tr['exact_O_calls']; shadow_count += tr['shadow_O_calls']
                    rows[p][m].append(values(tr))
                    if m == 'stale':
                        shadows[p].extend(r['shadow'] for r in tr['actions'])
                    if m == 'adaptive':
                        estimates[p].append([r['estimate']['numerator']/r['estimate']['denominator'] for r in tr['actions']])
                print(f'world={p} method={m} complete={config["tapes"]} J={np.mean([r["business_J"] for r in rows[p][m]]):.8f}', flush=True)
        assert actual == 520 and reused == 40
        assert all(parameter_hash(ps[k]) == anchors[k] for k in ps)
        result = aggregate(rows)
        shadow_summary = {p: dict(states=len(rr), oracle_action_changes=sum(r['oracle'] != r['stale'] for r in rr),
            adaptive_action_changes=sum(r['adaptive'] != r['stale'] for r in rr),
            positive_true_guidance_gap=sum(r['true_guidance_gap'] > 1e-14 for r in rr),
            mean_true_guidance_gap=float(np.mean([r['true_guidance_gap'] for r in rr])),
            maximum_true_guidance_gap=max(r['true_guidance_gap'] for r in rr)) for p, rr in shadows.items()}
        estimation = {p: dict(mean_by_decision=np.mean(v, axis=0).tolist(),
            mean_last32=float(np.mean(np.asarray(v)[:, -32:])),
            MAE_last32=float(np.mean(np.abs(np.asarray(v)[:, -32:] - float(F(p)))))) for p, v in estimates.items()}
        write(OUT / 'analysis.json', dict(**result, shadow=shadow_summary, estimates=estimation,
            actual_executions=actual, reused_executions=reused, logical_executions=actual+reused,
            exact_O_calls=calls, shadow_O_calls=shadow_count, new_training=False,
            new_training_labels=0, policy_hashes_unchanged=True, seconds=monotonic()-begin, G8_original=False))
        write(OUT / 'decision.json', dict(execution_passed=True, diagnostic_only=True,
            no_online_RL_executed=True, no_automatic_followup_training=True,
            original_G8=False, scope='40 new paired development tapes, one load, stationary pre/post worlds'))
        print(dict(passed=True, seconds=monotonic()-begin, actual=actual, reused=reused, shadow=shadow_summary), flush=True)
    except BaseException as exc:
        write(OUT / 'failure.json', dict(error=repr(exc), actual=actual, reused=reused)); raise
    finally:
        seal(OUT, frozen)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'preflight':
        preflight()
    else:
        main()

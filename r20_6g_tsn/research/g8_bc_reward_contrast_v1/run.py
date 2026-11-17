from pathlib import Path
from time import monotonic
import sys
import numpy as np
import torch
from unittest.mock import patch
from . import core
from .core import BASE, ROOT, OUT, PRE, CONFIG, PROTO, BC, Learner, aligned_signal
from ..g8_three_arm_mvp_v1.core import read, write, sha, parameter_hash, run, mean_metrics
from ..g8_three_arm_mvp_v1.run import bindings as base_bindings, verify, seal
from ..g8_three_arm_mvp_v2.run import scenario
from rl_training.stage8c4n_learning import labels


def bindings():
    frozen = base_bindings()
    for p in (CONFIG, PROTO, BC, BASE / 'artifacts/g8_reward_business_audit_v1/delivery_manifest.json',
              BASE / 'artifacts/g8_three_arm_mvp_v2/delivery_manifest.json',
              BASE / 'artifacts/g8_three_arm_mvp_capacity_v2/analysis.json',
              *sorted(Path(__file__).parent.glob('*.py')), *sorted((BASE / 'research/g8_three_arm_mvp_v2').glob('*.py'))):
        frozen[p.relative_to(ROOT).as_posix()] = sha(p)
    return frozen


def same_optimizer(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    assert sa['param_groups'] == sb['param_groups'] and sa['state'].keys() == sb['state'].keys()
    for index in sa['state']:
        assert sa['state'][index].keys() == sb['state'][index].keys()
        for key, value in sa['state'][index].items():
            assert torch.equal(value, sb['state'][index][key])


def preflight():
    assert not PRE.exists()
    c, frozen = read(CONFIG), bindings()
    write(PRE / 'entry.json', dict(bindings=frozen, common_BC=sha(BC), formal_training=False))
    try:
        old, aligned, parity = [Learner(mode, c) for mode in ('original', 'aligned', 'aligned')]
        assert len({parameter_hash(l.policy) for l in (old, aligned, parity)}) == 1
        assert len({parameter_hash(l.value) for l in (old, aligned, parity)}) == 1
        tape = scenario(c, 'bc_reward_contrast_preflight', 0)
        sim, records, before = run(tape, old)
        second_sim, second_records, second = run(tape, aligned)
        assert all(before[k] == second[k] for k in ('metrics', 'actions', 'packet_outcomes'))
        reward, z, y, time = labels(sim, records)
        oldsignal = reward - z.mean(1) - y[:, time].mean(1)
        _, diag = aligned_signal(sim, c['gamma'], c['accounting_horizon_ticks'])
        assert abs(diag['terminal_business_J'] - before['metrics']['average_excess'] - before['metrics']['time_excess']) < 1e-14
        old_update = old.update(records, sim)
        # Feeding the same signal to the alternative implementation must produce
        # identical weights and Adam moments: the contrast changes reward only.
        with patch.object(core, 'aligned_signal', return_value=(oldsignal, {'parity_check_only': True})):
            parity.update(records, sim)
        assert parameter_hash(old.policy) == parameter_hash(parity.policy)
        assert parameter_hash(old.value) == parameter_hash(parity.value)
        same_optimizer(old.opt, parity.opt)
        same_optimizer(old.vopt, parity.vopt)
        assert torch.equal(old.rng.get_state(), parity.rng.get_state())
        aligned_update = aligned.update(second_records, second_sim)
        write(PRE / 'original_update.json', old_update)
        write(PRE / 'aligned_update.json', aligned_update)
        write(PRE / 'trajectory.json', before)
        write(PRE / 'decision.json', dict(passed=True, same_BC_policy_and_critic=True,
            same_initial_actions=True, fresh_empty_Adam=True, identical_PPO_with_same_signal=True,
            actual_updates_both=True, terminal_business_identity=True,
            discounted_telescoping_error=diag['telescoping_error'], common_policy_hash=sha(BC)))
        print(read(PRE / 'decision.json'), flush=True)
    except BaseException as exc:
        write(PRE / 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        seal(PRE, frozen)


def evaluation(l, tapes, name, ep):
    rows = []
    for index, tape in enumerate(tapes):
        _, _, trace = run(tape, l, greedy=True)
        write(OUT / name / f'evaluation{ep}/tape{index}.json', trace)
        rows.append(trace)
    values = mean_metrics(rows)
    values['business_J'] = values['average_excess'] + values['time_excess']
    return dict(episode=ep, mean=values, tapes=[r['metrics'] for r in rows], policy_hash=parameter_hash(l.policy))


def training():
    assert not OUT.exists()
    assert read(PRE / 'decision.json')['passed']
    verify(read(PRE / 'delivery_manifest.json')['bindings'])
    frozen = bindings()
    frozen[(PRE / 'delivery_manifest.json').relative_to(ROOT).as_posix()] = sha(PRE / 'delivery_manifest.json')
    c = read(CONFIG)
    write(OUT / 'entry.json', dict(bindings=frozen, config=c, BC_source=sha(BC),
        new_teacher_queries=0, policy_steps_per_arm=400, original_G8_passed=False))
    begin = monotonic()
    def clock():
        if monotonic() - begin > c['wall_seconds']:
            raise TimeoutError('whole fixed diagnostic wall limit')
    try:
        train = [scenario(c, 'bc_reward_contrast_train', i) for i in range(100)]
        tapes = [scenario(c, 'bc_reward_contrast_evaluation', i) for i in range(10)]
        write(OUT / 'development_tapes.json', dict(training=train, evaluation=tapes,
              independent_confirmation=False, new_development_TB_phases=True))
        reference = Learner('original', c)
        baseline = evaluation(reference, tapes, 'BC_reference', 0)
        learners = {mode: Learner(mode, c) for mode in ('original', 'aligned')}
        assert len({parameter_hash(l.policy) for l in learners.values()}) == 1
        assert len({parameter_hash(l.value) for l in learners.values()}) == 1
        curves = {}
        for name, l in learners.items():
            curves[name] = []
            l.save(OUT / name / 'checkpoint0.pt', 0)
            initial = evaluation(l, tapes, name, 0)
            assert initial['mean'] == baseline['mean'] and initial['policy_hash'] == baseline['policy_hash']
            curves[name].append(initial)
            for episode, tape in enumerate(train, 1):
                clock()
                sim, records, trace = run(tape, l)
                update = l.update(records, sim)
                if name == 'aligned':
                    assert abs(update['signal_diagnostics']['terminal_business_J'] -
                               trace['metrics']['average_excess'] - trace['metrics']['time_excess']) < 1e-14
                write(OUT / name / 'training' / f'episode{episode}.json', dict(episode=episode, update=update, trajectory=trace))
                if episode in c['checkpoints']:
                    l.save(OUT / name / f'checkpoint{episode}.pt', episode)
                    value = evaluation(l, tapes, name, episode)
                    curves[name].append(value)
                    print(dict(arm=name, checkpoint=episode, development_mean=value['mean'],
                               seconds=monotonic() - begin), flush=True)
                elif episode % 10 == 0:
                    print(dict(arm=name, episode=episode, seconds=monotonic() - begin), flush=True)
            assert l.policy_steps == l.value_steps == 400 and l.teacher_exposures == 0
        result = dict(completed=True, curves=curves, frozen_BC_reference=baseline,
            additional_policy_updates_per_arm=400, own_training_decisions_per_arm=12800,
            common_BC_prior_teacher_decisions=12800, common_BC_prior_policy_steps=400,
            new_teacher_queries=0, student_O_calls=0, SLSQP_calls=0,
            development_only=True, independent_calibration=False, original_G8_passed=False,
            seconds=monotonic() - begin)
        write(OUT / 'analysis.json', result)
        write(OUT / 'decision.json', dict(execution_passed=True, completed_arms=2,
            reward_factor_only=True, scientific_conclusion_pending_review=True, G8_original=False))
        print(dict(final={a: r[-1]['mean'] for a,r in curves.items()},
                   BC_reference=baseline['mean'], seconds=result['seconds']), flush=True)
    except BaseException as exc:
        write(OUT / 'failure.json', dict(error=repr(exc), seconds=monotonic() - begin))
        raise
    finally:
        seal(OUT, frozen)


if __name__ == '__main__':
    torch.set_num_threads(1)
    if sys.argv[1:] == ['--preflight']:
        preflight()
    elif sys.argv[1:] == ['--train']:
        training()
    else:
        raise ValueError('choose --preflight or --train')

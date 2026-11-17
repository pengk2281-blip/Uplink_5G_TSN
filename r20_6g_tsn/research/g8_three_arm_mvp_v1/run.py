from dataclasses import replace
from pathlib import Path
from time import monotonic
import sys
import numpy as np
import torch
from .core import BASE, ROOT, OUT, PRE, CONFIG, PROTO, read, write, sha, plain
from .core import Learner, scenario, run, numerical, pack, parameter_hash, mean_metrics


def bindings():
    files = [CONFIG, PROTO, BASE / 'docs/G8_THREE_ARM_MVP_ASSESSMENT_20261014.md',
             BASE / 'configs/stage8c3c.json', BASE / 'configs/study_profile.json',
             BASE / 'configs/migration_profile.json', BASE / 'parameters.py',
             ROOT / 'rl_training/stage8c4n_learning.py', ROOT / 'rl_training/stage8c4_runtime.py']
    for folder in ('model', 'structured_rl', 'adapters', 'baselines', 'g2_models',
                   'research/g8_three_arm_mvp_v1', 'research/g8_relation_table_v1',
                   'research/g8_relation_table_v1_1', 'research/stage8c4n',
                   'research/stage8c4h', 'research/stage8c4j', 'research/stage8c4g'):
        files.extend((BASE / folder).rglob('*.py'))
    files.append(BASE / 'research/stage8c4/common.py')
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(files))}


def verify(frozen):
    assert all(sha(ROOT / name) == expected for name, expected in frozen.items()), 'frozen source changed'


def seal(folder, frozen):
    verify(frozen)
    owned = {p.relative_to(ROOT).as_posix(): sha(p) for p in folder.rglob('*')
             if p.is_file() and p.name != 'delivery_manifest.json'}
    write(folder / 'delivery_manifest.json', dict(bindings={**frozen, **owned}, external={},
                                                development_only=True, G8_original=False))


def preflight():
    assert not PRE.exists(), 'preflight evidence already exists'
    c = read(CONFIG)
    frozen = bindings()
    write(PRE / 'entry.json', dict(bindings=frozen, classification='development interface check only'))
    begin = monotonic()
    try:
        learners = {arm: Learner(arm, c) for arm in ('A', 'B', 'C')}
        hashes = {arm: parameter_hash(l.policy) for arm, l in learners.items()}
        assert len(set(hashes.values())) == 1
        assert all(sum(p.numel() for p in l.policy.parameters()) == 4529 for l in learners.values())
        s = scenario(c, 'preflight', 0)
        sims, records, traces = {}, {}, {}
        for arm in ('A', 'B'):
            sims[arm], records[arm], traces[arm] = run(s, learners[arm])
            write(PRE / f'{arm}_trajectory.json', traces[arm])
        ts, tr, tt = run(s, teacher=True)
        write(PRE / 'teacher_trajectory.json', tt)
        assert traces['A']['actions'] == traces['B']['actions']
        assert traces['A']['metrics'] == traces['B']['metrics']
        assert traces['A']['cross_flow_competition'] > 0
        assert 0 < traces['A']['metrics']['on_time_ratio'] < 1
        assert traces['A']['nonzero_Z_decisions'] > 0
        # Synthetic public DTO perturbation checks an input interface, not an
        # additional business trajectory or independent scientific confirmation.
        r = records['A'][0]
        model = sims['A'].config
        changed = replace(r['obs'], flows=tuple(replace(v, Z=v.Z + 10,
            Y=v.Y + v.contract.period if v.Y is not None else None,
            N=v.N + 100, M=v.M + 50) for v in r['obs'].flows))
        a, _ = numerical(model, r['obs'], r['ctx'], 'A')
        aa, _ = numerical(model, changed, r['ctx'], 'A')
        b, _ = numerical(model, r['obs'], r['ctx'], 'B')
        bb, _ = numerical(model, changed, r['ctx'], 'B')
        assert all(np.array_equal(a[k], aa[k]) for k in a)
        assert any(not np.array_equal(b[k], bb[k]) for k in b)
        for arm in ('A', 'B'):
            for row in records[arm]:
                n = len(row['view'].actions)
                assert row['table']['mask'][:n].all() and not row['table']['mask'][n:].any()
            write(PRE / f'{arm}_update.json', learners[arm].update(records[arm], sims[arm]))
        demo = dict(data=pack([r['table'] for r in tr]), target=torch.tensor([r['target'] for r in tr]))
        write(PRE / 'C_update.json', learners['C'].update(demos=demo, selected=torch.arange(len(tr))))
        for arm, l in learners.items():
            l.save(PRE / f'{arm}_after.pt', 1)
        write(PRE / 'decision.json', dict(passed=True, initial_policy_hash=hashes['A'],
            identical_initial_actions=True, A_debt_input_invariance=True, B_debt_input_sensitive=True,
            physical_mask_only=True, ordinary_updates_actual=True, source_decisions=len(tr),
            teacher_seconds=tt['seconds'], student_seconds=traces['A']['seconds'],
            seconds=monotonic() - begin, independent_confirmation=False))
        print(read(PRE / 'decision.json'), flush=True)
    except BaseException as exc:
        write(PRE / 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        seal(PRE, frozen)


def evaluation(learner, tapes, episode):
    rows = []
    for index, tape in enumerate(tapes):
        _, _, trace = run(tape, learner, greedy=True)
        write(OUT / learner.arm / f'evaluation{episode}/tape{index}.json', trace)
        rows.append(trace)
    return dict(episode=episode, mean=mean_metrics(rows),
                tapes=[r['metrics'] for r in rows], policy_hash=parameter_hash(learner.policy))


def training():
    assert not OUT.exists(), 'one frozen trial; never overwrite or select a restart'
    pre = read(PRE / 'decision.json')
    assert pre['passed']
    premanifest = read(PRE / 'delivery_manifest.json')
    verify(premanifest['bindings'])
    c = read(CONFIG)
    frozen = bindings()
    frozen[(PRE / 'delivery_manifest.json').relative_to(ROOT).as_posix()] = sha(PRE / 'delivery_manifest.json')
    write(OUT / 'entry.json', dict(bindings=frozen, config=c, authorisation='user: 按建议执行三臂实验',
        development_only=True, certification_access=False, SLSQP_calls=0, per_state_protection=False,
        rollback=False, registered_arms=['A', 'B', 'C'], torch_version=torch.__version__,
        numpy_version=np.__version__, python_version=sys.version))
    begin = monotonic()
    def clock():
        if monotonic() - begin > c['wall_seconds']:
            raise TimeoutError('registered whole MVP wall-time cap; no partial success')
    try:
        train = [scenario(c, 'train', i) for i in range(c['episodes'])]
        tapes = [scenario(c, 'evaluation', i) for i in range(c['evaluation_episodes'])]
        write(OUT / 'development_tapes.json', dict(training=train, evaluation=tapes))
        demo_rows, targets, teacher_train = [], [], []
        for episode, tape in enumerate(train):
            clock()
            _, records, trace = run(tape, teacher=True)
            demo_rows.extend(r['table'] for r in records)
            targets.extend(r['target'] for r in records)
            teacher_train.append(trace)
            write(OUT / 'teacher/training' / f'episode{episode}.json', trace)
            if (episode + 1) % 10 == 0:
                print(dict(phase='static_teacher_collection', episode=episode + 1,
                           seconds=monotonic() - begin), flush=True)
        demos = dict(data=pack(demo_rows), target=torch.tensor(targets))
        del demo_rows
        np.savez_compressed(OUT / 'static_teacher_data.npz',
            **{k: v.numpy() for k, v in demos['data'].items()}, target=demos['target'].numpy())
        reference, holdout_rows, holdout_targets = [], [], []
        for index, tape in enumerate(tapes):
            clock()
            _, records, trace = run(tape, teacher=True)
            write(OUT / 'teacher/evaluation' / f'tape{index}.json', trace)
            reference.append(trace)
            holdout_rows.extend(r['table'] for r in records)
            holdout_targets.extend(r['target'] for r in records)
        holdout = dict(data=pack(holdout_rows), target=torch.tensor(holdout_targets))
        learners = {arm: Learner(arm, c) for arm in ('A', 'B', 'C')}
        assert len({parameter_hash(l.policy) for l in learners.values()}) == 1
        curves, final_training = {}, {}
        n = 2 * c['calendar_cycles']
        assert len(targets) == c['episodes'] * n
        demo_order = torch.randperm(len(targets), generator=torch.Generator().manual_seed(c['seed'] + 840402))
        for arm, learner in learners.items():
            curves[arm] = []
            learner.save(OUT / arm / 'checkpoint0.pt', 0)
            curves[arm].append(evaluation(learner, tapes, 0))
            for episode in range(c['episodes']):
                clock()
                if arm == 'C':
                    selected = demo_order[episode * n:(episode + 1) * n]
                    update = learner.update(demos=demos, selected=selected)
                    row = dict(round=episode + 1, update=update,
                               independent_new_environment_samples=0, static_teacher_rows=n)
                else:
                    sim, records, trace = run(train[episode], learner)
                    update = learner.update(records, sim)
                    row = dict(episode=episode + 1, update=update, trajectory=trace)
                write(OUT / arm / 'training' / f'episode{episode + 1}.json', row)
                if episode + 1 in c['checkpoints']:
                    learner.save(OUT / arm / f'checkpoint{episode + 1}.pt', episode + 1)
                    value = evaluation(learner, tapes, episode + 1)
                    curves[arm].append(value)
                    print(dict(arm=arm, checkpoint=episode + 1, development_mean=value['mean'],
                               seconds=monotonic() - begin), flush=True)
                elif (episode + 1) % 10 == 0:
                    print(dict(arm=arm, episode=episode + 1, seconds=monotonic() - begin), flush=True)
            final_training[arm] = dict(policy_steps=learner.policy_steps, value_steps=learner.value_steps,
                teacher_exposures=learner.teacher_exposures,
                own_training_decisions=c['episodes'] * n if arm != 'C' else 0,
                teacher_collection_decisions=c['episodes'] * n if arm == 'C' else 0)
        assert len({v['policy_steps'] for v in final_training.values()}) == 1
        with torch.no_grad():
            accuracies = {}
            for label, dataset in (('static_train', demos), ('development_teacher_evaluation', holdout)):
                total, correct, loss = 0, 0, 0.
                for first in range(0, len(dataset['target']), 64):
                    data = {k: v[first:first + 64] for k, v in dataset['data'].items()}
                    target = dataset['target'][first:first + 64]
                    logits = learners['C'].policy(data)
                    correct += int((logits.argmax(-1) == target).sum())
                    loss += float(torch.nn.functional.cross_entropy(logits, target, reduction='sum'))
                    total += len(target)
                accuracies[label] = dict(rows=total, target_accuracy=correct / total, CE=loss / total)
        analysis = dict(completed=True, arms=curves, teacher_reference=mean_metrics(reference),
                        budgets=final_training, C_teacher_fit=accuracies,
                        teacher_collection_O_calls=sum(r['exact_O_calls'] for r in teacher_train),
                        teacher_reference_O_calls=sum(r['exact_O_calls'] for r in reference),
                        student_O_calls=0, SLSQP_calls=0, seconds=monotonic() - begin,
                        development_only=True, independent_calibration=False, G8_original=False)
        write(OUT / 'analysis.json', analysis)
        write(OUT / 'decision.json', dict(execution_passed=True, completed_arms=3,
              completed_training_episodes_per_RL_arm=100, completed_BC_rounds=100,
              original_G8_passed=False, scientific_direction_pending_review=True))
        verify(frozen)
        print(dict(completed=True, final={a: v[-1]['mean'] for a, v in curves.items()},
                   teacher=analysis['teacher_reference'], seconds=analysis['seconds']), flush=True)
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
        raise ValueError('choose --preflight or --train explicitly')

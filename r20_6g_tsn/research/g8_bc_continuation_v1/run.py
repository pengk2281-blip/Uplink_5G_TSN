from pathlib import Path
from time import monotonic
from unittest.mock import patch
import hashlib
import numpy as np
import torch
from ..g8_three_arm_mvp_v1 import core
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha, plain, parameter_hash, pack, Learner
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_three_arm_mvp_review_v1.run import independent, KEYS
from ..g8_bc_reward_contrast_v1.core import BC, CONFIG
from ..stage8c4n.runtime import teacher_label
from ..stage8c4h.runtime import rule_action
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ...structured_rl.opportunity import JointOpportunity
from ...baselines.base_scheduler import choose

OUT = BASE / 'artifacts/g8_bc_continuation_v1'
SOURCE = BASE / 'artifacts/g8_bc_reward_contrast_v1'
RECHECK = BASE / 'artifacts/g8_bc_reward_recheck_v1'
PROTO = BASE / 'docs/G8_BC_CONTINUATION_V1_PROTOCOL.md'
SEMANTIC = ('action_ids', 'legal_mask', 'flow_ids', 'X', 'U', 'delta_X', 'delta_U',
            'H', 'time_masks', 'pending_packet_ids')


class ForcedScheduler:
    name = 'Archived PPO action replay; no policy or teacher choice'
    def __init__(self, observer, model, trace):
        self.observer, self.model, self.trace = observer, model, trace
        self.records, self.exact_calls = [], 0

    def select(self, ctx):
        obs = self.observer.refresh(ctx)
        table, view = core.numerical(self.model, obs, ctx, 'B')
        action = self.trace['actions'][len(self.records)]
        idx = action['action_index']
        assert ctx.tick == action['tick'] and view.actions[idx] == action['action']
        assert table['mask'][idx]
        assert table['mask'][:len(view.actions)].all() and not table['mask'][len(view.actions):].any()
        self.records.append(dict(obs=obs, ctx=ctx, view=view, table=table,
            action_index=idx, logp=action['logp'], target=None))
        return choose(ctx, next((p for p in ctx.candidates if p.packet_id == action['action']), None), self.name)


def replay(tape, old):
    with patch.object(core, 'Scheduler', lambda observer, model, *a: ForcedScheduler(observer, model, old)):
        sim, records, trace = core.run(tape)
    for key in ('scenario_id', 'metrics', 'actions', 'packet_outcomes', 'decisions', 'exact_O_calls',
                'full_FLUSH', 'multiple_physical_decisions', 'cross_flow_competition',
                'nonzero_Z_decisions', 'nonzero_Y_decisions'):
        assert trace[key] == old[key], f'archived trajectory mismatch: {key}'
    independent(trace)
    return sim, records, trace


def paired(a, b):
    answer = {}
    for key in (*KEYS, 'business_J'):
        delta = [x[key] - y[key] for x, y in zip(a, b)]
        answer[key] = dict(mean=float(np.mean(delta)), min=min(delta), max=max(delta),
            positive=sum(d > 1e-14 for d in delta), negative=sum(d < -1e-14 for d in delta),
            equal=sum(abs(d) <= 1e-14 for d in delta))
    return answer


def values(trace):
    v, _ = independent(trace)
    v['business_J'] = v['average_excess'] + v['time_excess']
    return v


def main():
    assert not OUT.exists()
    parent = read(RECHECK / 'delivery_manifest.json')
    verify(parent['bindings'])
    frozen = dict(parent['bindings'])
    for path in (RECHECK / 'delivery_manifest.json', PROTO, *sorted(Path(__file__).parent.glob('*.py'))):
        frozen[path.relative_to(ROOT).as_posix()] = sha(path)
    c = read(CONFIG)
    write(OUT / 'entry.json', dict(bindings=frozen, protocol=sha(PROTO), config=c,
        source_BC=sha(BC), source_actions='aligned training episodes1..100',
        additional_states=12800, policy_updates=400, sample_exposures=25600,
        checkpoints=[0,25,50,75,100], evaluated_checkpoints=[50,100], main_checkpoint=100,
        teacher_labels=12800, data_scope='previously used development; no calibration/confirmation',
        wall_seconds=1800, G8_original=False))
    begin = monotonic()
    costs = dict(replay=0., teacher=0., reference_teacher=0., training=0., evaluation=0.)
    reference_calls, teacher_calls = 0, 0
    try:
        tapes = read(SOURCE / 'development_tapes.json')['training']
        eval_tapes = read(RECHECK / 'development_tapes.json')
        assert len(tapes) == len(eval_tapes) == 100
        write(OUT / 'development_tapes.json', dict(training=tapes, evaluation=eval_tapes))
        learner = Learner('C', c)
        learner.policy.load_state_dict(torch.load(BC, map_location='cpu', weights_only=True)['policy'])
        assert not learner.opt.state and learner.value is None
        initial = parameter_hash(learner.policy)
        rl0 = Learner('B', c)
        rl0.policy.load_state_dict(torch.load(SOURCE / 'aligned/checkpoint0.pt', map_location='cpu', weights_only=True)['policy'])
        assert initial == parameter_hash(rl0.policy)
        expected_rng = torch.Generator().manual_seed(c['seed'] + 840400)
        learner.save(OUT / 'checkpoint0.pt', 0)
        for ep, tape in enumerate(tapes, 1):
            assert monotonic() - begin <= 1800
            old = read(SOURCE / 'aligned/training' / f'episode{ep}.json')['trajectory']
            start = monotonic()
            sim, records, trace = replay(tape, old)
            costs['replay'] += monotonic() - start
            calc, ref = OptimizedJointOpportunity(sim.config), JointOpportunity(sim.config)
            indices = {0, max(range(128), key=lambda i: len(records[i]['ctx'].candidates))}
            targets, references = [], []
            for i, r in enumerate(records):
                start = monotonic()
                target, _, _, _, opportunity = teacher_label(sim.config, r['obs'], r['ctx'], r['view'], calc)
                costs['teacher'] += monotonic() - start
                teacher_calls += 1
                assert r['table']['mask'][target] and r['view'].h_mask[target]
                targets.append(target)
                if i in indices:
                    start = monotonic()
                    independent_O = ref.calculate(r['obs'], r['ctx'])
                    assert all(getattr(opportunity, k) == getattr(independent_O, k) for k in SEMANTIC)
                    assert rule_action('B4', r['obs'], independent_O, r['ctx']) == r['view'].actions[target]
                    reference_calls += 1
                    costs['reference_teacher'] += monotonic() - start
                    references.append(dict(row=i, semantic_fields=list(SEMANTIC), target=target))
            data = pack([r['table'] for r in records])
            dataset = OUT / 'data' / f'episode{ep}.npz'
            dataset.parent.mkdir(parents=True, exist_ok=True)
            with dataset.open('xb') as stream:
                np.savez_compressed(stream, **{k: v.numpy() for k,v in data.items()}, target=np.asarray(targets))
            orders = [torch.randperm(128, generator=expected_rng) for _ in range(2)]
            start = monotonic()
            update = learner.update(demos=dict(data=data, target=torch.tensor(targets)), selected=torch.arange(128))
            costs['training'] += monotonic() - start
            assert torch.equal(learner.rng.get_state(), expected_rng.get_state())
            assert learner.policy_steps == ep * 4 and learner.teacher_exposures == ep * 256
            assert not update['reward_used'] and update['teacher_used'] and learner.value_steps == 0
            write(OUT / 'training' / f'episode{ep}.json', dict(episode=ep, update=update,
                trajectory=trace, archived_logp_not_independently_reconstructed=True,
                replay_semantics_verified=True, dataset_hash=sha(dataset),
                teacher_targets=targets, independent_reference=references,
                permutation_hashes=[hashlib.sha256(o.numpy().tobytes()).hexdigest() for o in orders]))
            if ep in c['checkpoints']:
                learner.save(OUT / f'checkpoint{ep}.pt', ep)
                rl = torch.load(SOURCE / 'aligned' / f'checkpoint{ep}.pt', map_location='cpu', weights_only=True)
                assert torch.equal(rl['rng'], learner.rng.get_state())
            if ep % 25 == 0:
                print(dict(training_episode=ep, teacher_calls=teacher_calls, costs=costs, seconds=monotonic()-begin), flush=True)
        assert teacher_calls == 12800 and learner.policy_steps == 400
        rows = {name: [values(read(RECHECK / name / f'tape{i}.json')) for i in range(100)]
                for name in ('BC', 'aligned50', 'aligned100')}
        for ep in (50, 100):
            name = f'continuedBC{ep}'
            snapshot = torch.load(OUT / f'checkpoint{ep}.pt', map_location='cpu', weights_only=True)
            evaluator = Learner('C', c)
            evaluator.policy.load_state_dict(snapshot['policy'])
            anchor = parameter_hash(evaluator.policy)
            rows[name] = []
            start = monotonic()
            for i, tape in enumerate(eval_tapes):
                assert monotonic() - begin <= 1800
                _, _, trace = core.run(tape, evaluator, greedy=True)
                assert trace['exact_O_calls'] == 0
                write(OUT / name / f'tape{i}.json', trace)
                rows[name].append(values(trace))
                if (i+1) % 25 == 0:
                    print(dict(evaluation=name, tapes=i+1, seconds=monotonic()-begin), flush=True)
            costs['evaluation'] += monotonic() - start
            assert parameter_hash(evaluator.policy) == anchor and evaluator.policy_steps == 0
        means = {name: {key: float(np.mean([v[key] for v in rr])) for key in (*KEYS, 'business_J')}
                 for name,rr in rows.items()}
        pairs = {f'{a}_minus_{b}': paired(rows[a], rows[b]) for a,b in (
            ('aligned100','continuedBC100'), ('aligned50','continuedBC50'),
            ('continuedBC100','BC'), ('continuedBC50','BC'))}
        write(OUT / 'analysis.json', dict(means=means, paired=pairs, paired_values=rows,
            costs_seconds=costs, seconds=monotonic()-begin, teacher_labels=teacher_calls,
            independent_teacher_reference_calls=reference_calls, replay_decisions=12800,
            policy_steps=400, teacher_exposures=25600, value_steps=0,
            all_replays_verified=True, all_checkpoint_permutation_rng_match=True,
            state_and_policy_update_budget_matched=True, total_compute_or_supervision_matched=False,
            G8_original=False))
        write(OUT / 'decision.json', dict(execution_passed=True, G8_original=False,
            RL_necessity_certified=False,
            main_RL_J_better=means['aligned100']['business_J'] < means['continuedBC100']['business_J'] - 1e-14,
            diagnostic_RL_J_better=means['aligned50']['business_J'] < means['continuedBC50']['business_J'] - 1e-14))
        print(dict(means=means, paired=pairs, costs_seconds=costs), flush=True)
    except BaseException as exc:
        write(OUT / 'failure.json', dict(error=repr(exc)))
        raise
    finally:
        seal(OUT, frozen)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()

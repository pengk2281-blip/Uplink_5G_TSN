"""One cumulative P1 execution. No resume, automatic retry, or outcome tuning."""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from threading import RLock, Timer
from time import monotonic
import hashlib
import json
import os
import sys
import traceback

import numpy as np
import torch

from . import core
from .core import BASE, ROOT, engine, Learner
from ..g8_three_arm_mvp_v2.run import scenario

OUT = BASE / 'artifacts/g8_thesis_representation_p1_v1'
SPEC = BASE / 'configs/g8_thesis_representation_p1_frozen_20261016.json'


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    return engine.plain(value)


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(plain(value), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def overwrite(path, value):
    path = Path(path); temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


class Budget:
    def __init__(self, spec):
        self.start = monotonic(); self.start_utc = utc(); self.spec = spec
        self.started = self.completed = self.failed = self.queries = 0
        self.by_category = Counter(); self.ids = set(); self.active = None
        self.lock = RLock(); self.finished = False
        self.ledger = (OUT / 'executions.jsonl').open('x', encoding='utf-8', buffering=1)
        self.timer = Timer(spec['budget']['wall_seconds'], self.timeout)
        self.timer.daemon = True; self.timer.start()
        self.status()

    def snapshot(self):
        return dict(pid=os.getpid(), start_utc=self.start_utc, now_utc=utc(),
                    elapsed_seconds=monotonic() - self.start, started=self.started,
                    completed=self.completed, failed=self.failed, teacher_queries=self.queries,
                    by_category=dict(self.by_category), active=self.active,
                    cap_starts=2200, cap_seconds=5400)

    def status(self):
        with self.lock:
            overwrite(OUT / 'budget.json', self.snapshot())

    def check(self):
        assert monotonic() - self.start < 5400, 'cumulative 90-minute cap'

    def timeout(self):
        with self.lock:
            if self.finished:
                return
            write(OUT / 'watchdog_stop.json', dict(reason='90_minute_hard_cap',
                  incomplete_charged=bool(self.active), budget=self.snapshot()))
            self.ledger.flush()
        print('STOP: 90-minute hard cap; incomplete path charged.', flush=True)
        os._exit(124)

    def teacher_query(self):
        with self.lock:
            self.check()
            assert self.queries < 8320, 'registered teacher query cap'
            self.queries += 1

    def begin(self, job, category):
        with self.lock:
            self.check()
            assert self.active is None and job not in self.ids
            assert self.started < 2200 and self.started < 2188, 'registered execution stop'
            assert self.by_category[category] < self.spec['budget']['items'][category]
            self.ids.add(job); self.started += 1; self.by_category[category] += 1
            self.active = dict(id=job, category=category, start_elapsed=monotonic() - self.start)
            self.ledger.write(json.dumps(dict(event='start', ordinal=self.started, **self.active)) + '\n')
            self.status()

    def end(self, success):
        with self.lock:
            assert self.active is not None
            self.completed += int(success); self.failed += int(not success)
            self.ledger.write(json.dumps(dict(event='complete' if success else 'failed',
                end_elapsed=monotonic() - self.start, **self.active)) + '\n')
            self.active = None; self.status()

    def finish(self):
        with self.lock:
            self.finished = True; self.timer.cancel(); self.status(); self.ledger.close()


def checkpoint(learner, folder, episode):
    p = folder / f'checkpoint{episode}.pt'; assert not p.exists(); p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(schema='G8-THESIS-REPRESENTATION-P1-v1', arm=learner.arm,
        seed=learner.config['seed'], episode=episode, policy=learner.policy.state_dict(),
        value=learner.value.state_dict() if learner.value is not None else None,
        optimizer=learner.opt.state_dict(), value_optimizer=learner.vopt.state_dict() if learner.vopt else None,
        rng=learner.rng.get_state(), action_rng=learner.action_rng.get_state(),
        policy_steps=learner.policy_steps, value_steps=learner.value_steps,
        teacher_exposures=learner.teacher_exposures, config=learner.config), p)
    return dict(path=p.relative_to(ROOT).as_posix(), checkpoint_sha256=sha(p),
                policy_hash=engine.parameter_hash(learner.policy))


def content_hash(tape):
    values = {k: tape[k] for k in ('contracts', 'packets', 'private_TB_outcomes', 'horizon_ticks')}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def archive_dataset(path, tables, targets):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = core.dataset(tables, targets)
    with path.open('xb') as f:
        np.savez_compressed(f, **{k: v.numpy() for k, v in data['data'].items()},
                            target=data['target'].numpy())
    return data


def initial_input_checks(models, records, model):
    counts = core.audit_inputs(model, records, 'V', full=True)
    with torch.no_grad():
        for r in records:
            logits = []
            for arm in ('A0', 'S', 'V'):
                data, _ = core.numerical(model, r['obs'], r['ctx'], arm)
                logits.append(models[42, arm].policy(engine.pack([data]))[0])
            assert torch.equal(logits[0], logits[1]) and torch.equal(logits[1], logits[2])
    assert counts['S_V_different_states'] > 0, 'technical tape provides no treatment variation'
    return counts


def main():
    assert sys.argv[1:] == ['--execute'], 'explicit --execute required'
    assert not OUT.exists(), 'one execution only; no restart/resume'
    spec = json.loads(SPEC.read_text(encoding='utf-8'))
    assert sum(spec['budget']['items'].values()) == 2188
    for p, digest in spec['source_bindings_sha256'].items():
        assert sha(ROOT / p) == digest, ('bound source changed', p)
    own = {p.relative_to(ROOT).as_posix(): sha(p) for p in Path(__file__).parent.glob('*.py')}
    frozen_spec_hash = sha(SPEC)
    OUT.mkdir(parents=True)
    budget = Budget(spec)
    records_index = []
    try:
        torch.set_num_threads(1)
        write(OUT / 'entry.json', dict(pid=os.getpid(), created_utc=utc(),
            authorization='User explicitly authorized frozen P1: 2188 planned,2200 starts,90 minutes, failures charged',
            frozen_spec_sha256=frozen_spec_hash, source_bindings=spec['source_bindings_sha256'],
            runner_bindings=own, preparation_reference_utc='2026-10-16T09:13:52+00:00',
            manual_implementation_preparation_excluded_from_compute_clock=True,
            BC_arithmetic_erratum=dict(old_text='5 full4096 passes+512=20992,328 updates, inconsistent',
                governing_frozen_requirements='400 updates x64=25600 exposures',
                implemented='6 full4096 passes+1024=25600,400 updates',
                correction_before_any_environment_start=True, frozen_file_unchanged=True),
            G8_original=False,G8_claims_closure=True,old_branches_stopped=True))
        print(json.dumps(dict(stage='execution_started',pid=os.getpid(),budget=budget.snapshot())),flush=True)
        cfg = dict(spec['learning']['PPO'], environment_seed=spec['data']['environment_seed'],
                   calendar_cycles=64, accounting_horizon_ticks=1966080)
        seeds = (42, 43, 44); arms = ('A0', 'S', 'V')
        models = {(s, a): Learner(a, dict(cfg, seed=s)) for s in seeds for a in (*arms, 'C')}
        initial_hashes = {}
        for seed in seeds:
            assert len({engine.parameter_hash(models[seed, a].policy) for a in (*arms, 'C')}) == 1
            assert len({engine.parameter_hash(models[seed, a].value) for a in arms}) == 1
            for arm in (*arms, 'C'):
                l = models[seed, arm]
                assert l.policy.mode == 'public_table' and sum(p.numel() for p in l.policy.parameters()) == 4529
                assert not l.opt.state
                if arm != 'C':
                    assert sum(p.numel() for p in l.value.parameters()) == 3665 and not l.vopt.state
                initial_hashes[f'{seed}/{arm}'] = checkpoint(l, OUT / f'models/{seed}/{arm}', 0)
        write(OUT / 'initial_weights.json', initial_hashes)

        def execute(job, category, tape, learner=None, kind='student', greedy=False, full_audit=False,
                    metadata=None, capture=False):
            budget.begin(job, category)
            try:
                before = engine.parameter_hash(learner.policy) if learner is not None else None
                sim, rr, trace = core.run(tape, learner, kind, budget, cfg, greedy, full_audit)
                if learner is not None:
                    assert engine.parameter_hash(learner.policy) == before
                trace['job'] = job
                write(OUT / 'runs' / (job + '.json'), trace)
                meta = dict(metadata or {})
                records_index.append(dict(job=job, category=category, **meta, values=trace['values']))
            except BaseException:
                budget.end(False)
                raise
            budget.end(True)
            if capture:
                return sim, rr, trace
            return trace

        technical = scenario(cfg, spec['data']['phases']['technical'], 0)
        write(OUT / 'private_tapes/technical.json', [technical])
        sv, rv, tv = execute('technical/V', 'technical', technical, models[42, 'V'],
                             greedy=True, full_audit=True, capture=True)
        gate_inputs = initial_input_checks(models, rv, sv.config)
        sa, ra, ta = execute('technical/A0', 'technical', technical, models[42, 'A0'],
                             greedy=True, full_audit=True, capture=True)
        assert all(tv[k] == ta[k] for k in ('actions', 'packet_outcomes', 'metrics'))
        execute('technical/teacher', 'technical', technical, kind='teacher', full_audit=True)
        execute('technical/recent', 'technical', technical, kind='recent')
        write(OUT / 'technical_gate.json', dict(passed=True, complete_executions=4,
            common_initialization=True, only_registered_fields_differ=True,
            canonical_ordering_invariant=True, S_exact_released_totals=True,
            V_matches_historical_input=True, identical_initial_logits_and_trajectory=True,
            teacher_recent_public_integration=True, full_FLUSH_and_public_terminal_costs=True,
            terminal_time_channel_retained=True, input_counts=gate_inputs, budget=budget.snapshot()))
        del sv, rv, tv, sa, ra, ta
        print(json.dumps(dict(stage='technical_gate', passed=True, budget=budget.snapshot())), flush=True)

        train = [scenario(cfg, spec['data']['phases']['training'], i) for i in range(100)]
        demo_tapes = [scenario(cfg, spec['data']['phases']['demonstrations'], i) for i in range(32)]
        write(OUT / 'private_tapes/training.json', train)
        write(OUT / 'private_tapes/demonstrations.json', demo_tapes)
        partition_sets = {name: {content_hash(x) for x in values} for name, values in
                          (('technical', [technical]), ('training', train), ('demo', demo_tapes))}
        assert len(partition_sets['training']) == 100 and len(partition_sets['demo']) == 32
        assert not partition_sets['training'] & partition_sets['demo']
        assert not partition_sets['technical'] & (partition_sets['training'] | partition_sets['demo'])

        tables, targets = [], []
        for i, tape in enumerate(demo_tapes):
            sim, rr, trace = execute(f'demo/{i}', 'teacher_demonstrations', tape,
                                     kind='teacher', capture=True)
            tables.extend(r['table'] for r in rr); targets.extend(r['target'] for r in rr)
        demos = archive_dataset(OUT / 'demonstrations.npz', tables, targets)
        assert len(targets) == 4096
        del tables, targets, sim, rr, trace
        gate16 = {}
        for ep in range(1, 101):
            for seed in seeds:
                for arm in arms:
                    l = models[seed, arm]
                    sim, rr, trace = execute(f'train/{seed}/{arm}/{ep}', 'RL_training', train[ep - 1], l,
                                             full_audit=ep <= 16, capture=True,
                                             metadata=dict(seed=seed,arm=arm,episode=ep))
                    budget.check(); update = l.update(rr, sim)
                    assert update['before'] != update['after']
                    assert update['policy_steps'] == ep * 4 and update['value_steps'] == ep * 4
                    assert abs(update['signal_diagnostics']['terminal_business_J'] - trace['values']['J']) < 1e-14
                    write(OUT / f'updates/{seed}/{arm}/episode{ep}.json', update)
                    if ep in (16, 100):
                        checkpoint(l, OUT / f'models/{seed}/{arm}', ep)
                    if ep == 16:
                        gate16[f'{seed}/{arm}'] = dict(passed=True, actor_steps=l.policy_steps,
                            critic_steps=l.value_steps, actual_updates=True,
                            last_input_checks=trace['input_checks'], finite=True)
                    del sim, rr, trace
            if ep == 16:
                assert len(gate16) == 9 and budget.by_category['RL_training'] == 144
                write(OUT / 'technical16_gate.json', dict(passed=True, models=gate16,
                    early_gain_required=False, no_hyperparameter_change=True, budget=budget.snapshot()))
                print(json.dumps(dict(stage='all_models_16', passed=True, budget=budget.snapshot())), flush=True)
            elif ep in (25, 50, 75, 100):
                print(json.dumps(dict(stage='RL_training', all_models_episode=ep,
                                      budget=budget.snapshot())), flush=True)

        bc_updates = {}
        for seed in seeds:
            budget.check(); l = models[seed, 'C']
            bc_updates[str(seed)] = core.bc_train(l, demos, budget)
            checkpoint(l, OUT / f'models/{seed}/C', 100)
        write(OUT / 'BC_updates.json', bc_updates)
        sealed = {f'{s}/{a}': dict(policy_hash=engine.parameter_hash(l.policy),
                   checkpoint_sha256=sha(OUT / f'models/{s}/{a}/checkpoint100.pt'))
                  for (s, a), l in models.items()}
        write(OUT / 'final_weights_seal.json', dict(created_utc=utc(), all_twelve_complete=True,
            validation_not_created=True, main_checkpoint=100, weights=sealed, budget=budget.snapshot()))

        validation = [scenario(cfg, spec['data']['phases']['validation'], i) for i in range(32)]
        write(OUT / 'private_tapes/validation.json', validation)
        vh = {content_hash(t) for t in validation}; assert len(vh) == 32
        assert all(not vh & values for values in partition_sets.values())
        old_paths = [BASE / 'artifacts/g8_three_arm_value_v1_1/heldout_test_tapes.json',
                     BASE / 'artifacts/g8_rl_terminal_fair_v1/private_confirmation_tapes.json']
        for p in old_paths:
            raw = json.loads(p.read_text(encoding='utf-8'))
            assert isinstance(raw, list), ('unexpected old tape container', p)
            assert not vh & {content_hash(t) for t in raw}
        write(OUT / 'partition_check.json', dict(pairwise_content_disjoint=True,
            validation_created_after_all_weights_sealed=True, old_known_tests_hash_checked_only=True,
            original_G8_certification_access=False, content_hashes={**{k:sorted(v) for k,v in partition_sets.items()},
                                                                    'validation':sorted(vh)}))
        teacher_tables, teacher_targets = [], []
        for i, tape in enumerate(validation):
            _, rr, _ = execute(f'validation/teacher/{i}', 'teacher_and_recent_validation', tape,
                               kind='teacher', metadata=dict(arm='teacher',mode='greedy',index=i),capture=True)
            teacher_tables.extend(r['table'] for r in rr);teacher_targets.extend(r['target'] for r in rr)
            execute(f'validation/recent/{i}', 'teacher_and_recent_validation', tape, kind='recent',
                    metadata=dict(arm='recent',mode='greedy',index=i))
            for seed in seeds:
                for arm in (*arms, 'C'):
                    l = models[seed, arm]
                    for mode, repeat in (('greedy',0),('sample',0),('sample',1)):
                        if mode == 'sample':
                            text = f'g8-thesis-repr-p1-v1|{seed}|{i}|{repeat}'
                            rng_seed = int.from_bytes(hashlib.sha256(text.encode('ascii')).digest()[:8], 'big') % (2**63 - 1)
                            l.action_rng.manual_seed(rng_seed)
                        execute(f'validation/{seed}/{arm}/{mode}/{i}/{repeat}',
                                'BC_validation_greedy_and_two_samples' if arm=='C' else 'RL_validation_greedy_and_two_samples',
                                tape,l,greedy=mode=='greedy',metadata=dict(seed=seed,arm=arm,mode=mode,index=i,repeat=repeat))
                        assert engine.parameter_hash(l.policy)==sealed[f'{seed}/{arm}']['policy_hash']
            if (i+1)%8==0:
                print(json.dumps(dict(stage='validation', realizations=i+1,budget=budget.snapshot())),flush=True)
        held = archive_dataset(OUT/'validation_teacher_states.npz',teacher_tables,teacher_targets)
        del teacher_tables,teacher_targets,rr
        fits={}
        for seed in seeds:
            fits[str(seed)]=dict(demo=core.fit(models[seed,'C'].policy,demos),
                                 validation_teacher=core.fit(models[seed,'C'].policy,held))
        write(OUT/'BC_fit.json',fits)
        for i in spec['data']['train_reuse_greedy_indices']:
            for seed in seeds:
                for arm in arms:
                    execute(f'train_reuse/{seed}/{arm}/{i}','RL_final_greedy_training_reuse',train[i],models[seed,arm],
                            greedy=True,metadata=dict(seed=seed,arm=arm,mode='greedy',index=i))
        for (seed,arm),l in models.items():
            assert engine.parameter_hash(l.policy)==sealed[f'{seed}/{arm}']['policy_hash']
        assert budget.started==budget.completed==2188 and budget.failed==0 and budget.queries==8320
        assert dict(budget.by_category)==spec['budget']['items']
        write(OUT/'records.json',records_index)
        budget.check()
        from .analysis import analyze
        result=analyze(OUT,spec,budget.snapshot())
        for p,digest in {**spec['source_bindings_sha256'],**own}.items():
            assert sha(ROOT/p)==digest,('source changed during run',p)
        assert sha(SPEC)==frozen_spec_hash
        budget.check()
        write(OUT/'stop.json',dict(reason='registered_plan_complete',execution_complete=True,
             budget=budget.snapshot(),scientific_decision=result['decision'],
             frozen_sources_unchanged=True,G8_original=False,G8_claims_closure=True,old_branches_stopped=True))
        print(json.dumps(dict(stage='finished',decision=result['decision'],budget=budget.snapshot())),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),budget=budget.snapshot()))
        if not (OUT/'stop.json').exists():
            write(OUT/'stop.json',dict(reason='first_technical_error',execution_complete=False,
                budget=budget.snapshot(),error=repr(exc),algorithm_effectiveness='unknown; incomplete fixed matrix',
                no_retry=True,old_branches_stopped=True,G8_original=False,G8_claims_closure=True))
        print(json.dumps(dict(stage='STOP_first_technical_error',error=repr(exc),budget=budget.snapshot())),flush=True)
        raise
    finally:
        budget.finish()


if __name__=='__main__':
    main()

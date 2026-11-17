"""Bounded v1-to-v4 root-cache differential probe; import executes no work.

The caller freezes source/protocol hashes and the shared wall cap before run.
This reuses the established complete TRAIN fixtures and transition helpers.
It is an incremental cache validation, not a new full-environment equivalence
claim, business comparison, learner update, or permission to resume old jobs.
"""


def run(protocol, out, guard, publish):
    """Validate two frozen TRAIN0 roots, 12 paired steps and restored next step.

    protocol supplies the original frozen fixtures, learning, seed and limits.
    Only fixtures[0:2] are used, in fixed no_vq/vq order; no outcomes select a
    root and no loop extends itself to obtain a desired result. publish has
    the existing publish(phase, **fields) signature. out is the independent
    successor evidence directory. Return value contains JSON data only.

    Every accessed complete root and selected complete child is compared for
    ordered actions, binary32 bytes, counts/inverse, probabilities, value and
    replay payload. Sampled actions and learner RNG must match each step.
    Public core/debt, causal cursor, loop and model are compared at each end.
    Existing full private-environment checks are reused, not repeated here.
    """
    import gc
    import time
    import traceback
    from collections import Counter
    from pathlib import Path

    import torch

    from r20_6g_tsn.research import kj1_bc_incremental_probe_v1 as old
    from r20_6g_tsn.research import kj1_bc_incremental_menu_v1 as v1
    from r20_6g_tsn.research import kj1_bc_root_batch_cache_v4 as v3
    from r20_6g_tsn.research import kj1_deterministic_recovery_core_v1 as K
    from r20_6g_tsn.research.kj1_td_vq_runner_v1 import TDSession
    from r20_6g_tsn.research.kj1_durable_meter_v5 import atomic, read, sha

    out = Path(out)
    report_path = out/'root_cache_validation.json'
    old.require(out.is_dir(), 'independent frozen output directory required')
    old.require(not report_path.exists(), 'root-cache probe already recorded; no automatic repetition')
    fixtures = protocol['fixtures'][:2]
    old.require(len(fixtures) == 2, 'two frozen TRAIN0 roots required')
    steps = 12
    summary = dict(status='RUNNING', complete=False, fixtures=[],
        steps_per_fixture=steps, optimizer_updates=0,
        technical_selection_executions=0,
        full_business_comparison=False, new_complete_business_trajectories=0,
        reference='kj1_bc_incremental_menu_v1', optimized='kj1_bc_root_batch_cache_v4',
        validation_scope='complete visited menus/distributions/RNG and public state; same-process full checkpoint restore',
        full_private_environment_semantic_scan_repeated=False,
        prior_full_environment_validation_reused=True,
        denominator_contract=11500, automatic_retry=False)
    overall_start = time.perf_counter()

    def public_state(session):
        owner = session.runner.public
        return dict(
            core=K.state_hash({key: getattr(owner, key) for key in K.PUBLIC_CORE}),
            debt=K.state_hash(owner.debt.snapshot()),
            loop=dict(session.loop), causal_cursor=session.runner.cursor,
            public_tick=owner.tick, runtime_tick=session.runner.runtime.tick,
            used=owner.used, use_vq=owner.use_vq,
            source_count=len(session.runner._source_rows),
            payload_bytes=session.payload_bytes,
            model=session.learner.parameter_digest(),
            updates=session.learner.updates,
            rng=session.learner.generator.get_state().numpy().tobytes().hex())

    def compare_step(left, right, a, b, context):
        old.require(left[:2] == right[:2], 'action/replay payload mismatch '+context)
        old.require(left[3] == right[3], 'complete menu/features/probabilities/value mismatch '+context)
        old.require(torch.equal(a.learner.generator.get_state(), b.learner.generator.get_state()),
                    'learner RNG mismatch '+context)

    try:
        initial_model = None
        for index, fixture in enumerate(fixtures):
            guard()
            publish('ROOT_CACHE_EQUIVALENCE', fixture=index, steps=steps)
            receipt = fixture['receipt']
            binding = receipt['binding']
            expected_arm = ('no_vq', 'vq')[index]
            old.require(binding['role'] == 'TRAIN/0' and binding['stage'] == 'TRAIN0',
                        'cache validation requires the fixed TRAIN0 roots')
            old.require(binding['arm'] == expected_arm, 'frozen TRAIN0 arm order changed')
            folder = (old.ROOT/fixture['folder']).resolve()
            source_receipt = folder/(fixture['name']+'.json')
            old.require(read(source_receipt) == receipt, 'frozen source receipt changed')
            old.require(sha(folder/receipt['file']) == receipt['sha256'],
                        'frozen source checkpoint hash mismatch')
            relative_receipt = source_receipt.relative_to(old.ROOT).as_posix()
            expected_receipt_hash = protocol.get('inputs', {}).get(relative_receipt)
            if expected_receipt_hash is not None:
                old.require(sha(source_receipt) == expected_receipt_hash,
                            'frozen source receipt bytes changed')
            fixture_start = time.perf_counter()
            a = old.load_fixture(fixture, protocol, guard)
            b = old.load_fixture(fixture, protocol, guard)
            v1.install(a.runner.public)
            v3.install(b.runner.public)
            old.require(a.learner.updates == b.learner.updates == 0,
                        'TRAIN0 initial model must have zero optimizer updates')
            digest = a.learner.parameter_digest()
            old.require(b.learner.parameter_digest() == digest, 'initial paired model mismatch')
            if initial_model is None:
                initial_model = digest
            else:
                old.require(digest == initial_model, 'both TRAIN0 arms must share the initial model')
            old.require(a.runner.public.use_vq == (expected_arm == 'vq') and
                        b.runner.public.use_vq == (expected_arm == 'vq'), 'public arm mismatch')
            before_observations = a.runner.public.statistics['public_observations']
            before_tick, before_used = a.runner.public.tick, a.runner.public.used
            initial_debt = sum(entry.active for entry in a.runner.public.debt.entries.values())
            times = Counter()
            components = dict(reference=Counter(), optimized=Counter())
            modes, actions = Counter(), Counter()
            used_values = {before_used}
            advances = 0
            for step in range(steps):
                guard()
                pairs = [('reference', a, v1.select), ('optimized', b, v3.select)]
                if (index+step) % 2:
                    pairs.reverse()
                values = {}
                for name, session, selector in pairs:
                    started = time.perf_counter()
                    values[name] = old.step_with(session, selector)
                    summary['technical_selection_executions'] += 1
                    times[name] += time.perf_counter()-started
                    components[name].update(values[name][2])
                left, right = values['reference'], values['optimized']
                compare_step(left, right, a, b, f'fixture={index} step={step}')
                used_values.update((left[1]['used'], a.runner.public.used))
                modes[left[1]['mode']] += 1
                actions[left[0].kind] += 1
                advances += left[0].kind == 'advance'
            observations = a.runner.public.statistics['public_observations']-before_observations
            old.require(observations >= 1 and advances >= 1,
                        'fixed window did not cover an actual observe boundary')
            old.require(b.runner.public.root_cache_cost['packed_row_hits'] > 0 and
                        b.runner.public.root_cache_cost['packed_row_misses'] > 0,
                        'fixed window did not cover cold and warm root rows')
            a_state, b_state = public_state(a), public_state(b)
            old.require(a_state == b_state, 'final public core/debt/loop/model/RNG mismatch')
            old.require(a_state['model'] == digest and a_state['updates'] == 0,
                        'cache probe changed the initial model')
            main_cache = dict(b.runner.public.root_cache_cost)
            main_incremental = dict(b.runner.public.incremental_cost)

            # Do not hold three full environments during save/restore under
            # the shared 2 GiB envelope. Loop temporaries also retain sessions.
            del a, pairs, values, left, right, session
            gc.collect()

            guard()
            publish('ROOT_CACHE_RESTORE', fixture=index)
            restore_folder = out/('root_cache_restore_fixture_'+str(index))
            restore_folder.mkdir(exist_ok=False)
            restored_learner = None
            restore_start = time.perf_counter()
            saved = b.save(restore_folder, 'state', accounting=dict(
                scope='v1-to-v4 bounded root cache validation only',
                optimizer_updates=0, full_business_comparison=False))
            restored_learner = old.fixture_learner(protocol, b.binding, guard)
            c, _ = TDSession.restore(restore_folder, saved, binding=b.binding,
                                    learner=restored_learner, guard=guard)
            old.require(type(c.runner.public) is v3.RootCacheAdapter,
                        'packed-root adapter class not restored')
            old.require(c.runner.public._root_packed_rows_v3 == b.runner.public._root_packed_rows_v3,
                        'packed-root cache contents not restored')
            restore_storage_seconds = time.perf_counter()-restore_start
            restored_times, restored_parts = {}, {}
            started = time.perf_counter()
            left = old.step_with(b, v3.select)
            summary['technical_selection_executions'] += 1
            restored_times['original'] = time.perf_counter()-started
            restored_parts['original'] = left[2]
            started = time.perf_counter()
            right = old.step_with(c, v3.select)
            summary['technical_selection_executions'] += 1
            restored_times['restored'] = time.perf_counter()-started
            restored_parts['restored'] = right[2]
            compare_step(left, right, b, c, f'fixture={index} restored_next_step')
            restored_state = public_state(c)
            old.require(public_state(b) == restored_state,
                        'restored next-step public core/debt/loop/model/RNG mismatch')
            old.require(restored_state['model'] == digest and restored_state['updates'] == 0,
                        'restored cache probe changed initial model')
            result = dict(fixture=index, arm=expected_arm, passed=True,
                source=dict(folder=fixture['folder'], name=fixture['name'],
                    receipt_sha256=sha(source_receipt), checkpoint_sha256=receipt['sha256'],
                    binding=binding, checkpoint_tick=receipt['tick'], checkpoint_used=receipt['used']),
                paired_steps=steps, technical_selection_executions=steps*2+2,
                actual_observe_calls=observations, advance_actions=advances,
                initial_tick=before_tick, initial_used=before_used,
                used_values=sorted(used_values), max_used=max(used_values),
                cap_8_reached=8 in used_values,
                initial_active_debt_entries=initial_debt,
                modes=dict(modes), actions=dict(actions),
                times=dict(times), selection_components={key: dict(value) for key, value in components.items()},
                root_cache_work=main_cache, incremental_work=main_incremental,
                final_public_fingerprint=b_state, restored_next_step=True,
                restore_receipt=saved, restore_storage_seconds=restore_storage_seconds,
                restored_step_times=restored_times, restored_step_components=restored_parts,
                fixture_seconds=time.perf_counter()-fixture_start,
                equivalence_scope='all visited complete root/selected-child menus and public state; no repeated private semantic digest')
            summary['fixtures'].append(result)
            summary['elapsed_seconds'] = time.perf_counter()-overall_start
            atomic(report_path, summary)
            del b, c, restored_learner, left, right
            gc.collect()
        total_times = Counter()
        total_components = dict(reference=Counter(), optimized=Counter())
        for result in summary['fixtures']:
            total_times.update(result['times'])
            for name in total_components:
                total_components[name].update(result['selection_components'][name])
        summary.update(status='PASSED', complete=True,
            common_initial_model_digest=initial_model,
            times=dict(total_times),
            selection_components={name: dict(value) for name, value in total_components.items()},
            elapsed_seconds=time.perf_counter()-overall_start)
        atomic(report_path, summary)
        return summary
    except BaseException as error:
        summary.update(status='INCOMPLETE_OR_FAILED', complete=False,
            error=repr(error), traceback=traceback.format_exc(),
            elapsed_seconds=time.perf_counter()-overall_start)
        atomic(report_path, summary)
        raise

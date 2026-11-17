"""Single approved 2400s reconstruction, complete checkpoint and suffix package.

prepare freezes; supervise launches once; worker gates business on technical
equivalence. No retry, training, tuning, new seed or reference-rule rerun.
"""
import time
ENTER = time.perf_counter()
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic, read, sha

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT/'r20_6g_tsn/artifacts'
OUT = ART/'kj1_deterministic_recovery_v1_20261031'
OLD = ART/'kj1_stochastic_evaluation_v1_20261031'
PRIOR = ART/'kj1_factorized_feature_reuse_v1_20261031'
MODULE = 'r20_6g_tsn.research.kj1_deterministic_recovery_v1'


def require(value, reason):
    if not value: raise ValueError(reason)


def prepare():
    require(not (OUT/'protocol.json').exists(), 'one package, no replacement')
    parent = read(OLD/'evaluation/protocol.json')
    previous = read(PRIOR/'review.json')
    sources = dict(parent['inputs'])
    extra = [Path(__file__), Path(__file__).with_name('kj1_deterministic_recovery_core_v1.py'),
        OUT/'PLAN.md', PRIOR/'review.json', OLD/'evaluation/protocol.json',
        OLD/'evaluation/results.json', OLD/'evaluation/EVAL_FINAL_RL/results.json',
        OLD/'evaluation/EVAL_FINAL_RL/actions.jsonl', OLD/'evaluation/sampling_state.json',
        OLD/'evaluation/evaluation_rng_final.pt', OLD/'EVAL_RULE.projected.receipt.json']
    for file in extra: sources[file.relative_to(ROOT).as_posix()] = sha(file)
    for file, digest in sources.items(): require(sha(ROOT/file) == digest, 'changed input: '+file)
    atomic(OUT/'authorization.json', dict(user_reply='批准整体恢复包',
        new_wall_cap_seconds=2400, one_attempt=True, no_old_balance_stacked=True,
        explicit_exception='validated deterministic reconstruction only; old partial is not a checkpoint',
        training=False, rule_rerun=False, tuning=False, NOMA=False, P2=False, VQ=False))
    p = dict(id='KJ1_DETERMINISTIC_RECONSTRUCTION_SUFFIX_20261031',
        parent=parent, inputs=sources, inherited=previous,
        interpreter_sha256=parent['interpreter_sha256'],
        authorization_sha256=sha(OUT/'authorization.json'),
        budget=dict(wall_seconds=2400, active_seconds=2220, closeout_seconds=180,
            aggregate_RSS_bytes=2*1024**3, output_bytes=parent['output_bytes'],
            identity_cap_seconds=previous['same_E1_identity_spent_upper_seconds']+2400,
            old_balance_added=0, selection_attempts_total_cap=26676, grants_total_cap=23712),
        prefix=dict(rows=24194, grants=21471, advances=2723, attempted_selections=24195,
            sampling_menu_calls=34673, last_tick=28363344, used_after_commit=7,
            final_rng= str((OLD/'evaluation/evaluation_rng_final.pt').relative_to(ROOT).as_posix()),
            final_rng_sha256=sha(OLD/'evaluation/evaluation_rng_final.pt'),
            actions=str((OLD/'evaluation/EVAL_FINAL_RL/actions.jsonl').relative_to(ROOT).as_posix()),
            actions_sha256=sha(OLD/'evaluation/EVAL_FINAL_RL/actions.jsonl'),
            interruption='FreeRoot.ListMenu.features before first sample of incomplete selection'),
        technical=dict(existing_five_messages_5ms=True, bearer_fragment_HARQ_fixture=True,
            strict_public_failure_fixture=True, independent_process_continuation=True,
            reject_partial_transitions_and_hash_mismatch=True),
        checkpoint=dict(format='KJ1_COMPLETE_RECONSTRUCTED_ENVIRONMENT_V1',
            prefix_immutable=True, rolling_slots=2, interval_simulation_ms=10,
            save_at_completed_action_boundary=True, model_optimizer_and_rng_included=True,
            private_state_never_actor_input=True, no_automatic_resume=True),
        old_stops_preserved=True, scientific_training_authorized=False,
        no_automatic_retry=True, no_fallback_full_rerun=True,
        poll_seconds=540, unknown_thresholds=dict(rho=None, delta=None, epsilon=None))
    atomic(OUT/'protocol.json', p)
    atomic(OUT/'spec.json', dict(module=MODULE, args=['worker'],
        workload='ONE_VALIDATED_DETERMINISTIC_RECONSTRUCTION_AND_FROZEN_SUFFIX',
        wall_cap_seconds=2400, cooperative_grace_seconds=2, journal_interval_seconds=1,
        aggregate_RSS_bytes=2*1024**3,
        inherited_lower=previous['cumulative_charge_lower_seconds'],
        inherited_occupancy=previous['cumulative_conservative_occupancy_seconds'],
        inherited_evidence=str(OUT/'protocol.json'), inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
        billing_entry_perf=ENTER, billing_entry_utc_ns=time.time_ns(),
        business_endpoint_accesses=None))
    atomic(OUT/'binding.json', dict(spec_sha256=sha(OUT/'spec.json')))
    print(json.dumps(dict(status='FROZEN_APPROVED', budget_seconds=2400,
        identity_cap_seconds=p['budget']['identity_cap_seconds'])), flush=True)


def verify(p):
    require(sha(OUT/'authorization.json') == p['authorization_sha256'], 'approval binding')
    require(read(OUT/'authorization.json')['user_reply'] == '批准整体恢复包', 'explicit recovery approval')
    require(p['budget']['wall_seconds'] == 2400 and p['budget']['active_seconds'] == 2220,
            'approved whole budget changed')
    for path, digest in p['inputs'].items(): require(sha(ROOT/path) == digest, 'changed input: '+path)


def configure():
    import torch
    from r20_6g_tsn.research import kj1_deterministic_recovery_core_v1 as K
    torch.set_num_threads(1)
    K.bind_profile()
    return torch, K


def policy_probe(policy, runner):
    """Uncommitted query using a fresh copy of the already frozen LAST RNG."""
    from r20_6g_tsn.research.kj1_frozen_probability_evaluator_v1 import FrozenProbabilityEvaluator
    from r20_6g_tsn.research import standard_nr_kj1_empty_menu_shortcut_v1 as H
    sampler = FrozenProbabilityEvaluator(policy)
    action, row, root, child, _ = H.select(sampler, runner.public, deterministic=False)
    def encode(value):
        if isinstance(value, bytes): return {'bytes': value.hex()}
        raise TypeError(str(type(value)))
    payload = json.dumps(row, sort_keys=True, default=encode, separators=(',', ':')).encode()
    return dict(action_id=action.action_id, record_sha256=hashlib.sha256(payload).hexdigest(),
        rng_sha256=hashlib.sha256(bytes(sampler.generator.get_state().tolist())).hexdigest(),
        rows=root.menu.size if root else child.size, menu_calls=sampler.menu_calls,
        physical_rows=runner.public.menu().rows,
        physical_cohorts=[(c.ue_ids, c.sr_slot, c.sr_symbol, c.sr_phase, c.periodic_role)
                          for c in runner.public.menu().cohorts])


def five_rows(K):
    return [dict(ue=ue, class_id=cl, generation_tick=e*K.A.MS,
        deadline_tick=(e+(2 if cl=='E2' else 1))*K.A.MS,
        token='indexed-fixture-'+cl, application_hex=bytes(range(20)).hex())
        for ue, cl, e in ((0, 'A0', 0), (1, 'A1', 1), (2, 'B0', 0), (3, 'B1', 2), (5, 'E2', 0))]


def new_loop():
    return dict(control_index=0, open=False, grants=0, journal_rows=0, selection_attempts=0)


def technical(p, policy, session, guard, binding):
    torch, K = configure()
    from r20_6g_tsn.research.kj1_snapshot_json_identity_v1 import snapshot_equal
    from r20_6g_tsn.research.standard_nr_kj1_bearer_v1 import UeBearer, RxBearer
    from r20_6g_tsn.research.standard_nr_kj1_performance_probe_v1 import MemoryProbe
    folder = OUT/'technical'; folder.mkdir()
    a = K.Runner(guard); a.inject_sources(five_rows(K), guard)
    journal = []; loop = new_loop(); split = None; split_index = None; max_used = 0
    for index, point in enumerate(K.C.control_ticks(5*K.A.MS)):
        guard(); a.advance(point); loop.update(control_index=index, open=True)
        while True:
            guard(); action = a.public.rule_select(); a.check_action(action)
            journal.append(K.action_row(a, action)); loop['journal_rows'] += 1
            if action.kind == 'advance':
                loop.update(control_index=index+1, open=False); break
            a.commit(action); loop['grants'] += 1; max_used = max(max_used, a.public.used)
            if split is None and a.public.used == 7:
                split = K.clone(dict(runner=a, loop=dict(loop), session=session,
                    rng=policy.generator.get_state().clone(), menu_calls=0))
                split['runner'].bind(guard); split_index = len(journal)
    a.advance(5*K.A.MS)
    expected = K.signatures(a)
    require(max_used == 8 and split is not None, 'eight-commit fixture not covered')
    b = K.Runner(guard); b.inject_sources(five_rows(K), guard)
    current = new_loop(); K.replay(b, journal[:split_index], current, guard)
    require(K.signatures(b) == K.signatures(split['runner']), 'action reconstruction changed full semantic state')
    # Different query histories must leave the same complete policy law.
    left = policy_probe(policy, split['runner']); right = policy_probe(policy, b)
    require(left == right, 'reconstructed menu/features/probabilities/sample/RNG differ')
    before = K.signatures(b)
    bundle = dict(runner=b, loop=dict(current), session=session,
        rng=policy.generator.get_state().clone(), menu_calls=0,
        remaining_actions=journal[split_index:], technical_end=5*K.A.MS)
    receipt = K.save_checkpoint(folder, 'fixture_complete', bundle, binding, dict(technical=True))
    restored = K.load_checkpoint(folder, receipt, binding, guard)
    require(K.signatures(restored['runner']) == before, 'complete checkpoint round-trip differs')
    require(torch.equal(restored['rng'], bundle['rng']), 'checkpoint RNG changed')
    require(policy_probe(policy, restored['runner']) == right, 'loaded policy law differs')
    # Half transitions and altered hashes are rejected, without running a trial.
    restored['runner'].stable = False
    try: K.save_checkpoint(folder, 'must_not_exist', restored, binding, {})
    except ValueError as error: require('partial transition' in str(error), 'wrong partial rejection')
    else: raise AssertionError('half transition accepted')
    restored['runner'].stable = True
    try: K.load_checkpoint(folder, dict(receipt, sha256='0'*64), binding, guard)
    except ValueError as error: require('hash mismatch' in str(error), 'wrong corrupt rejection')
    else: raise AssertionError('corrupt checkpoint accepted')

    # Existing byte-bearer fixture, with actual failed HARQ and split RLC state.
    ue = UeBearer(7, 7124, skip_empty=True); rx = RxBearer(5*30720)
    lcid, sn = ue.enqueue(bytes(range(20)), lcg=1, token='event-private', generation_tick=0, deadline_tick=61440)
    rx.register(7, lcid, sn, 'event-private', 0, 61440)
    report = ue.build_new(0, 0, 5, 8000); rx.receive(7, 0, 0, report, False, 9096)
    ue2, rx2 = K.clone((ue, rx))
    for own, receiver in ((ue, rx), (ue2, rx2)):
        retry = own.retransmit(0, 0, 2, 5, 10000)
        require(retry.raw == report.raw, 'HARQ preserved TB bytes')
        receiver.receive(7, 0, 0, retry, True, 11096)
        first = own.build_new(1, 0, 5, 12000)
        require(not receiver.receive(7, 1, 0, first, True, 13096).private_completed, 'partial RLC completed early')
    ue2, rx2 = K.clone((ue2, rx2))
    for own, receiver in ((ue, rx), (ue2, rx2)):
        require(own.build_new(2, 0, 5, 14000) is None, 'fixed padding-only skip')
        tail = own.build_new(3, 0, 32, 16000)
        complete = receiver.receive(7, 3, 0, tail, True, 17096)
        require(len(complete.private_completed) == 1 and complete.private_completed[0].application_bytes == bytes(range(20)), 'full20B reassembly')
    require(K.state_hash((ue, rx)) == K.state_hash((ue2, rx2)), 'bearer recovery state differs')

    # Existing public-only failure fixture: same-time feedback is not visible.
    x = K.H.FactorizedAdapter(guard=guard); x.observe(0)
    action = next(z for z in x.menu() if z.kind == 'full' and z.ue_ids[0] >= 4)
    x.commit(action); v = dict(action.payload)
    ready = K.A.span(v['epoch'], v['slot'], v['symbol'])[1]+K.A.DECODE
    failure = dict(ue=action.ue_ids[0], kind='PUSCH', grant_id=v['grant_id'], pid=v['pid'],
        crc='FAIL_OR_DTX', bsr=(), rlc=(), complete_protocols=())
    x.observe(ready, [(ready, failure)])
    require(not x._states[action.ue_ids[0]].recoveries, 'same-time feedback leaked')
    y = K.clone(x); y.guard = guard
    later = next(t for t in K.A.control_ticks() if t > ready)
    x.observe(later); y.observe(later)
    options = tuple(x.menu().for_ue(action.ue_ids[0]))
    require(options == tuple(y.menu().for_ue(action.ue_ids[0])) and any(z.kind=='recovery' for z in options), 'recovery menu changed')
    require(x.features(options) == y.features(options), 'recovery features changed')

    atomic(folder/'expected.json', dict(prefix=before, final=expected, probe=right,
        actual_validation=a.runtime.validation(), binding=binding))
    # Independent process reads only the complete technical checkpoint.
    child = None; memory = MemoryProbe(); child_peak = 0
    try:
        with (folder/'child_stdout.log').open('x') as stdout, (folder/'child_stderr.log').open('x') as stderr:
            child = subprocess.Popen([sys.executable, '-m', MODULE, 'fixture-child'], cwd=ROOT,
                stdout=stdout, stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW)
            wrapper = read(OUT/'wrapper_status.json').get('wrapper_pid')
            while child.poll() is None:
                guard()
                try:
                    rss = sum(memory.rss(pid) for pid in {os.getpid(), os.getppid(), child.pid, wrapper} if pid)
                    child_peak = max(child_peak, rss)
                    require(rss <= p['budget']['aggregate_RSS_bytes'], 'technical child aggregate RSS limit')
                except OSError:
                    if child.poll() is None: raise
                time.sleep(.1)
            require(child.returncode == 0, 'independent checkpoint child failed')
    finally:
        if child is not None and child.poll() is None:
            child.kill(); child.wait()
        memory.close()
    child_result = read(folder/'child_result.json')
    require(child_result['complete'] and child_result['final'] == expected, 'cross-process continuation differs')
    require(snapshot_equal(child_result['actual_validation'], a.runtime.validation()), 'cross-process CQF/cost/denominator differs')
    result = dict(status='PASS_COMPLETE_RECONSTRUCTION_AND_CROSS_PROCESS_CONTINUATION', complete=True,
        fixture_actions=len(journal), split_after_actions=split_index, max_commits=max_used,
        full_private_and_public_semantic_state_equal=True, full_policy_record_and_RNG_equal=True,
        bearer_failed_HARQ_split_RLC_roundtrip=True, strict_public_feedback_recovery=True,
        partial_state_and_corrupt_checkpoint_rejected=True, child_aggregate_RSS_peak=child_peak,
        new_business_evaluations=0, training_updates=0)
    atomic(folder/'results.json', result)
    return result


def fixture_child():
    p = read(OUT/'protocol.json'); torch, K = configure()
    spec = read(OUT/'spec.json'); deadline = spec['billing_entry_perf']+2220
    def guard():
        require(time.perf_counter() < deadline and not (OUT/'STOP_REQUEST.json').exists(), 'fixture child stop')
    from r20_6g_tsn.research.kj1_frozen_last_evaluation_v1 import restore_and_validate
    from r20_6g_tsn.research.kj1_completed_update_restore_v1 import _equal_tree
    folder = OUT/'technical'; expected = read(folder/'expected.json'); binding = expected['binding']
    value = K.load_checkpoint(folder, read(folder/'fixture_complete.json'), binding, guard)
    policy, session = restore_and_validate(p['parent'], guard, folder)
    _equal_tree(value['session'], session, 'complete checkpoint model and Adam')
    policy.model.load_state_dict(value['session']['model'])
    runner = value['runner']
    require(K.signatures(runner) == expected['prefix'], 'independent loaded prefix')
    from r20_6g_tsn.research.kj1_snapshot_json_identity_v1 import snapshot_equal
    require(snapshot_equal(policy_probe(policy, runner), expected['probe']), 'independent policy probability/RNG')
    K.replay(runner, value['remaining_actions'], value['loop'], guard)
    runner.advance(value['technical_end'])
    atomic(folder/'child_result.json', dict(complete=True, final=K.signatures(runner),
        actual_validation=runner.runtime.validation(), training_updates=0))


def worker():
    p = read(OUT/'protocol.json'); spec = read(OUT/'spec.json')
    start = spec['billing_entry_perf']; active_end = start+2220
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    publisher = AppendProgress(OUT/'progress.jsonl')
    phase = 'VERIFY_IMPORT'; next_progress = 0.; runner = policy = sampler = session = None
    loop = new_loop(); full_evaluation = None; log = None; binding = None; result = None
    replay_count = 0; suffix_count = 0; final_checkpoint = None; checkpoints = 0; last_checkpoint_epoch = -1
    resume_qualified = False; pending_rng = None; closing_mode = False; next_output_check = 0.
    timings = Counter(); phases = {}; phase_start = time.perf_counter()
    def guard():
        nonlocal next_progress, next_output_check
        now = time.perf_counter()
        if now >= (start+2398 if closing_mode else active_end):
            raise TimeoutError('RECOVERY_CLOSEOUT_LIMIT' if closing_mode else 'RECOVERY_SHARED_ACTIVE_2220')
        if (OUT/'STOP_REQUEST.json').exists(): raise RuntimeError('COOPERATIVE_STOP')
        if now >= next_output_check:
            from r20_6g_tsn.research.kj1_output_size_scan_v1 import output_size_bytes
            require(output_size_bytes(OUT) <= p['budget']['output_bytes'], 'recovery output cap')
            next_output_check = now+10
        if now >= next_progress:
            publisher.publish(dict(phase=phase, current_tick=getattr(getattr(runner, 'runtime', None), 'tick', None),
                prefix_rows_replayed=replay_count, suffix_actions=suffix_count,
                selections=loop['selection_attempts'], grants=loop['grants'],
                elapsed_seconds=now-start, optimizer_updates=0))
            next_progress = now+1
    def switch(name):
        nonlocal phase, phase_start
        now = time.perf_counter(); phases[phase] = phases.get(phase, 0)+now-phase_start
        phase = name; phase_start = now; guard()
    def accounting():
        spent = time.perf_counter()-start
        return dict(new_recorded_seconds_at_checkpoint=spent,
            inherited_project_lower=p['inherited']['cumulative_charge_lower_seconds'],
            inherited_project_upper=p['inherited']['cumulative_conservative_occupancy_seconds'],
            identity_spent_upper_at_checkpoint=p['inherited']['same_E1_identity_spent_upper_seconds']+spent,
            identity_cap=p['budget']['identity_cap_seconds'], remaining_package_seconds=max(0, 2400-spent),
            official_final_fee_source='settlement.json', old_unknown_tails_preserved=True)
    def bundle():
        return dict(runner=runner, loop=dict(loop), session=session,
            rng=sampler.generator.get_state().clone(), menu_calls=sampler.menu_calls,
            journal=dict(prefix_sha256=p['prefix']['actions_sha256'], suffix_rows=suffix_count,
                suffix_sha256=sha(OUT/'suffix_actions.jsonl') if (OUT/'suffix_actions.jsonl').exists() else None),
            policy_frozen=True, optimizer_updates=0)
    def save(name):
        nonlocal final_checkpoint, checkpoints
        if log is not None: log.flush(); os.fsync(log.fileno())
        started = time.perf_counter()
        final_checkpoint = K.save_checkpoint(OUT, name, bundle(), binding, accounting())
        checkpoints += 1; timings['complete_checkpoint_save'] += time.perf_counter()-started
        return final_checkpoint
    try:
        verify(p); guard()
        torch, K = configure()
        K.S.FAULT_SINK = lambda snapshot: atomic(OUT/'private_scope_snapshot.json', dict(phase=phase, snapshot=snapshot))
        from r20_6g_tsn.research import kj1_stochastic_evaluation_v1 as old_entry
        old_entry.OUT = OUT
        # Original no-console helper reads the interpreter binding at root.
        old_entry.no_console('worker')
        from r20_6g_tsn.research.kj1_frozen_last_evaluation_v1 import restore_and_validate, assert_unchanged
        from r20_6g_tsn.research.kj1_frozen_probability_evaluator_v1 import FrozenProbabilityEvaluator
        from r20_6g_tsn.research.kj1_completed_update_restore_v1 import _equal_tree
        from r20_6g_tsn.research.kj1_stage_reuse_v1 import comparison_contract, verify_receipt
        policy, session = restore_and_validate(p['parent'], guard, OUT)
        rule = verify_receipt(read(OLD/'EVAL_RULE.projected.receipt.json'), comparison_contract(p['parent']))
        binding = dict(protocol_sha256=sha(OUT/'protocol.json'),
            tape_sha256=p['parent']['recovery']['eval_tape_sha256'],
            prefix_actions_sha256=p['prefix']['actions_sha256'],
            LAST_sha256=p['parent']['recovery']['checkpoint_sha256'])
        switch('TECHNICAL_EQUIVALENCE')
        technical_result = technical(p, policy, session, guard, binding)
        assert_unchanged(policy, session, p['parent']['recovery'])
        gc.collect(); guard()
        switch('RECONSTRUCT_FROZEN_PREFIX')
        # Previously validated original tape, not a newly generated role/seed.
        tape = ROOT/p['parent']['recovery']['eval_tape_path']
        require(sha(tape) == binding['tape_sha256'], 'frozen EVAL tape changed')
        rows = tuple(json.loads(line) for line in tape.read_bytes().splitlines())
        require(Counter(r['class_id'] for r in rows) == Counter(A0=500, A1=500, B0=250, B1=250, E2=10000), 'full source counts')
        require(sorted(r['ue'] for r in rows if r['class_id']=='E2') == list(range(10000)), 'event population')
        runner = K.Runner(guard); runner.inject_sources(rows, guard)
        sampler = FrozenProbabilityEvaluator(policy)
        actions = ROOT/p['prefix']['actions']
        require(sha(actions) == p['prefix']['actions_sha256'], 'frozen action journal changed')
        journal = [json.loads(line) for line in actions.read_bytes().splitlines()]
        require(len(journal)==24194 and sum(r['kind']=='advance' for r in journal)==2723, 'prefix action count')
        def progress_row(current, state):
            nonlocal replay_count
            replay_count += 1
        K.replay(runner, journal, loop, guard, on_row=progress_row)
        require(loop['grants']==21471 and runner.runtime.tick==28363344 and runner.public.used==7 and loop['open'], 'prefix terminal boundary')
        require(len(runner.runtime._issued)==21471 and runner.runtime.costs['DCI']==21471,
            'all recorded grants committed and charged')
        loop['selection_attempts'] = p['prefix']['attempted_selections']
        sampler.generator.set_state(torch.load(ROOT/p['prefix']['final_rng'], weights_only=True, map_location='cpu'))
        sampler.menu_calls = p['prefix']['sampling_menu_calls']
        atomic(OUT/'reconstructed_prefix.json', dict(complete=True, rows=replay_count,
            loop=loop, tick=runner.runtime.tick, used=runner.public.used, cursor=runner.cursor,
            runtime_costs=dict(runner.runtime.costs), model_unchanged=True,
            original_state_hash_not_available=True, evidence='deterministic transition induction and verified technical reconstruction',
            original_evaluation_stop_preserved=True, no_new_policy_selection=True))
        switch('SAVE_VALIDATE_COMPLETE_PREFIX')
        before = K.signatures(runner)
        receipt = save('prefix_complete')
        restored = K.load_checkpoint(OUT, receipt, binding, guard)
        require(K.signatures(restored['runner'])==before, 'actual prefix complete-state round-trip')
        _equal_tree(restored['session'], session, 'actual prefix full frozen session')
        require(torch.equal(restored['rng'], sampler.generator.get_state()) and restored['menu_calls']==sampler.menu_calls,
                'actual prefix RNG/menu count round-trip')
        runner = restored['runner']; loop = restored['loop']
        sampler.generator.set_state(restored['rng'])
        del restored, rows, journal; gc.collect()
        atomic(OUT/'prefix_restore_validation.json', dict(status='PASS', signatures=before,
            complete_state_saved_before_new_selection=True, resumed_tick=runner.runtime.tick,
            used_DCI=runner.public.used, original_sampler_implementation=True))
        resume_qualified = True
        switch('FROZEN_POLICY_SUFFIX')
        ticks = tuple(K.C.control_ticks()); log = (OUT/'suffix_actions.jsonl').open('x', encoding='utf-8', newline='\n')
        last_checkpoint_epoch = runner.runtime.tick//K.A.MS
        while loop['control_index'] < len(ticks):
            guard()
            if not loop['open']:
                runner.advance(ticks[loop['control_index']]); loop['open'] = True
            loop['selection_attempts'] += 1
            require(loop['selection_attempts']<=26676, 'inherited selection attempt cap')
            pre_rng = sampler.generator.get_state().clone(); pre_calls = sampler.menu_calls
            pending_rng = (pre_rng, pre_calls)
            started = time.perf_counter()
            try:
                action, _, _, _, _ = K.H.select(sampler, runner.public, deterministic=False)
            except BaseException:
                # No physical action committed. The safe selection boundary
                # retains its original RNG even if one factor had been drawn.
                sampler.generator.set_state(pre_rng); sampler.menu_calls = pre_calls
                raise
            finally: timings['suffix_factorized_select'] += time.perf_counter()-started
            runner.check_action(action, common=False)
            row = K.action_row(runner, action)
            if action.kind=='advance':
                runner.stable = False
                loop['open'] = False; loop['control_index'] += 1
            else:
                runner.commit(action); runner.stable = False; loop['grants'] += 1
                require(loop['grants']<=23712, 'inherited DG cap')
            loop['journal_rows'] += 1; suffix_count += 1
            log.write(json.dumps(row, separators=(',', ':'))+'\n')
            pending_rng = None; runner.stable = True
            epoch = runner.runtime.tick//K.A.MS
            if epoch >= last_checkpoint_epoch+10:
                save('suffix_'+str((checkpoints-1)%2)); last_checkpoint_epoch=epoch
        runner.advance(K.C.CHARGED_END); guard()
        runner.costs.update(select_close_calls=loop['selection_attempts'], DG_commits=loop['grants'])
        full_evaluation = runner.evaluate(guard)
        require(full_evaluation['generated']==11500, 'full11500 evaluation denominator')
        assert_unchanged(policy, session, p['parent']['recovery'])
        guard(); closing_mode = True; switch('CLOSEOUT_COMPLETE')
        save('complete_endpoint')
        baseline = rule['outcome']['evaluation']
        delta = {key: full_evaluation['classes'][key]['timely']-baseline['classes'][key]['timely'] for key in baseline['classes']}
        result = dict(status='COMPLETE_FROZEN_POLICY_RECONSTRUCTION_SUFFIX_EVALUATION', complete=True,
            evaluation=full_evaluation, rule_evaluation=baseline,
            paired_delta_timely=full_evaluation['timely']-baseline['timely'], paired_delta_classes=delta,
            descriptive_protected_signal=full_evaluation['timely']>baseline['timely'] and min(delta.values())>=0,
            formal_contract_PASS=None, unknown_thresholds=p['unknown_thresholds'],
            full_generated=11500, technical=technical_result, independent_confirmation=False)
        guard()
    except BaseException as error:
        if pending_rng is not None and runner is not None and runner.stable:
            sampler.generator.set_state(pending_rng[0]); sampler.menu_calls = pending_rng[1]
        result = dict(status='INCOMPLETE_RECONSTRUCTION_SUFFIX_STOP', complete=False,
            reason=str(error), traceback=traceback.format_exc(), phase=phase,
            evaluation=None, paired_delta_timely=None, paired_delta_classes=None,
            formal_contract_PASS=None)
    finally:
        # This reserved section never starts a new trajectory or a retry.
        if log is not None: log.flush(); os.fsync(log.fileno()); log.close(); log=None
        closing_mode = True
        if resume_qualified and runner is not None and sampler is not None and result and not result['complete']:
            if runner.stable and not runner._critical and time.perf_counter()<start+2380 and binding is not None:
                try: save('stopped_complete_boundary')
                except BaseException as error: result['checkpoint_closeout_error']=repr(error)
        if policy is not None:
            try:
                from r20_6g_tsn.research.kj1_frozen_last_evaluation_v1 import assert_unchanged
                assert_unchanged(policy, session, p['parent']['recovery'])
                result['frozen_model_Adam_original_Generator_unchanged']=True
            except BaseException as error:
                result.update(complete=False, frozen_state_error=repr(error))
        now=time.perf_counter(); phases[phase]=phases.get(phase,0)+now-phase_start
        result.update(optimizer_updates=0, training_updates=0, prefix_rows_replayed=replay_count,
            suffix_actions=suffix_count, loop=loop, last_tick=getattr(getattr(runner,'runtime',None),'tick',None),
            phases_seconds=phases, measured_seconds=now-start,
            timings=dict(timings), runtime_timings=dict(runner.timings) if runner else {},
            complete_checkpoints_saved=checkpoints, last_complete_checkpoint=final_checkpoint,
            no_automatic_retry=True, old_stops_preserved=True, no_new_seed=True,
            new_reference_rule_business_runs=0, new_training=0, NOMA=False, VQ=False, P2=False,
            tape_sha256=p['parent']['recovery']['eval_tape_sha256'],
            source_actor_checkpoint=p['parent']['recovery']['checkpoint_sha256'],
            evaluation_sampling_menu_calls=sampler.menu_calls if sampler else None)
        atomic(OUT/'results.json', result); publisher.close()
    return 0 if result['complete'] else 1


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare','supervise','worker','fixture-child'])
    args=parser.parse_args()
    if args.command=='prepare': prepare()
    elif args.command=='supervise':
        from r20_6g_tsn.research.kj1_durable_meter_v5 import supervise
        sys.exit(supervise(OUT))
    elif args.command=='fixture-child': fixture_child()
    else: sys.exit(worker())

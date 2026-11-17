"""Approved <=170s recovery from the admitted complete1002.286ms state.

No prefix replay, training, rule rerun, new seed or automatic retry. Scientific
selection and environment operations are inherited unchanged; guard I/O is
returned to the predecessor's0.1s cadence with an every-call wall deadline.
"""
import time
ENTER = time.perf_counter()
import gc
import json
import os
from pathlib import Path
import sys
import traceback
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic, read, sha

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT/'r20_6g_tsn/artifacts'
PREV = ART/'kj1_deterministic_recovery_v1_20261031'
RULE = ART/'kj1_stochastic_evaluation_v1_20261031/EVAL_RULE.projected.receipt.json'
OUT = ART/'kj1_checkpoint_tail_v1_20261031'
MODULE = 'r20_6g_tsn.research.kj1_checkpoint_tail_v1'


def require(value, reason):
    if not value: raise ValueError(reason)


class Guard:
    def __init__(self, deadline, stop, poll, *, clock=time.perf_counter):
        self.deadline, self.stop, self.poll, self.clock = deadline, stop, poll, clock
        self.next_check = 0.
        self.external_checks = 0

    def __call__(self):
        now = self.clock()
        if now >= self.deadline: raise TimeoutError('TAIL_REGISTERED_WALL_LIMIT')
        if now < self.next_check: return
        self.next_check = now+.1
        self.external_checks += 1
        if self.stop(): raise RuntimeError('COOPERATIVE_STOP')
        self.poll(now)


def validate_guard():
    now = [0.]; stopped = [False]; reads = []; polls = []
    def stop(): reads.append(now[0]); return stopped[0]
    guard = Guard(1., stop, lambda x: polls.append(x), clock=lambda: now[0])
    for value in (0., .01, .099, .1, .199, .2): now[0]=value; guard()
    require(reads == [0., .1, .2] and polls == reads, 'guard I/O cadence')
    now[0]=1.
    try: guard()
    except TimeoutError: pass
    else: raise AssertionError('wall boundary bypassed')
    require(reads == [0., .1, .2], 'wall check must precede throttled I/O')
    now[0]=.31; stopped[0]=True
    try: guard()
    except RuntimeError as error: require(str(error)=='COOPERATIVE_STOP', 'stop reason')
    else: raise AssertionError('cooperative stop ignored')
    return dict(every_call_wall_check=True, filesystem_cadence_seconds=.1,
        cooperative_stop_checked_at_next_poll=True, source='same0.1s cadence as stochastic predecessor')


def prepare():
    require(not (OUT/'protocol.json').exists(), 'one approved tail attempt')
    old = read(PREV/'protocol.json'); ledger = read(PREV/'review.json')
    require(ledger['remaining_conservative_seconds'] >= 170, 'remaining original envelope insufficient')
    inputs = dict(old['inputs'])
    for file in (Path(__file__), OUT/'PLAN.md', PREV/'protocol.json', PREV/'review.json',
                 PREV/'results.json', PREV/'settlement.json', PREV/'saved_state_admission.json',
                 PREV/'stopped_complete_boundary.json', PREV/'stopped_complete_boundary.pkl.gz',
                 PREV/'suffix_actions.jsonl'):
        inputs[file.relative_to(ROOT).as_posix()] = sha(file)
    for path, digest in inputs.items(): require(sha(ROOT/path)==digest, 'changed frozen input: '+path)
    atomic(OUT/'authorization.json', dict(user_reply='允许原预算内恢复', new_total_budget_seconds=0,
        one_engineering_recovery_seconds=170, source='residual original2400s envelope',
        no_prefix_replay=True, no_training=True, no_rule_rerun=True, no_automatic_retry=True))
    p = dict(id='KJ1_CHECKPOINT_LAST8_CONTROLS_RECOVERY_20261031', inputs=inputs,
        parent_recovery=old, inherited=ledger, authorization_sha256=sha(OUT/'authorization.json'),
        interpreter_sha256=old['interpreter_sha256'],
        budget=dict(wall_seconds=170, active_seconds=150, closeout_seconds=20,
            identity_cap_seconds=ledger['identity_authorized_cap_seconds'],
            aggregate_RSS_bytes=2*1024**3, output_bytes=old['budget']['output_bytes']),
        source_checkpoint=read(PREV/'stopped_complete_boundary.json'),
        max_new_selections=68, max_new_grants=60, max_control_occasions=8,
        old_stops_preserved=True, unknown_thresholds=dict(rho=None, delta=None, epsilon=None))
    atomic(OUT/'protocol.json', p)
    atomic(OUT/'spec.json', dict(module=MODULE, args=['worker'],
        workload='APPROVED_LAST8_CONTROLS_FROM_COMPLETE_CHECKPOINT', wall_cap_seconds=170,
        cooperative_grace_seconds=2, journal_interval_seconds=1, aggregate_RSS_bytes=2*1024**3,
        inherited_lower=ledger['cumulative_charge_lower_seconds'],
        inherited_occupancy=ledger['cumulative_conservative_occupancy_seconds'],
        inherited_evidence=str(OUT/'protocol.json'), inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
        billing_entry_perf=ENTER, billing_entry_utc_ns=time.time_ns(), business_endpoint_accesses=None))
    atomic(OUT/'binding.json', dict(spec_sha256=sha(OUT/'spec.json')))
    print(json.dumps(dict(status='APPROVED_FROZEN', wall_seconds=170,
        unchanged_identity_cap_seconds=p['budget']['identity_cap_seconds'])), flush=True)


def worker():
    p=read(OUT/'protocol.json'); spec=read(OUT/'spec.json'); start=spec['billing_entry_perf']
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    publisher=AppendProgress(OUT/'progress.jsonl')
    phase='IMPORT_VALIDATE'; next_progress=0.; next_output_check=0.; runner=policy=session=sampler=None
    loop={}; tail_rows=0; log=None; pending_rng=None; qualified=False; checkpoint=None; selection_seconds=0.
    source=p['parent_recovery']['parent']; result=None
    def poll(now):
        nonlocal next_progress, next_output_check
        if now < next_progress: return
        if now >= next_output_check:
            from r20_6g_tsn.research.kj1_output_size_scan_v1 import output_size_bytes
            require(output_size_bytes(OUT)<=p['budget']['output_bytes'], 'tail output cap')
            next_output_check=now+10
        publisher.publish(dict(phase=phase, current_tick=getattr(getattr(runner,'runtime',None),'tick',None),
            new_actions=tail_rows, selections=loop.get('selection_attempts'), grants=loop.get('grants'),
            elapsed_seconds=now-start, optimizer_updates=0))
        next_progress=now+1
    stopfile=OUT/'STOP_REQUEST.json'
    guard=Guard(start+150, stopfile.exists, poll)
    try:
        require(sha(OUT/'authorization.json')==p['authorization_sha256'], 'approval binding')
        for path, digest in p['inputs'].items(): guard(); require(sha(ROOT/path)==digest, 'changed input: '+path)
        guard_checks=validate_guard()
        from r20_6g_tsn.research import kj1_deterministic_recovery_core_v1 as K
        from r20_6g_tsn.research import kj1_stochastic_evaluation_v1 as old_entry
        from r20_6g_tsn.research.kj1_frozen_last_evaluation_v1 import restore_and_validate, assert_unchanged
        from r20_6g_tsn.research.kj1_frozen_probability_evaluator_v1 import FrozenProbabilityEvaluator
        from r20_6g_tsn.research.kj1_completed_update_restore_v1 import _equal_tree
        from r20_6g_tsn.research.kj1_stage_reuse_v1 import comparison_contract, verify_receipt, validate_outcome
        import torch
        torch.set_num_threads(1); K.bind_profile(); old_entry.OUT=OUT; old_entry.no_console('worker')
        K.S.FAULT_SINK=lambda snapshot: atomic(OUT/'private_scope_snapshot.json', dict(phase=phase, snapshot=snapshot))
        policy, session=restore_and_validate(source, guard, OUT)
        rule=verify_receipt(read(RULE), comparison_contract(source))
        binding=p['source_checkpoint']['binding']
        require(binding['protocol_sha256']==sha(PREV/'protocol.json'), 'source protocol changed')
        saved=K.load_checkpoint(PREV, p['source_checkpoint'], binding, guard)
        runner=saved['runner']; loop=saved['loop']; _equal_tree(saved['session'], session, 'saved complete LAST')
        require(loop==read(PREV/'results.json')['loop'] and runner.runtime.tick==30790224 and runner.public.used==4,
            'admitted stopped boundary changed')
        require(len(runner._source_rows)==len(runner.runtime._messages)==11500, 'source denominator')
        require(sha(PREV/'suffix_actions.jsonl')==saved['journal']['suffix_sha256'], 'prior suffix journal changed')
        require(sha(ROOT/p['parent_recovery']['prefix']['actions'])==saved['journal']['prefix_sha256'], 'prior prefix changed')
        initial_tick=runner.runtime.tick; initial_grants=loop['grants']; initial_attempts=loop['selection_attempts']
        ticks=tuple(K.C.control_ticks())
        require(loop['open'] and ticks[loop['control_index']]==initial_tick and len(ticks)-loop['control_index']==8,
            'last8 control position')

        phase='GUARD_AND_UNCOMMITTED_POLICY_EQUIVALENCE'
        # Compare original dense checks versus restored0.1s checks on copies.
        # The real resumed adapter and RNG are not consumed by this query.
        left, right=K.clone(runner.public), K.clone(runner.public)
        a, b=FrozenProbabilityEvaluator(policy), FrozenProbabilityEvaluator(policy)
        a.generator.set_state(saved['rng']); b.generator.set_state(saved['rng'])
        dense_checks=[0]
        def dense_guard():
            if time.perf_counter()>=start+150: raise TimeoutError('TAIL_REGISTERED_WALL_LIMIT')
            dense_checks[0]+=1
            if stopfile.exists(): raise RuntimeError('COOPERATIVE_STOP')
        left.guard=dense_guard; right.guard=guard
        policy.guard=dense_guard; began=time.perf_counter()
        x=K.H.select(a, left, deterministic=False); dense_seconds=time.perf_counter()-began
        policy.guard=guard; began=time.perf_counter()
        y=K.H.select(b, right, deterministic=False); throttled_seconds=time.perf_counter()-began
        require(x[0]==y[0] and x[1]==y[1] and torch.equal(a.generator.get_state(),b.generator.get_state()),
            'guard repair changed complete policy record/action/RNG')
        require(left.menu().rows==right.menu().rows and left.menu().cohorts==right.menu().cohorts, 'full physical permissions')
        assert_unchanged(policy, session, source['recovery'])
        atomic(OUT/'technical.json', dict(complete=True, guard=guard_checks,
            actual_stopped_public_state=True, ordered_factorized_record_features_probabilities_action_RNG_exact=True,
            actual_evaluation_rng_not_consumed=True, actual_environment_not_advanced=True,
            dense_guard_calls=dense_checks[0], dense_seconds=dense_seconds,
            throttled_seconds=throttled_seconds, no_full_trajectory_speedup_claim=True))
        del left,right,a,b,x,y; gc.collect()
        sampler=FrozenProbabilityEvaluator(policy); sampler.generator.set_state(saved['rng']); sampler.menu_calls=saved['menu_calls']
        runner.bind(guard); qualified=True; phase='LAST8_CONTROL_OCCASIONS'
        log=(OUT/'tail_actions.jsonl').open('x', encoding='utf-8', newline='\n')
        while loop['control_index']<len(ticks):
            guard()
            if not loop['open']:
                runner.advance(ticks[loop['control_index']]); loop['open']=True
            loop['selection_attempts']+=1
            require(loop['selection_attempts']<=26676 and loop['selection_attempts']-initial_attempts<=68,
                'inherited/remaining selection cap')
            pending_rng=(sampler.generator.get_state().clone(), sampler.menu_calls)
            began=time.perf_counter()
            try: action,_,_,_,_=K.H.select(sampler,runner.public,deterministic=False)
            finally: selection_seconds+=time.perf_counter()-began
            runner.check_action(action, common=False); row=K.action_row(runner,action)
            if action.kind=='advance':
                runner.stable=False; loop['open']=False; loop['control_index']+=1
            else:
                runner.commit(action); runner.stable=False; loop['grants']+=1
                require(loop['grants']<=23712 and loop['grants']-initial_grants<=60, 'inherited/remaining DG cap')
            loop['journal_rows']+=1; tail_rows+=1
            log.write(json.dumps(row,separators=(',',':'))+'\n'); pending_rng=None; runner.stable=True
        runner.advance(K.C.CHARGED_END); guard()
        runner.costs.update(select_close_calls=loop['selection_attempts'], DG_commits=loop['grants'])
        evaluation=runner.evaluate(guard)
        outcome=dict(complete=True, evaluation=evaluation, role='EVAL/0', tape_sha256=binding['tape_sha256'],
            selections=loop['selection_attempts'], grants=loop['grants'], resumed_from_ms=initial_tick/K.A.MS,
            final_ms=runner.runtime.tick/K.A.MS, cost_scope='this file does not replace inherited phase ledgers')
        validate_outcome(outcome,comparison_contract(source)); assert_unchanged(policy,session,source['recovery']); guard()
        baseline=rule['outcome']['evaluation']; delta={k:evaluation['classes'][k]['timely']-baseline['classes'][k]['timely'] for k in baseline['classes']}
        result=dict(status='COMPLETE_CHECKPOINT_TAIL_EVALUATION',complete=True,outcome=outcome,
            evaluation=evaluation,rule_evaluation=baseline,paired_delta_timely=evaluation['timely']-baseline['timely'],
            paired_delta_classes=delta,descriptive_protected_signal=evaluation['timely']>baseline['timely'] and min(delta.values())>=0,
            formal_contract_PASS=None,unknown_thresholds=p['unknown_thresholds'],independent_confirmation=False)
    except BaseException as error:
        if pending_rng is not None and runner is not None and runner.stable:
            sampler.generator.set_state(pending_rng[0]);sampler.menu_calls=pending_rng[1]
        result=dict(status='INCOMPLETE_CHECKPOINT_TAIL_STOP',complete=False,reason=str(error),traceback=traceback.format_exc(),
            phase=phase,evaluation=None,paired_delta_timely=None,paired_delta_classes=None,formal_contract_PASS=None)
    finally:
        phase='SAVE_CLOSEOUT'; guard.deadline=start+168
        if log is not None: log.flush();os.fsync(log.fileno());log.close();log=None
        if qualified and runner.stable and not runner._critical and time.perf_counter()<start+165:
            try:
                new_binding=dict(protocol_sha256=sha(OUT/'protocol.json'),tape_sha256=binding['tape_sha256'],
                    source_complete_checkpoint_sha256=p['source_checkpoint']['sha256'],LAST_sha256=binding['LAST_sha256'])
                now=time.perf_counter()-start
                checkpoint=K.save_checkpoint(OUT,'complete_endpoint' if result['complete'] else 'stopped_complete_boundary',
                    dict(runner=runner,loop=dict(loop),session=session,rng=sampler.generator.get_state().clone(),
                        menu_calls=sampler.menu_calls,journal=dict(parent_checkpoint=p['source_checkpoint'],
                            tail_rows=tail_rows,tail_sha256=sha(OUT/'tail_actions.jsonl'))),new_binding,
                    dict(inherited_project_lower=p['inherited']['cumulative_charge_lower_seconds'],
                        inherited_project_upper=p['inherited']['cumulative_conservative_occupancy_seconds'],
                        new_recorded_seconds_at_checkpoint=now,remaining_package_seconds=max(0,170-now),
                        identity_cap=p['budget']['identity_cap_seconds'],official_final_fee_source='settlement.json'))
            except BaseException as error: result.update(complete=False,checkpoint_error=repr(error))
        if policy is not None:
            try:
                policy.guard=guard
                assert_unchanged(policy,session,source['recovery'])
                result['frozen_model_Adam_original_Generator_unchanged']=True
            except BaseException as error:result.update(complete=False,frozen_state_error=repr(error))
        elapsed=time.perf_counter()-start
        if result['complete'] and (checkpoint is None or elapsed>=168):
            result.update(complete=False,reason='FINAL_SAVE_OR_CLOSEOUT_LIMIT')
        result.update(optimizer_updates=0,training_updates=0,new_training=0,NOMA=False,P2=False,VQ=False,
            old_stops_preserved=True,no_automatic_retry=True,new_prefix_replays=0,new_rule_business_runs=0,
            source_checkpoint_sha256=p['source_checkpoint']['sha256'],tail_actions=tail_rows,loop=loop,
            last_tick=getattr(getattr(runner,'runtime',None),'tick',None),recorded_package_seconds=elapsed,
            tail_select_seconds=selection_seconds,guard_external_checks=guard.external_checks,
            final_checkpoint=checkpoint,evaluation_sampling_menu_calls=sampler.menu_calls if sampler else None)
        atomic(OUT/'results.json',result);publisher.close()
    return 0 if result['complete'] else 1


def admit():
    """Seal reusable outcome only after final zero-update metered completion."""
    began=time.perf_counter()
    from r20_6g_tsn.research.kj1_stage_reuse_v1 import evaluation_receipt,comparison_contract,seal,aggregate
    p=read(OUT/'protocol.json');s=read(OUT/'settlement.json');r=read(OUT/'results.json')
    require(s['final'] and s['target_return_code']==0 and s['training_updates_exact'] and s['training_updates']==0,
        'successful metered zero-update exit required')
    require(r['complete'] and r['frozen_model_Adam_original_Generator_unchanged'], 'complete frozen result required')
    source=p['parent_recovery']['parent']
    files=[OUT/name for name in ('protocol.json','results.json','settlement.json','technical.json',
        'tail_actions.jsonl','complete_endpoint.json','complete_endpoint.pkl.gz')]
    files.extend([PREV/'stopped_complete_boundary.pkl.gz',PREV/'suffix_actions.jsonl',
        ROOT/p['parent_recovery']['prefix']['actions']])
    artifacts={f.relative_to(ROOT).as_posix():sha(f) for f in files}
    payload=evaluation_receipt('EVAL_FINAL_RL',r['outcome'],comparison_contract(source),artifacts,
        OUT.relative_to(ROOT).as_posix(),source['recovery']['checkpoint_sha256'])['payload']
    payload.update(environment_resume=True,restore_kind='verified complete deterministic state, not model-only partial',
        old_stops_preserved=True,execution_lineage=[
            'r20_6g_tsn/artifacts/kj1_stochastic_evaluation_v1_20261031/evaluation',
            PREV.relative_to(ROOT).as_posix(),OUT.relative_to(ROOT).as_posix()])
    receipt=seal(payload)
    paired=aggregate(read(RULE),receipt)
    require(s['phase_charged_seconds']+time.perf_counter()-began<170,'tail package closing budget')
    atomic(OUT/'EVAL_FINAL_RL.receipt.json',receipt);atomic(OUT/'paired.json',paired)
    atomic(OUT/'admission.json',dict(status='ADMITTED_COMPLETE_FROZEN_EVALUATION',
        recorded_seconds=time.perf_counter()-began,training_updates=0,business_reruns=0,
        original2400_budget_cap_unchanged=True,receipt_sha256=sha(OUT/'EVAL_FINAL_RL.receipt.json')))
    print(json.dumps(paired),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','worker','supervise','admit'])
    args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='supervise':
        from r20_6g_tsn.research.kj1_durable_meter_v5 import supervise
        sys.exit(supervise(OUT))
    elif args.command=='admit':admit()
    else:sys.exit(worker())

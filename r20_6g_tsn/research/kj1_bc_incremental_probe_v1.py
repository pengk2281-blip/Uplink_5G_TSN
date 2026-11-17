"""One bounded BC/engineering package; no full business comparison or PPO.

prepare prospectively freezes source/data identity and one finite wall budget.
worker is dispatched once by the independent windowless supervisor. Restored
TRAIN roots are separate copies, never continuation of an old stopped task.
"""
import time
ENTER = time.perf_counter()
import copy
import gc
import json
import os
from pathlib import Path
import pickle
import sys
import traceback
from collections import Counter
from fractions import Fraction
from r20_6g_tsn.research.kj1_durable_meter_v5 import atomic, read, sha

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT/'r20_6g_tsn/artifacts'
OUT = ART/'kj1_bc_incremental_v1_20261101'
OLD = ART/'kj1_td_vq_pair_v1_20261031'
RTG = ART/'kj1_rtg_recovery_v1_20261101'
IDENTITY = 'KJ1_COMMON_BC_INCREMENTAL_BOUNDED_20261101'
MODULE = 'r20_6g_tsn.research.kj1_bc_incremental_probe_v1'
METER = ROOT/'r20_6g_tsn/research/kj1_bc_incremental_meter_v1.py'
FIXTURES = ((OLD/'no_vq_TRAIN0','rolling_0'), (OLD/'vq_TRAIN0','rolling_0'),
            (RTG/'no_vq_TRAIN1','rolling_1'), (RTG/'vq_TRAIN1','rolling_1'))


def require(value, reason):
    if not value:
        raise ValueError(reason)


def dump_pickle(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    with temp.open('wb') as stream:
        pickle.dump(value, stream, protocol=5)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)
    return dict(file=path.name, sha256=sha(path), bytes=path.stat().st_size)


def prepare():
    require(not (OUT/'protocol.json').exists(), 'no automatic protocol replacement')
    old = read(RTG/'protocol.json')
    prior = read(RTG/'settlement.json')
    fixtures = []
    files = [OUT/'PLAN.md', ROOT/'goals.md', ROOT/'THESIS_GOALS.md', RTG/'protocol.json', RTG/'settlement.json']
    for folder, name in FIXTURES:
        receipt = read(folder/(name+'.json'))
        require(receipt['binding']['role'].startswith('TRAIN/'), 'TRAIN assets only')
        require(sha(folder/receipt['file']) == receipt['sha256'], 'source checkpoint hash')
        fixtures.append(dict(folder=folder.relative_to(ROOT).as_posix(), name=name,
                             receipt=receipt))
        files += [folder/(name+'.json'), folder/receipt['file']]
    # Freeze all implementation/config dependencies once. No old input is edited.
    files += sorted((ROOT/'r20_6g_tsn/research').glob('*.py'))
    files += sorted((ROOT/'r20_6g_tsn/configs').rglob('*.json'))
    files += [ROOT/'r20_6g_tsn/tools/start_kj1_bc_incremental_task.ps1']
    inputs = {f.relative_to(ROOT).as_posix(): sha(f) for f in files}
    protocol = dict(id=IDENTITY, inputs=inputs, fixtures=fixtures,
        learning=old['learning'], seed=old['seed'], limits=old['limits'],
        new_wall_cap_seconds=1200, closeout_seconds=180, old_balance_added=0,
        fit_fixture=0, heldout_fixture=2, fit_labels=128, heldout_labels=64,
        equivalence_steps_per_fixture=18, expected_retained_bc_updates=16,
        original_constraints=old['original_constraints'], unknown_thresholds=old['unknown_thresholds'],
        source_scope='two distinct TRAIN tapes; late saved states; no EVAL or confirmation access',
        full_business_comparison=False, PPO_updates=0, tuning=False, automatic_restart=False,
        scientific_change='one common actor-only BC initialization with primary-rank-equivalent public teacher targets',
        engineering_change='exact dependency/geometry feature and witness reuse; no candidate removal',
        prior=prior, teacher_source='existing PublicDebtAdapter.rule_select; no private arguments',
        bc_source='https://imitation.readthedocs.io/en/latest/algorithms/bc.html')
    atomic(OUT/'protocol.json', protocol)
    frozen = OUT/'frozen_sources'; frozen.mkdir()
    for name in ('kj1_bc_incremental_probe_v1.py','kj1_bc_incremental_menu_v1.py',
                 'kj1_causal_teacher_bc_v1.py','kj1_bc_incremental_meter_v1.py'):
        (frozen/name).write_bytes((ROOT/'r20_6g_tsn/research'/name).read_bytes())
    start = time.perf_counter(); pre = start-ENTER
    spec = dict(module=MODULE, args=['worker'], whole_new_cap_seconds=1200,
        prelaunch_new_seconds=pre, wall_cap_seconds=1200-pre,
        cooperative_grace_seconds=180, journal_interval_seconds=1,
        aggregate_RSS_bytes=2*1024**3, billing_entry_perf=start, billing_entry_utc_ns=time.time_ns(),
        inherited_lower=prior['cumulative_charge_lower_seconds']+pre,
        inherited_occupancy=prior['cumulative_conservative_occupancy_seconds']+pre,
        inherited_evidence=str(OUT/'protocol.json'), inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(METER),
        parent_meter_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'))
    atomic(OUT/'spec.json', spec)
    atomic(OUT/'binding.json', dict(spec_sha256=sha(OUT/'spec.json')))
    from r20_6g_tsn.research.kj1_bc_incremental_meter_v1 import validate_spec
    validate_spec(OUT)
    print(json.dumps(dict(ready=True, new_total_cap=1200, prelaunch_seconds=pre,
                         protocol_sha256=sha(OUT/'protocol.json'))))


def load_fixture(fixture, protocol, guard):
    from r20_6g_tsn.research.kj1_td_vq_runner_v1 import TDSession
    from r20_6g_tsn.research.kj1_td_vq_public_v1 import PublicDebtAdapter
    receipt = fixture['receipt']
    learner = fixture_learner(protocol, receipt['binding'], guard)
    session, _ = TDSession.restore(ROOT/fixture['folder'], receipt,
        binding=receipt['binding'], learner=learner, guard=guard)
    require(len(session.runner._source_rows) == 11500, 'complete source denominator must remain')
    require(session.runner.role.startswith('TRAIN/'), 'teacher/equivalence must use TRAIN only')
    # Reference implementation, not predecessor's failed same-query optimization.
    session.runner.public.__class__ = PublicDebtAdapter
    return session


def fixture_learner(protocol, binding, guard):
    from r20_6g_tsn.research.kj1_td_joint_learner_v1 import TDJointLearner
    from r20_6g_tsn.research.kj1_td_vq_public_v1 import FEATURE_NAMES
    return TDJointLearner(protocol['learning'], seed=protocol['seed'], feature_names=FEATURE_NAMES,
        max_buffer_bytes=protocol['limits']['replay_bytes'], guard=guard, allow_updates=False,
        training_identity=binding['training_identity'])


def step_with(session, selector):
    """TDSession.step with explicit selector injection; identical transition body."""
    from r20_6g_tsn.research import kj1_deterministic_recovery_core_v1 as K
    from r20_6g_tsn.research.kj1_td_joint_learner_v1 import Counted31Distribution
    import torch
    require(not session.loop['complete'], 'technical suffix reached full terminal unexpectedly')
    if not session.loop['open']:
        i = session.loop['control_index']
        require(i < len(session.ticks), 'bounded suffix must not run complete trajectory')
        session.runner.advance(session.ticks[i]); session._pay_previous()
        session.loop['open'] = True
    with session.runner.transition():
        action, row, root, child, parts = selector(session.learner, session.runner.public)
        session.runner.check_action(action)
        row.update(K.action_row(session.runner, action)); row['reward'] = Fraction(0)
        nbytes = len(row['root_payload'])+len(row['child_payload'] or b'')
        require(session.payload_bytes+nbytes <= session.learner.max_buffer_bytes, 'full replay buffer cap')
        # All queried logical actions are captured before the view becomes stale.
        menus = [None if m is None else (m.options, tuple(m.feature_bytes),
            m.counts.tobytes(), m.inverse.tobytes()) for m in
            ((root.menu if root is not None else child), child if root is not None else None)]
        with torch.no_grad():
            for n,m in enumerate(((root.menu if root is not None else child), child if root is not None else None)):
                if m is not None:
                    dist=Counted31Distribution(session.learner.model,m.features,m.multiplicities)
                    menus[n] += (dist.group_probs.numpy().tobytes(),
                        dist.individual_log_probs.numpy().tobytes(), dist.value.numpy().tobytes())
        if action.kind == 'advance':
            session.loop['open'] = False; session.loop['control_index'] += 1
        else:
            session.runner.commit(action); session.loop['grants'] += 1
        session.rows.append(row); session.payload_bytes += nbytes
        session.loop['journal_rows'] += 1; session.loop['selection_attempts'] += 1
    return action, row, parts, menus


def equivalence(protocol, guard, publish):
    import torch
    from r20_6g_tsn.research import kj1_bc_incremental_menu_v1 as fast
    from r20_6g_tsn.research import kj1_td_vq_public_v1 as ref
    from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest
    from r20_6g_tsn.research import kj1_td_vq_pair_v1 as P
    from r20_6g_tsn.research.kj1_td_vq_runner_v1 import TDSession
    results = []
    for index, fixture in enumerate(protocol['fixtures']):
        guard(); publish('EQUIVALENCE', fixture=index)
        a = load_fixture(fixture, protocol, guard)
        b = load_fixture(fixture, protocol, guard); fast.install(b.runner.public)
        times = Counter(); components = {'reference': Counter(), 'optimized': Counter()}
        boundaries = 0; modes = Counter(); actions = Counter()
        debt_entries = sum(x.active for x in a.runner.public.debt.entries.values())
        for j in range(protocol['equivalence_steps_per_fixture']):
            guard()
            # Alternate execution order to avoid always favoring the warmed second path.
            pairs = [('reference', a, ref.select), ('optimized', b, fast.select)]
            if j % 2: pairs.reverse()
            values = {}
            for key, session, selector in pairs:
                began = time.perf_counter(); values[key] = step_with(session, selector)
                times[key] += time.perf_counter()-began
                components[key].update(values[key][2])
            left, right = values['reference'], values['optimized']
            require(left[:2] == right[:2] and left[3] == right[3],
                    f'complete queried menu/features/action/probability mismatch fixture={index} step={j}')
            require(torch.equal(a.learner.generator.get_state(), b.learner.generator.get_state()), 'RNG mismatch')
            modes[left[1]['mode']] += 1; actions[left[0].kind] += 1
            boundaries += left[0].kind == 'advance'
        require(boundaries >= 1, 'observe transition not covered')
        require(content_digest(a.semantic_digest()) == content_digest(b.semantic_digest()), 'environment/endpoint/VQ mismatch')
        folder = OUT/('restore_fixture_'+str(index)); folder.mkdir()
        receipt = b.save(folder, 'state', accounting={'scope':'bounded equivalence only'})
        c_learner = fixture_learner(protocol, b.binding, guard)
        c, _ = TDSession.restore(folder, receipt, binding=b.binding, learner=c_learner, guard=guard)
        require(type(c.runner.public) is fast.IncrementalAdapter, 'optimized adapter not restored')
        left = step_with(b, fast.select); right = step_with(c, fast.select)
        require(left[:2] == right[:2] and left[3] == right[3], 'saved next-choice mismatch')
        require(content_digest(b.semantic_digest()) == content_digest(c.semantic_digest()), 'saved full environment mismatch')
        result = dict(fixture=index, passed=True, steps=18, restored_next_step=True,
            observe_boundaries=boundaries, modes=dict(modes), actions=dict(actions),
            initial_active_debt_entries=debt_entries, times=dict(times),
            selection_components={k:dict(v) for k,v in components.items()},
            incremental_work=dict(b.runner.public.incremental_cost),
            scope='all logical options and binary32 rows in every visited complete root/child menu')
        results.append(result); atomic(OUT/'equivalence.json', dict(complete=len(results)==4, fixtures=results))
        del a,b,c,c_learner
        gc.collect()
    return results


def collect_labels(protocol, which, guard, publish):
    from r20_6g_tsn.research.kj1_causal_teacher_bc_v1 import causal_teacher_label
    fixture = protocol['fixtures'][protocol[which+'_fixture']]
    session = load_fixture(fixture, protocol, guard)
    runner = session.runner
    source = dict(role='TRAIN', source_id=fixture['folder']+'/'+fixture['name'],
        checkpoint_sha256=fixture['receipt']['sha256'],
        tape_sha256=fixture['receipt']['binding']['tape_sha256'], split=which)
    samples=[]; rows=[]; started=time.perf_counter()
    for i in range(protocol[which+'_labels']):
        guard()
        if not session.loop['open']:
            require(session.loop['control_index'] < len(session.ticks), 'label suffix exceeded source horizon')
            runner.advance(session.ticks[session.loop['control_index']]); session.loop['open']=True
        # The teacher's complete argument is the public adapter. It receives no runner.
        action, metadata, sample = causal_teacher_label(runner.public, source=source, guard=guard)
        if i==0:
            original_mask=runner.public.use_vq
            try:
                runner.public.use_vq=not original_mask
                require(runner.public.rule_select()==action, 'teacher depends on VQ mask')
            finally:
                runner.public.use_vq=original_mask
            metadata['teacher_mask_invariance_checked']=True
        runner.check_action(action)
        with runner.transition():
            if action.kind=='advance':
                session.loop['open']=False; session.loop['control_index']+=1
            else:
                runner.commit(action)
        samples.append(sample); rows.append(metadata)
        with (OUT/(which+'_labels.jsonl')).open('a',encoding='utf-8') as log:
            log.write(json.dumps(metadata,ensure_ascii=False)+'\n')
        if (i+1)%16==0:
            dump_pickle(OUT/(which+'_samples.pkl'), samples)
            publish('LABELS', split=which, completed=i+1, target=protocol[which+'_labels'])
    asset=dump_pickle(OUT/(which+'_samples.pkl'), samples)
    result=dict(complete=True, samples=len(samples), elapsed_seconds=time.perf_counter()-started,
        kinds=dict(Counter(x['action_kind'] for x in rows)), modes=dict(Counter(x['mode'] for x in rows)),
        teacher_seconds=sum(x['teacher_rule_seconds'] for x in rows),
        mapping_tie_seconds=sum(x['mapping_and_tie_seconds'] for x in rows),
        begin_tick=fixture['receipt']['tick'], end_tick=runner.public.tick, source=source, asset=asset,
        full_business_result=None)
    atomic(OUT/(which+'_collection.json'), result)
    return samples, result


def worker():
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    protocol=read(OUT/'protocol.json'); spec=read(OUT/'spec.json')
    deadline=spec['billing_entry_perf']+spec['wall_cap_seconds']-180
    updates=0; technical=0; phase='INPUT_CHECK'; stage_times={}; results={}; trainer=None; scratch=None
    journal=AppendProgress(OUT/'progress.jsonl')
    def guard():
        if time.perf_counter()>=deadline or (OUT/'STOP_REQUEST.json').exists():
            raise TimeoutError('bounded package active limit/stop request')
    def publish(name, **fields):
        journal.publish(dict(stage=name, optimizer_updates=updates+technical,
            retained_bc_updates=updates, technical_optimizer_updates=technical, **fields))
    def timed(name, fn):
        nonlocal phase
        phase=name; publish(name); start=time.perf_counter()
        try: return fn()
        finally:
            stage_times[name]=time.perf_counter()-start
            atomic(OUT/'stages.json',dict(current=name,seconds=stage_times))
    try:
        atomic(OUT/'worker_started.json',dict(pid=os.getpid(),protocol_sha256=sha(OUT/'protocol.json')))
        for path,digest in protocol['inputs'].items():
            guard(); require(sha(ROOT/path)==digest,'frozen input changed '+path)
        import torch
        from r20_6g_tsn.research import kj1_td_vq_pair_v1 as P
        P.configure()
        from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest
        from r20_6g_tsn.research.kj1_causal_teacher_bc_v1 import BoundedBC,representation_audit,evaluate_bc
        initial=timed('INITIAL_IDENTITY',lambda:load_fixture(protocol['fixtures'][0],protocol,guard))
        state=initial.learner.snapshot()
        require(state['updates']==0 and not state['optimizer']['state'] and
            state['update_cursor'] is None and not state['started_replays'], 'zero-update source required')
        twin=load_fixture(protocol['fixtures'][1],protocol,guard)
        require(P.same_state(state['model'],twin.learner.snapshot()['model']) and
            P.same_state(state['optimizer'],twin.learner.snapshot()['optimizer']), 'initial two-arm model/Adam mismatch')
        model=copy.deepcopy(initial.learner.model)
        atomic(OUT/'initial_identity.json',dict(initial_parameter_digest=initial.learner.parameter_digest(),
            shared_model_Adam=True, zero_updates=True, old_permission_gates_unchanged=True))
        del initial,twin,state
        gc.collect()
        results['equivalence']=timed('EQUIVALENCE',lambda:equivalence(protocol,guard,publish))
        fit,fit_info=timed('FIT_LABELS',lambda:collect_labels(protocol,'fit',guard,publish))
        held,held_info=timed('HELDOUT_LABELS',lambda:collect_labels(protocol,'heldout',guard,publish))
        audit=timed('REPRESENTATION',lambda:representation_audit(fit+held,guard=guard))
        atomic(OUT/'representation.json',audit)
        trainer=BoundedBC(model,fit,protocol['learning'],seed=protocol['seed'],training_identity=IDENTITY+'/BC',guard=guard)
        before=timed('BC_BEFORE',lambda:dict(fit=evaluate_bc(trainer.model,fit,guard=guard),
                                            heldout=evaluate_bc(trainer.model,held,guard=guard)))
        atomic(OUT/'bc_before.json',before)
        phase='BC_FIT'; began=time.perf_counter(); publish(phase)
        while not trainer.complete:
            guard(); prior=trainer.snapshot() if trainer.updates==0 else None
            trainer.step(); updates=trainer.updates
            receipt=dump_pickle(OUT/'bc_latest.pkl',trainer.snapshot())
            atomic(OUT/'bc_latest.json',dict(**receipt,retained_bc_updates=updates,identity=IDENTITY+'/BC'))
            publish('BC_FIT',epoch=trainer.epoch)
            if prior is not None:
                scratch=BoundedBC(model,fit,protocol['learning'],seed=protocol['seed'],training_identity=IDENTITY+'/BC',guard=guard)
                scratch.restore_snapshot(pickle.loads(pickle.dumps(prior))); scratch.step(); technical=scratch.updates
                require(P.same_state(trainer.snapshot(),scratch.snapshot()),'BC batch-boundary Adam/RNG/cursor mismatch')
                atomic(OUT/'bc_resume.json',dict(passed=True,extra_discarded_technical_updates=1))
        stage_times['BC_FIT']=time.perf_counter()-began
        require(updates==protocol['expected_retained_bc_updates'],'frozen BC schedule incomplete')
        after=timed('BC_AFTER',lambda:dict(fit=evaluate_bc(trainer.model,fit,guard=guard),
                                         heldout=evaluate_bc(trainer.model,held,guard=guard)))
        atomic(OUT/'bc_after.json',after)
        # Both future arms receive the same common model/optimizer. No PPO import implied.
        common=trainer.snapshot(); copies={arm:copy.deepcopy(common) for arm in ('no_vq','vq')}
        require(P.same_state(copies['no_vq'],copies['vq']), 'common BC forks differ')
        for network in (trainer.model.actor,trainer.model.critic):
            first=next(x for x in network if isinstance(x,torch.nn.Linear))
            require(torch.count_nonzero(first.weight[:,28:31]).item()==0,'VQ neutral initialization lost')
        atomic(OUT/'common_fork.json',dict(identical_model_Adam_rng_cursor=True,
            common_snapshot_sha256=sha(OUT/'bc_latest.pkl'), VQ_input_columns_zero=True,
            no_future_PPO_or_training_authorization=True))
        improved=all(after[x]['teacher_forced_chain_nll']<before[x]['teacher_forced_chain_nll'] for x in ('fit','heldout'))
        results.update(status='COMPLETE_BOUNDED_DIAGNOSTIC',full_business_comparison=False,paired=None,
            fit_collection=fit_info,heldout_collection=held_info,
            genuine_priority_alias_heads=audit['genuine_priority_alias_heads'],
            train_and_heldout_nll_improved=improved,
            BC_scope='limited common initialization; no delivery effectiveness conclusion',
            complete_training_budget_authorized=False)
    except BaseException:
        results.update(status='INCOMPLETE_STOPPED',failed_phase=phase,traceback=traceback.format_exc(),
            full_business_comparison=False,paired=None,automatic_resume=False)
        atomic(OUT/'failure.json',results)
    finally:
        if trainer is not None: updates=trainer.updates
        if scratch is not None: technical=scratch.updates
        boundary_unknown=any(x is not None and x.inflight for x in (trainer,scratch))
        results.update(optimizer_updates=None if boundary_unknown else updates+technical,retained_bc_updates=updates,
            optimizer_boundary_unknown=boundary_unknown,
            scientific_optimizer_updates=updates,technical_optimizer_updates=technical,PPO_updates=0,
            stage_seconds=stage_times,new_complete_business_trajectories=0,
            denominator_contract=11500,old_stops_preserved=True,unknown_thresholds=protocol['unknown_thresholds'])
        atomic(OUT/'results.json',results); publish(results['status']); journal.close()
    return 0 if results['status']=='COMPLETE_BOUNDED_DIAGNOSTIC' else 1


if __name__=='__main__':
    if sys.argv[1]=='prepare': prepare()
    elif sys.argv[1]=='worker': sys.exit(worker())
    else: raise SystemExit('no implicit execution or resume')

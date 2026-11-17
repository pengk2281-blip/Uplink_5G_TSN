"""One bounded guard-cost discriminator on fixed public fixtures, no episodes."""
import time
ENTER = time.perf_counter()
import json
from pathlib import Path
import sys
import traceback
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic, read, sha

ROOT = Path(__file__).resolve().parents[2]
PREV = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_factorized_e1_recovery_v3_20261030'
FULL = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_durable_full_cost_v1_20261030/full'
OUT = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_guard_cost_probe_v1_20261030'
MODULE = 'r20_6g_tsn.research.standard_nr_kj1_guard_cost_probe_v1'


def freeze():
    if (OUT/'protocol.json').exists(): raise FileExistsError('one engineering attempt')
    old = read(PREV/'protocol.json'); review = read(PREV/'review.json')
    assert review['completed_phases'] == ['UPDATE_0'] and not review['EVAL_accessed']
    inputs = dict(old['inputs'])
    for path, digest in inputs.items(): assert sha(ROOT/path) == digest, path
    paths = [Path(__file__), OUT/'PLAN.md',
        ROOT/'r20_6g_tsn/research/kj1_budget_guard_probe_kernel_v1.py',
        *[PREV/n for n in ('protocol.json', 'results.json', 'review.json', 'REPORT.md',
            'settlement.json', 'task_cleanup.json', 'UPDATE_0_result.json', 'UPDATE_0/collection_session.pt')],
        FULL/'protocol.json']
    for name in ('epoch_100', 'epoch_999', 'epoch_750'):
        paths.extend(FULL/'public_roots'/(name+ext) for ext in ('.pkl', '.json'))
    for path in paths: inputs[path.relative_to(ROOT).as_posix()] = sha(path)
    p = dict(id='KJ1_CLOSED_E1_GUARD_COST_DISCRIMINATOR_20261030',
        authorization='new user instruction to analyze next step under goals and continue; bounded engineering only, not E1 reopening',
        inputs=inputs, inherited=review['cost'], learning=old['learning'], seed=old['seed'],
        wall_cap_seconds=120, budget_charged_inside_original_5100=True, attempts=1,
        budget_basis='three already registered public roots, no trajectory;24 fixed single calls plus1.6million guard-only calls;one120s ceiling including imports and settlement',
        root_cases=[dict(root='epoch_100', kind='actual_select', expected_mode='MAINTENANCE'),
                    dict(root='epoch_999', kind='actual_select', expected_mode='FREE_FACTORIZED'),
                    dict(root='epoch_750', kind='FreeRoot_component', expected_mode=None)],
        order=['baseline','cached','cached','baseline']*2, micro_calls_per_trial=200000,
        model=read(PREV/'UPDATE_0_result.json'),
        aggregate_RSS_bytes=2*1024**3, output_bytes=64*1024**2,
        inherited_optimizer_updates=7079, optimizer_updates=0, backward_calls=0,
        environment_trajectories=0, EVAL_access=False, production_sources_modified=False,
        E1_remains_closed=True, no_conditional_full_run=True,
        semantics='two clock reads, unchanged active floating expression;cache inactive order only;refresh on every state transition',
        unknowns='no unconditional full-trace speedup, v3 late state unavailable, CPU/IO attribution not fully observable')
    atomic(OUT/'protocol.json', p)
    atomic(OUT/'launch.json', dict(protocol_sha256=sha(OUT/'protocol.json'), registration_seconds=time.perf_counter()-ENTER))


def verify():
    p = read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json') == read(OUT/'launch.json')['protocol_sha256']
    for path, digest in p['inputs'].items(): assert sha(ROOT/path) == digest, path
    return p


def prepare():
    p = verify(); reg = read(OUT/'launch.json')['registration_seconds']; start = ENTER
    if (OUT/'spec.json').exists(): raise FileExistsError('one engineering attempt')
    atomic(OUT/'spec.json', dict(module=MODULE, args=['worker', str(start+110-reg)],
        workload='GUARD_SEMANTICS_AND_FIXED_PUBLIC_MENU_COST_NO_EPISODE', wall_cap_seconds=120-reg,
        cooperative_grace_seconds=2, journal_interval_seconds=1, aggregate_RSS_bytes=p['aggregate_RSS_bytes'],
        inherited_lower=p['inherited']['cumulative_charge_lower_seconds']+reg,
        inherited_occupancy=p['inherited']['cumulative_conservative_occupancy_seconds']+reg,
        inherited_evidence=str(OUT/'protocol.json'), inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
        billing_entry_perf=start, billing_entry_utc_ns=time.time_ns(), business_endpoint_accesses=0,
        inherited_optimizer_updates=7079, optimizer_count_scope='this engineering target0; historical scientific7079 remain'))
    atomic(OUT/'binding.json', dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    p = verify(); spec = read(OUT/'spec.json'); phase = 'IMPORT'; next_report = 0.
    trials = []; micro = []; semantics = None; checks = []
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    publisher = AppendProgress(OUT/'progress.jsonl')
    def guard():
        nonlocal next_report
        now = time.perf_counter()
        if now >= deadline: raise TimeoutError('ENGINEERING_WALL')
        if (OUT/'STOP_REQUEST.json').exists(): raise RuntimeError('COOPERATIVE_STOP')
        if now >= next_report:
            if sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) > p['output_bytes']:
                raise RuntimeError('OUTPUT_CAP')
            publisher.publish(dict(phase=phase, optimizer_updates=0, inherited_optimizer_updates=7079,
                completed_trials=len(trials), completed_micro_trials=len(micro)))
            next_report = now+1
    try:
        import gc
        import hashlib
        import pickle
        import statistics
        import torch
        from r20_6g_tsn.research import kj1_budget_guard_probe_kernel_v1 as K
        from r20_6g_tsn.research import standard_nr_kj1_empty_menu_shortcut_v1 as H
        from r20_6g_tsn.research import standard_nr_kj1_factorized_policy_v1 as FPolicy
        from r20_6g_tsn.research import standard_nr_kj1_factorized_update_v1 as U
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import pack
        torch.set_num_threads(1)
        phase = 'DETERMINISTIC_SEMANTICS'; guard(); semantics = K.validate_equivalence(); guard()
        session = torch.load(PREV/'UPDATE_0/collection_session.pt', map_location='cpu', weights_only=True)
        assert session['complete'] and session['updates'] == 3296 and not session['environment_resume']
        model = U.FactorizedCandidatePPO(p['learning'], seed=p['seed'], feature_names=A.FEATURE_NAMES,
            max_buffer_bytes=256*1024**2, guard=guard, allow_updates=False)
        model.model.load_state_dict(session['model']); rng = session['generator'].clone()
        assert model.parameter_digest() == p['model']['final_digest']
        profile = read(R.PROFILE); assert sha(R.PARENT) == profile['bindings']['parent_design_sha256']
        R.load_profile = M.load_profile = lambda: json.loads(json.dumps(profile))
        caps = read(PREV/'protocol.json')['budget']['phase_caps_seconds']
        overhead = 'integration_data_import_save_closeout'
        def make_guard(arm):
            spent = {overhead:20.486431299999822, 'UPDATE_0':181.24881239997922, 'TRAIN_1':0.}
            cls = K.BaselineBudgetGuard if arm == 'baseline' else K.CachedBudgetGuard
            return cls(caps=caps, spent=spent, phase='TRAIN_1', phase_start=time.perf_counter(),
                deadline=deadline, overhead=overhead, tail=lambda now:guard())
        phase = 'GUARD_ONLY_CALIBRATION'
        for arm in p['order']:
            guard(); g = make_guard(arm); start = time.perf_counter()
            for _ in range(p['micro_calls_per_trial']): g()
            elapsed = time.perf_counter()-start
            assert g.call_count == p['micro_calls_per_trial']
            micro.append(dict(arm=arm, calls=g.call_count, seconds=elapsed)); guard()
        def digest(data): return hashlib.sha256(data).hexdigest()
        def action_key(action):
            return dict(kind=action.kind, ue_ids=action.ue_ids, action_id=action.action_id, payload=dict(action.payload))
        def action_digest(actions):
            return digest(json.dumps([action_key(a) for a in actions], sort_keys=True, separators=(',',':')).encode())
        for case in p['root_cases']:
            phase = case['root']+'_'+case['kind']; raw = (FULL/'public_roots'/(case['root']+'.pkl')).read_bytes()
            assert digest(raw) == read(FULL/'public_roots'/(case['root']+'.json'))['sha256']
            template = pickle.loads(raw)
            assert template['protocol_sha256'] == sha(FULL/'protocol.json')
            assert not any(k in template['public_state'] for k in ('runtime','_messages','_source_rows','_ues','_cqf','guard'))
            reference = None; selected_calls = None
            for index, arm in enumerate(p['order']):
                F.FinePolicyMixin._rows.cache_clear(); A.CausalAdapter._rows.cache_clear(); gc.collect(); guard()
                g = make_guard(arm); owner = H.FactorizedAdapter(guard=g)
                owner.__dict__.update(pickle.loads(raw)['public_state']); owner.guard = g
                model.generator.set_state(rng); model.guard = g
                before = g.call_count; start = time.perf_counter()
                with torch.no_grad():
                    if case['kind'] == 'actual_select': value = H.select(model, owner)
                    else: value = FPolicy.FreeRoot(owner)
                elapsed = time.perf_counter()-start; calls = g.call_count-before
                if case['kind'] == 'actual_select':
                    action, row, root, child, sections = value
                    assert row['mode'] == case['expected_mode']
                    root_menu = root.menu if root is not None else child
                    signature = dict(action=action_key(action), root_payload=digest(row['root_payload']),
                        child_payload=digest(row['child_payload']) if row['child_payload'] is not None else None,
                        root_index=row['root_index'], child_index=row['child_index'],
                        log_prob=row['log_prob'], value=row['value'], mode=row['mode'],
                        root_actions=action_digest(root_menu.options),
                        child_actions=action_digest(child.options) if child is not None else None,
                        root_rows=root_menu.size, child_rows=child.size if child else 0,
                        work=dict(root.work) if root is not None else {},
                        rng=digest(model.generator.get_state().numpy().tobytes()))
                else:
                    root = value; sections = dict(geometry=root.geometry_seconds, features=root.feature_seconds)
                    signature = dict(root_payload=digest(pack(root.menu)), root_actions=action_digest(root.menu.options),
                        root_rows=root.menu.size, work=dict(root.work), rng=digest(model.generator.get_state().numpy().tobytes()))
                signature['rule_action'] = action_key(owner.rule_select())
                if reference is None: reference = signature; selected_calls = calls
                else:
                    assert signature == reference, ('menu/probability/action/RNG mismatch', case, arm)
                    assert calls == selected_calls, ('guard call-count mismatch', case, arm)
                trials.append(dict(root=case['root'], kind=case['kind'], repetition=index, arm=arm,
                    seconds=elapsed, guard_calls=calls, sections=sections, signature=signature))
                del owner, value, root
                if case['kind'] == 'actual_select': del child, root_menu
                guard()
            checks.append(dict(root=case['root'], kind=case['kind'], paired_signatures_exact=True,
                guard_calls_each=selected_calls, trials=len(p['order'])))
        assert model.parameter_digest() == p['model']['final_digest'] and model.updates == 0
        summaries = []
        for case in p['root_cases']:
            rows = [v for v in trials if v['root'] == case['root']]
            old = [v['seconds'] for v in rows if v['arm'] == 'baseline']
            new = [v['seconds'] for v in rows if v['arm'] == 'cached']
            summaries.append(dict(root=case['root'], kind=case['kind'], baseline_seconds=old,
                cached_seconds=new, median_speedup=statistics.median(old)/statistics.median(new),
                median_saved_fraction=1-statistics.median(new)/statistics.median(old)))
        result = dict(status='COMPLETE_GUARD_ENGINEERING_DISCRIMINATOR', complete=True,
            summaries=summaries, model_unchanged=True, scientific_worker_modified=False)
        guard()
    except BaseException as error:
        result = dict(status='INCOMPLETE_GUARD_ENGINEERING_STOP', complete=False, phase=phase,
            reason=str(error), traceback=traceback.format_exc())
    result.update(semantics=semantics, micro=micro, trials=trials, checks=checks,
        optimizer_updates=0, inherited_optimizer_updates=7079, all_incurred_optimizer_updates=7079,
        backward_calls=0, new_environment_trajectories=0, EVAL_access=False,
        E1_remains_closed=True, no_automatic_retry=True,
        fixture_scope='public controller-only diagnostics, never a resumed environment or business comparison',
        worker_seconds=time.perf_counter()-spec['billing_entry_perf'])
    atomic(OUT/'results.json', result); publisher.close()
    return 0 if result['complete'] else 1


if __name__ == '__main__':
    if sys.argv[1] == 'freeze': freeze()
    elif sys.argv[1] == 'prepare': prepare()
    elif sys.argv[1] == 'worker': sys.exit(worker(float(sys.argv[2])))

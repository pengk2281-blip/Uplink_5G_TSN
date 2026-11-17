"""Bounded rule-path cost attribution on frozen public roots; no episodes.

This is not an E1 restart. The reduced guard is diagnostic, not a deployable
replacement. The cached guard remains an unintegrated prototype.
"""
import time
ENTER = time.perf_counter()
import json
from pathlib import Path
import sys
import traceback
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic, read, sha

ROOT = Path(__file__).resolve().parents[2]
PREV = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_phase_boundary_e1_v1_20261031'
OLD_GUARD = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_guard_cost_probe_v1_20261030'
FULL = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_durable_full_cost_v1_20261030/full'
OUT = ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_rule_path_cost_probe_v1_20261031'
MODULE = 'r20_6g_tsn.research.standard_nr_kj1_rule_path_cost_probe_v1'


def freeze():
    if (OUT/'protocol.json').exists(): raise FileExistsError('one engineering attempt only')
    old = read(PREV/'protocol.json'); prior = read(PREV/'review.json')
    assert not read(PREV/'results.json')['complete']
    assert read(PREV/'results.json')['reason'] == 'PHASE_WALL:EVAL_RULE'
    assert prior['completed_episode_updates'] == 2 and prior['all_incurred_optimizer_updates'] == 10387
    inputs = dict(old['inputs'])
    for f, h in inputs.items(): assert sha(ROOT/f) == h, f
    paths = [Path(__file__), OUT/'PLAN.md',
        *[PREV/n for n in ('protocol.json','results.json','review.json','checkpoint_review.json',
                           'REPORT.md','settlement.json','task_cleanup.json','LAST_binding.json','LAST/collection_session.pt')],
        *[OLD_GUARD/n for n in ('protocol.json','results.json','review.json','REPORT.md')],
        ROOT/'r20_6g_tsn/research/kj1_budget_guard_probe_kernel_v1.py', FULL/'protocol.json']
    for name in ('epoch_100','epoch_750','epoch_999'):
        paths.extend(FULL/'public_roots'/(name+ext) for ext in ('.pkl','.json'))
    for path in paths: inputs[path.relative_to(ROOT).as_posix()] = sha(path)
    assert prior['cost']['new_6300_package_remaining_seconds'] >= 180
    p = dict(id='KJ1_RULE_PATH_COST_DISCRIMINATOR_20261031',
        authorization='new user instruction: analyze next action under goals and encountered failure, then execute; bounded engineering only, no E1 restart',
        inputs=inputs, inherited=prior['cost'], wall_cap_seconds=180, attempts=1,
        roots=['epoch_100','epoch_750','epoch_999'],
        order=['e1','cached','reference','reference','cached','e1']*2,
        timing_pairs=[[0,1],[5,4],[6,7],[11,10]],
        one_profiled_e1_call_per_root=True,
        phase_caps=old['budget']['phase_caps_seconds'],
        stage_prefix=dict(integration_data_import_save_closeout=9.308337699971162,
                          TRAIN_1=1821.4861709999968,UPDATE_1=163.2138494999963,EVAL_RULE=0.),
        aggregate_RSS_bytes=2*1024**3, output_bytes=64*1024**2,
        technical_continue_signal=dict(minimum_median_ratio_every_root=1.6,
            every_e1_cached_pair_strictly_faster=True,
            basis='rough remaining rule-phase time needs about1.55-1.60x for900s; this is an engineering screening target, not a whole-trace bound or business threshold'),
        inherited_optimizer_updates=10387, optimizer_updates=0,
        no_model_loaded=True,no_environment_trajectories=True,no_EVAL_data_access=True,
        E1_remains_closed=True,no_conditional_full_run=True,production_sources_modified=False,
        semantics='same rule and fresh public state; compare selected action, exact work deltas and guard call counts',
        reference_scope='one-clock deadline plus throttled common tail, no phase scan; NOT exact old full worker or an admissible E1 guard',
        profiler_scope='separate instrumented calls only for function counts/hotspots; never mix profiled times into speedup',
        existing_guard_semantics_reused=True,no_automatic_retry=True)
    atomic(OUT/'protocol.json',p)
    atomic(OUT/'launch.json',dict(protocol_sha256=sha(OUT/'protocol.json'),registration_seconds=time.perf_counter()-ENTER))


def verify():
    p=read(OUT/'protocol.json')
    assert sha(OUT/'protocol.json')==read(OUT/'launch.json')['protocol_sha256']
    for f,h in p['inputs'].items(): assert sha(ROOT/f)==h,f
    return p


def prepare():
    p=verify();reg=read(OUT/'launch.json')['registration_seconds'];start=ENTER
    if (OUT/'spec.json').exists(): raise FileExistsError('no repeated attempt')
    atomic(OUT/'spec.json',dict(module=MODULE,args=['worker',str(start+170-reg)],
        workload='FIXED_PUBLIC_RULE_COST_DISCRIMINATOR_NO_BUSINESS_NO_TRAINING',
        wall_cap_seconds=180-reg,cooperative_grace_seconds=2,journal_interval_seconds=1,
        aggregate_RSS_bytes=p['aggregate_RSS_bytes'],
        inherited_lower=p['inherited']['cumulative_charge_lower_seconds']+reg,
        inherited_occupancy=p['inherited']['cumulative_conservative_occupancy_seconds']+reg,
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
        billing_entry_perf=start,billing_entry_utc_ns=time.time_ns(),business_endpoint_accesses=0,
        inherited_optimizer_updates=10387,optimizer_count_scope='engineering target0; historical10387 unchanged'))
    atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))


def worker(deadline):
    p=verify();spec=read(OUT/'spec.json');phase='IMPORT';next_report=0.;trials=[];profiles=[]
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    publisher=AppendProgress(OUT/'progress.jsonl')
    def guard():
        nonlocal next_report
        now=time.perf_counter()
        if now>=deadline: raise TimeoutError('ENGINEERING_WALL')
        if (OUT/'STOP_REQUEST.json').exists(): raise RuntimeError('COOPERATIVE_STOP')
        if now>=next_report:
            if sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())>p['output_bytes']:raise RuntimeError('OUTPUT_CAP')
            publisher.publish(dict(phase=phase,optimizer_updates=0,inherited_optimizer_updates=10387,
                completed_trials=len(trials),completed_profiles=len(profiles)))
            next_report=now+1
    try:
        import cProfile
        import gc
        import pickle
        import pstats
        import statistics
        import torch
        torch.set_num_threads(1)
        from r20_6g_tsn.research import kj1_budget_guard_probe_kernel_v1 as K
        from r20_6g_tsn.research import standard_nr_kj1_empty_menu_shortcut_v1 as H
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research import standard_nr_kj1_fine_dg_v1 as F
        from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
        from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
        from r20_6g_tsn.research.standard_nr_kj1_grouped_active_adapter_v1 import GroupedActiveAdapter
        assert H.FactorizedAdapter.rule_select is GroupedActiveAdapter.rule_select
        profile=read(R.PROFILE);assert sha(R.PARENT)==profile['bindings']['parent_design_sha256']
        R.load_profile=M.load_profile=lambda:json.loads(json.dumps(profile))

        class ReferenceStyleGuard:
            def __init__(self):self.next_check=0.;self.call_count=0
            def __call__(self):
                self.call_count+=1;now=time.perf_counter()
                if now>=deadline:raise TimeoutError('ENGINEERING_WALL')
                if now>=self.next_check:self.next_check=now+.1;guard()

        def make_guard(arm):
            if arm=='reference':return ReferenceStyleGuard()
            cls=K.BaselineBudgetGuard if arm=='e1' else K.CachedBudgetGuard
            return cls(caps=p['phase_caps'],spent=p['stage_prefix'],phase='EVAL_RULE',
                phase_start=time.perf_counter(),deadline=deadline,
                overhead='integration_data_import_save_closeout',tail=lambda now:guard())

        def fresh(raw,arm):
            F.FinePolicyMixin._rows.cache_clear();A.CausalAdapter._rows.cache_clear();gc.collect();guard()
            g=make_guard(arm);owner=H.FactorizedAdapter(guard=g)
            owner.__dict__.update(pickle.loads(raw)['public_state']);owner.guard=g
            return owner,g

        def signature(action,owner,before,calls):
            work={key:owner.group_counts[key]-before.get(key,0) for key in owner.group_counts
                  if owner.group_counts[key]!=before.get(key,0)}
            return dict(action=dict(action_id=action.action_id,kind=action.kind,
                                   ue_ids=action.ue_ids,payload=dict(action.payload)),
                        work=work,guard_calls=calls,tick=owner.tick,used=owner.used)

        for name in p['roots']:
            phase=name+'_UNPROFILED';raw=(FULL/'public_roots'/(name+'.pkl')).read_bytes()
            meta=read(FULL/'public_roots'/(name+'.json'))
            assert sha(FULL/'public_roots'/(name+'.pkl'))==meta['sha256']
            template=pickle.loads(raw);assert template['protocol_sha256']==sha(FULL/'protocol.json')
            assert not any(k in template['public_state'] for k in ('runtime','_messages','_source_rows','_ues','_cqf','guard'))
            expected=None
            for index,arm in enumerate(p['order']):
                owner,g=fresh(raw,arm);before=dict(owner.group_counts);count=g.call_count
                started=time.perf_counter();action=owner.rule_select();elapsed=time.perf_counter()-started
                observed=signature(action,owner,before,g.call_count-count)
                if expected is None:expected=observed
                else:assert observed==expected,(name,index,arm,'action/work mismatch')
                assert action.action_id==meta['selected_check_action'],(name,'frozen rule witness mismatch')
                trials.append(dict(root=name,arm=arm,repetition=index,seconds=elapsed,signature=observed))
                del owner,g,action;guard()
            phase=name+'_PROFILED_E1';owner,g=fresh(raw,'e1');before=dict(owner.group_counts);count=g.call_count
            profiler=cProfile.Profile();started=time.perf_counter()
            try:profiler.enable();action=owner.rule_select()
            finally:profiler.disable()
            elapsed=time.perf_counter()-started;observed=signature(action,owner,before,g.call_count-count)
            assert observed==expected,(name,'profiled action/work mismatch')
            stats=pstats.Stats(profiler);functions=[]
            for (filename,line,func),(primitive,total,self_time,cumulative,_) in stats.stats.items():
                functions.append(dict(file=filename,line=line,function=func,primitive_calls=primitive,
                    total_calls=total,self_seconds=self_time,cumulative_seconds=cumulative))
            hot=sorted(functions,key=lambda v:v['self_seconds'],reverse=True)[:20]
            guard_rows=[v for v in functions if v['file'].endswith('kj1_budget_guard_probe_kernel_v1.py')
                        and v['function']=='__call__']
            profiles.append(dict(root=name,seconds=elapsed,signature=observed,top_self_time=hot,
                budget_guard_profile=guard_rows,profiled_times_not_for_speedup=True))
            profiler.dump_stats(str(OUT/(name+'.pstats')))
            del owner,g,action,profiler,stats;guard()
        summaries=[]
        for name in p['roots']:
            rows=[v for v in trials if v['root']==name]
            med={arm:statistics.median(v['seconds'] for v in rows if v['arm']==arm)
                 for arm in ('e1','cached','reference')}
            pairs=[rows[a]['seconds']/rows[b]['seconds'] for a,b in p['timing_pairs']]
            summaries.append(dict(root=name,medians=med,cached_median_ratio=med['e1']/med['cached'],
                reference_style_median_ratio=med['e1']/med['reference'],paired_ratios=pairs,
                signature=rows[0]['signature']))
        signal=all(v['cached_median_ratio']>=1.6 and min(v['paired_ratios'])>1 for v in summaries)
        result=dict(status='COMPLETE_RULE_PATH_COST_DISCRIMINATOR',complete=True,summaries=summaries,
                    cached_kernel_has_predeclared_local_magnitude=signal)
        guard()
    except BaseException as error:
        result=dict(status='INCOMPLETE_RULE_PATH_ENGINEERING_STOP',complete=False,phase=phase,
                    reason=str(error),traceback=traceback.format_exc())
    result.update(trials=trials,profiles=profiles,optimizer_updates=0,inherited_optimizer_updates=10387,
        all_incurred_optimizer_updates=10387,backward_calls=0,new_environment_trajectories=0,
        new_business_endpoints=0,EVAL_data_access=False,model_loaded=False,E1_remains_closed=True,
        production_guard_modified=False,no_automatic_retry=True,
        worker_seconds=time.perf_counter()-spec['billing_entry_perf'])
    atomic(OUT/'results.json',result);publisher.close()
    return 0 if result['complete'] else 1


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='worker':sys.exit(worker(float(sys.argv[2])))
    else:raise ValueError('unknown command')

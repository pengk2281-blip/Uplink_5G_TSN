"""One <=60s public-fixture engineering check; never run a business episode."""
import time
ENTER=time.perf_counter()
import json,pickle,sys,traceback
from pathlib import Path
from collections import Counter
from r20_6g_tsn.research.kj1_durable_meter_v1 import read,sha,atomic
ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'r20_6g_tsn/artifacts'
OUT=ART/'kj1_factorized_feature_reuse_v1_20261031'
PRIOR=ART/'kj1_stochastic_evaluation_v1_20261031'
ROOTS=ART/'standard_nr_kj1_durable_full_cost_v1_20261030/full/public_roots'
MODULE='r20_6g_tsn.research.kj1_factorized_feature_reuse_check_v1'

def require(value,message):
    if not value:raise ValueError(message)

def prepare():
    require(not (OUT/'protocol.json').exists(),'one engineering attempt')
    parent=read(PRIOR/'evaluation/protocol.json');old=read(PRIOR/'final_accounting.json')
    available=old['same_E1_identity_authorized_cap_seconds']-old['same_E1_identity_spent_upper_seconds']
    require(available>=60,'remaining identity cap cannot cover bounded check')
    inputs=dict(parent['inputs'])
    extras=[Path(__file__),Path(__file__).with_name('kj1_factorized_feature_reuse_v1.py'),
        OUT/'PLAN.md',PRIOR/'final_accounting.json',PRIOR/'post_stop_verification.json',
        PRIOR/'evaluation/protocol.json']
    for name in ('epoch_500','epoch_750','epoch_999'):
        extras.extend([ROOTS/(name+'.pkl'),ROOTS/(name+'.json')])
    for f in extras:inputs[f.relative_to(ROOT).as_posix()]=sha(f)
    protocol=dict(id='KJ1_FACTOR_FEATURE_REUSE_ENGINEERING_20261031',
        authorization='User requested analysis and continuation after the cost stop; implement and verify one same-semantics engineering successor only; no stopped evaluation restart or identity cap increase',
        inputs=inputs,parent=parent,inherited=old,wall_cap_seconds=60,active_seconds=55,
        roots=['epoch_500','epoch_750','epoch_999'],max_commits_per_root=8,
        public_fixtures_not_actual_actor_tail=True,new_business_evaluations=0,training=False,
        budget_basis='Existing saved-root factorized calls about0.10-0.40s; three roots with<=8 commits per chain plus cold/observe/probability tests; no full flat enumeration.60s remains below the97.197s identity headroom.',
        same_E1_identity_cap_unchanged=True,old_phase_stop_unchanged=True,
        engineering_signal=dict(late_chain_minimum_speedup=1.5,all_equivalence_required=True,
            scope='local worth-continuing signal, not full-trajectory readiness or business PASS',
            rationale='observed923ms tail-rate extension suggests about1.23x needed relative to3420s stage;1.5 is prospective local engineering margin, not a scientific criterion'),
        no_automatic_retry=True,no_full_run_authorization=True)
    atomic(OUT/'protocol.json',protocol)
    atomic(OUT/'spec.json',dict(module=MODULE,args=['worker'],workload='PUBLIC_ROOT_EQUIVALENT_FEATURE_REUSE_NO_EPISODE',
        wall_cap_seconds=60,cooperative_grace_seconds=2,journal_interval_seconds=1,aggregate_RSS_bytes=2*1024**3,
        inherited_lower=old['cumulative_charge_lower_seconds'],inherited_occupancy=old['cumulative_conservative_occupancy_seconds'],
        inherited_evidence=str(OUT/'protocol.json'),inherited_evidence_sha256=sha(OUT/'protocol.json'),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
        billing_entry_perf=ENTER,billing_entry_utc_ns=time.time_ns(),business_endpoint_accesses=0))
    atomic(OUT/'binding.json',dict(spec_sha256=sha(OUT/'spec.json')))

def worker():
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    p=read(OUT/'protocol.json');spec=read(OUT/'spec.json');log=AppendProgress(OUT/'progress.jsonl')
    deadline=spec['billing_entry_perf']+55;next_log=0.;phase='IMPORT';cases=[];bench=[];coverage=Counter()
    result=dict(complete=False,optimizer_updates=0,new_business_evaluations=0,full_episodes=0,
        EVAL_rows_parsed=False,environment_resume=False,actual_actor_tail_available=False)
    def guard():
        nonlocal next_log
        now=time.perf_counter()
        if now>=deadline:raise TimeoutError('ENGINEERING_55S_ACTIVE_LIMIT')
        if (OUT/'STOP_REQUEST.json').exists():raise RuntimeError('COOPERATIVE_STOP')
        if now>=next_log:
            log.publish(dict(phase=phase,cases=len(cases),optimizer_updates=0));next_log=now+1
    try:
        for f,h in p['inputs'].items():guard();require(sha(ROOT/f)==h,'input changed: '+f)
        import torch
        from r20_6g_tsn.research import standard_nr_kj1_factorized_policy_v1 as original
        from r20_6g_tsn.research import standard_nr_kj1_empty_menu_shortcut_v1 as old
        from r20_6g_tsn.research import kj1_factorized_feature_reuse_v1 as new
        from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
        from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import pack,CountedDistribution
        from r20_6g_tsn.research.kj1_frozen_last_evaluation_v1 import restore_and_validate,assert_unchanged
        from r20_6g_tsn.research.kj1_frozen_probability_evaluator_v1 import FrozenProbabilityEvaluator
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        policy,session=restore_and_validate(p['parent'],guard,OUT)
        require(new.FactorizedAdapter is old.FactorizedAdapter,'public adapter changed')
        require(new.select.__code__ is original.select.__code__ and new.select_free.__code__ is original.select_free.__code__, 'selection body changed')
        require(new.FreeRoot.__init__.__code__ is original.FreeRoot.__init__.__code__ and new.FreeRoot.conditional.__code__ is original.FreeRoot.conditional.__code__, 'root/support body changed')
        physical_fields=('_states','_entries','_grants','_by_ue','_by_pid','_active','_acknowledged',
            '_tb_origins','_completed_protocols','_pending_records','_shadow_load','shadow_audit',
            '_cleanup_SR','_cleanup_new','_cleanup_known','_cleanup_watermark','_untouched','_member_tuples','tick','used')
        def make(raw):
            owner=old.FactorizedAdapter(guard=guard)
            owner.__dict__.update(pickle.loads(raw)['public_state']);owner.guard=guard
            return owner
        def physical(a,b):
            require(all(getattr(a,k)==getattr(b,k) for k in physical_fields),'public causal state differs')
        def menu_pair(a,b):
            require(a.options==b.options,'ordered candidate menu differs')
            require(pack(a)==pack(b),'feature bits, counts or logical order differ')
            with torch.no_grad():
                x=CountedDistribution(policy.model,a.features,a.multiplicities)
                y=CountedDistribution(policy.model,b.features,b.multiplicities)
                require(torch.equal(x.logits,y.logits) and torch.equal(x.group_probs,y.group_probs)
                    and torch.equal(x.individual_log_probs,y.individual_log_probs) and torch.equal(x.value,y.value), 'probability/value differs')
                require(a.deterministic_index(x.logits)==b.deterministic_index(y.logits),'stable first argmax differs')
        def compare(a,b,sa,sb,mode,tag):
            fn_old=original.select_free if mode=='FREE' else old.select
            fn_new=new.select_free if mode=='FREE' else new.select
            guard();start=time.perf_counter();x=fn_old(sa,a);ot=time.perf_counter()-start
            guard();start=time.perf_counter();y=fn_new(sb,b);nt=time.perf_counter()-start
            action,row,root,child,times=x;na,nr,nroot,nchild,ntimes=y
            require(action==na and row==nr,'action or dual-stage record differs')
            require(torch.equal(sa.generator.get_state(),sb.generator.get_state()),'sampling RNG differs')
            require(a.menu().rows==b.menu().rows and a.menu().cohorts==b.menu().cohorts,'physical view differs')
            work=Counter()
            if root:
                require(root.cohorts==nroot.cohorts,'cohort support differs')
                menu_pair(root.menu,nroot.menu);work.update(nroot.menu.work)
            if child:menu_pair(child,nchild);work.update(nchild.work)
            physical(a,b)
            coverage['same_selection_calls']+=1;coverage[row['mode']]+=1
            cases.append(dict(tag=tag,used=a.used,mode=row['mode'],kind=action.kind,old_seconds=ot,new_seconds=nt,
                root_rows=root.menu.size if root else None,conditional_rows=child.size if child else 0,
                new_work=dict(work),old_sections=times,new_sections=ntimes,
                exact_order_features_probabilities_value_argmax_sample_rng=True))
            guard();return action,ot,nt,x,y
        for name in p['roots']:
            phase=name;raw=(ROOTS/(name+'.pkl')).read_bytes()
            require(sha(ROOTS/(name+'.pkl'))==read(ROOTS/(name+'.json'))['sha256'],'public root binding')
            # Uncommitted FREE diagnostic; never bypass maintenance in a chain.
            a,b=make(raw),make(raw);sa,sb=FrozenProbabilityEvaluator(policy),FrozenProbabilityEvaluator(policy)
            compare(a,b,sa,sb,'FREE',name+'/cold_free')
            require(a.rule_select()==b.rule_select(),'same-authority rule choice differs');coverage['rule_comparisons']+=1
            # Fresh state/generators so diagnostic cache warming is not timed as deployment.
            a,b=make(raw),make(raw);sa,sb=FrozenProbabilityEvaluator(policy),FrozenProbabilityEvaluator(policy)
            totals=[0.,0.];commits=0
            for step in range(9):
                action,ot,nt,x,y=compare(a,b,sa,sb,'APPLIED',name+'/chain/'+str(step))
                totals[0]+=ot;totals[1]+=nt
                if action.kind=='advance':break
                a.commit(action);b.commit(action);commits+=1;physical(a,b)
                for menu in [x[2].menu if x[2] else x[3],y[2].menu if y[2] else y[3]]:
                    try:menu.action(0)
                    except RuntimeError as error:require('STALE_SHARED_MENU' in str(error),'wrong stale rejection')
                    else:raise AssertionError('stale menu used after commit')
            else:raise AssertionError('more than8 commits plus close')
            coverage['max_commits']=max(coverage['max_commits'],commits)
            bench.append(dict(root=name,commits=commits,old_seconds=totals[0],new_seconds=totals[1],speedup=totals[0]/totals[1]))
            a.observe(a.tick);b.observe(b.tick);physical(a,b)
            compare(a,b,sa,sb,'APPLIED',name+'/same_tick_observe')
        # Reuse the existing strict public failure fixture, no private radio state.
        a,b=old.FactorizedAdapter(guard=guard),new.FactorizedAdapter(guard=guard)
        a.observe(0);b.observe(0)
        full=next(action for action in a.menu() if action.kind=='full' and action.ue_ids[0]>=4)
        a.commit(full);b.commit(full);v=dict(full.payload)
        receipt=A.span(v['epoch'],v['slot'],v['symbol'])[1]+A.DECODE
        failure=dict(ue=full.ue_ids[0],kind='PUSCH',grant_id=v['grant_id'],pid=v['pid'],crc='FAIL_OR_DTX',bsr=(),rlc=(),complete_protocols=())
        a.observe(receipt,[(receipt,failure)]);b.observe(receipt,[(receipt,failure)])
        require(not a._states[full.ue_ids[0]].recoveries,'same-tick feedback exposed')
        later=next(t for t in A.control_ticks() if t>receipt)
        a.observe(later);b.observe(later)
        require(a._states[full.ue_ids[0]].recoveries,'strictly later feedback missing')
        actions=tuple(a.menu().for_ue(full.ue_ids[0]));other=tuple(b.menu().for_ue(full.ue_ids[0]))
        require(any(action.kind=='recovery' for action in actions),'recovery fixture absent')
        menu_pair(original.ListMenu(a,actions),new.ListMenu(b,other));coverage['strict_recovery_menu']=1
        assert_unchanged(policy,session,p['parent']['recovery'])
        require(coverage['max_commits']==8 and coverage['FREE_FACTORIZED'] and coverage['MAINTENANCE'],'required branch coverage')
        late=[x for x in bench if x['root'] in ('epoch_750','epoch_999')]
        result.update(complete=True,status='PASS_LOCAL_EXACT_FEATURE_REUSE',cases=cases,coverage=dict(coverage),calibration=bench,
            local_engineering_signal=all(x['speedup']>=1.5 for x in late),full_run_ready=False,
            no_business_conclusion=True,model_optimizer_original_generator_unchanged=True)
    except BaseException as error:
        result.update(status='INCOMPLETE_ENGINEERING_STOP',reason=str(error),traceback=traceback.format_exc(),cases=cases,coverage=dict(coverage),calibration=bench)
    atomic(OUT/'results.json',result);log.close();return 0 if result['complete'] else 1

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','worker'])
    args=parser.parse_args()
    if args.command=='prepare':prepare()
    else:sys.exit(worker())

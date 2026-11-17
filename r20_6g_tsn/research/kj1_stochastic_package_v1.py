"""One probability-policy successor: bounded checks, explicit budget, one actor arm.

No run is authorized by preparing a draft. A separate user decision must bind
the whole budget before prepare-evaluation can admit a fresh environment.
"""
import time
ENTER=time.perf_counter()
import ast,copy,json,sys,traceback
from pathlib import Path
from r20_6g_tsn.research.kj1_durable_meter_v1 import atomic,read,sha
ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'r20_6g_tsn/artifacts'
OUT=ART/'kj1_stochastic_evaluation_v1_20261031'
TECH=OUT/'technical'
RUN=OUT/'evaluation'
SOURCE=ART/'standard_nr_kj1_windowless_evaluation_v1_20261031'
PRIOR=ART/'kj1_sr_policy_diagnosis_v1_20261031'
REUSE=ART/'kj1_stage_reuse_v1_20261031'
BOUNDARY=ART/'standard_nr_kj1_phase_boundary_e1_v1_20261031'
MODULE='r20_6g_tsn.research.kj1_stochastic_package_v1'
WORKER='r20_6g_tsn.research.kj1_stochastic_evaluation_v1'
COMMON='integration_data_import_save_closeout'

def rel(path):return Path(path).relative_to(ROOT).as_posix()
def require(value,message):
    if not value:raise ValueError(message)

def meter_spec(folder,module,args,seconds,inherited,evidence,workload):
    require(not (folder/'spec.json').exists(),'one attempt only')
    atomic(folder/'spec.json',dict(module=module,args=args,workload=workload,
        wall_cap_seconds=seconds,cooperative_grace_seconds=2,journal_interval_seconds=1,
        aggregate_RSS_bytes=2*1024**3,inherited_lower=inherited['cumulative_charge_lower_seconds'],
        inherited_occupancy=inherited['cumulative_conservative_occupancy_seconds'],
        inherited_evidence=str(evidence),inherited_evidence_sha256=sha(evidence),
        source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_durable_meter_v5.py'),
        progress_journal_source_sha256=sha(ROOT/'r20_6g_tsn/research/kj1_progress_journal_v1.py'),
        billing_entry_perf=ENTER,billing_entry_utc_ns=time.time_ns(),business_endpoint_accesses=0))
    atomic(folder/'binding.json',dict(spec_sha256=sha(folder/'spec.json')))

def prepare_check():
    require(not (OUT/'protocol.draft.json').exists(),'draft already frozen')
    from r20_6g_tsn.research.kj1_frozen_probability_evaluator_v1 import MODE,DESCRIPTION
    original=read(SOURCE/'protocol.json');old=read(PRIOR/'review.json')['cost'];p=copy.deepcopy(original)
    timing_paths=[ART/'standard_nr_kj1_evaluation_recovery_v1_20261031/progress.jsonl',SOURCE/'progress.jsonl']
    matches=[]
    for path in timing_paths:
        found=[x['record'] for x in map(json.loads,path.read_text('utf-8').splitlines())
            if x['record'].get('phase')=='EVAL_RULE' and x['record'].get('current_tick')==27156480
            and x['record'].get('selections')==20131 and x['record'].get('grants')==17523]
        require(len(found)==1,'unique matched rule prefix required');matches.append(found[0])
    reference=read(BOUNDARY/'results.json')['phase_seconds']['TRAIN_1']
    ratio=matches[1]['phase_seconds']['EVAL_RULE']/matches[0]['phase_seconds']['EVAL_RULE']
    atomic(OUT/'budget_basis.json',dict(training_collection_phase_seconds=reference,matched_rule_prefix=matches,
        measured_wall_ratio=ratio,scaled_actor_reference_seconds=reference*ratio,
        with_180_common_seconds=reference*ratio+180,proposed_whole_seconds=3600,
        completion_guaranteed=False,causal_attribution_of_timing_difference_unknown=True,
        sources={rel(x):sha(x) for x in timing_paths+[BOUNDARY/'results.json']},
        caveat='Different policy and tape can cost more; this is a bounded willingness based on observed variation, not a statistical upper bound'))
    p.update(id='KJ1_LAST_COUNTED_SAMPLING_EVALUATION_SUCCESSOR_20261031',
        authorization='User requested bounded continuation; technical checks only until whole budget increase is approved',
        evaluation_authorized=False,scientific_training_authorized=False,
        same_original_diagnostic=True,old_stops_and_fees_preserved=True,
        common_input_identity=original['inputs'],source_path_aliases={'goals.md':'THESIS_GOALS.md'},inherited=old)
    p['design']['evaluation']['policy']=DESCRIPTION
    p['execution']=dict(stage='EVAL_FINAL_RL',sampling_mode=MODE,authorization_reference=None,
        old_stop_disposition_reference=rel(PRIOR/'review.json'),
        reused_rule_receipt=rel(OUT/'EVAL_RULE.projected.receipt.json'))
    p['budget']=dict(wall_cap_seconds=3600,stage_cap_seconds=3420,common_cap_seconds=180,
        closeout_reserve_seconds=10,package_spent_before_run_seconds=0,
        old_balance_added_seconds=0,prior_identity_cap_seconds=old['same_E1_identity_authorized_cap_seconds'],
        proposed_identity_cap_seconds=old['same_E1_identity_spent_upper_seconds']+3600,
        proposed_cap_increase_seconds=old['same_E1_identity_spent_upper_seconds']+3600-old['same_E1_identity_authorized_cap_seconds'])
    p['successor']=dict(method_change='explicit stochastic execution instead of pointwise greedy; not equivalent optimization',
        seed_rule='copy exact LAST CPU Generator state; no new seed, repeat or checkpoint selection',
        development_only=True,previous_eval_access_preserved=True,full_actor_attempts=1,
        no_retraining=True,no_rule_rerun=True,no_environment_resume=True,
        no_SR_or_RA_contract_change=True,no_automatic_retry=True,
        same_candidate_same_core_unknown_costs_not_reset=True,
        mechanism_basis='THESIS_GOALS sections 2, 4.2 and 5: evaluate the registered learning policy with its actual sampling law; no radio/scenario mechanism added',
        decision='complete positive total/no class decrease is descriptive E2 consideration only; zero/negative closes this LAST; scope exit or cap means incomplete and stop')
    p['inputs']={('THESIS_GOALS.md' if f=='goals.md' else f):h for f,h in original['inputs'].items()}
    extra=[Path(__file__),ROOT/'r20_6g_tsn/research/kj1_stochastic_evaluation_v1.py',
        ROOT/'r20_6g_tsn/research/kj1_frozen_probability_evaluator_v1.py',
        ROOT/'r20_6g_tsn/research/kj1_independent_evaluation_v1.py',
        ROOT/'r20_6g_tsn/research/kj1_stage_reuse_v1.py',OUT/'PLAN.md',OUT/'budget_basis.json',
        PRIOR/'review.json',REUSE/'EVAL_RULE.receipt.json',REUSE/'LAST.receipt.json',
        SOURCE/'protocol.json',SOURCE/'results.json',SOURCE/'review.json',
        ROOT/'r20_6g_tsn/tools/start_windowless_python_task.ps1']
    for path in extra:p['inputs'][rel(path)]=sha(path)
    atomic(OUT/'protocol.draft.json',p)
    atomic(TECH/'protocol.json',dict(wall_cap_seconds=60,one_attempt=True,environment_constructed=False,
        new_business_evaluations=0,new_training_updates=0,inputs=p['inputs'],
        draft_sha256=sha(OUT/'protocol.draft.json'),inherited=old,
        technical_cost_is_inside_proposed_3600=True,technical_cost_within_old_remaining=True))
    meter_spec(TECH,MODULE,['check'],60,old,TECH/'protocol.json','NO_ENVIRONMENT_SAMPLING_AND_REUSE_CHECK')

def structural_checks(p):
    from unittest.mock import patch
    from r20_6g_tsn.research import kj1_frozen_probability_evaluator_v1 as E
    from r20_6g_tsn.research import kj1_stochastic_evaluation_v1 as W
    from r20_6g_tsn.research.kj1_stage_reuse_v1 import verify_receipt,comparison_contract,check_stage_budget,aggregate
    source=ast.parse((ROOT/'r20_6g_tsn/research/kj1_independent_evaluation_v1.py').read_text('utf-8'))
    target=ast.parse((ROOT/'r20_6g_tsn/research/kj1_stochastic_evaluation_v1.py').read_text('utf-8'))
    names=['Runner','rollout','tape','save_session','timed','switch','stage'];verified=[]
    for name in names:
        a=next(n for n in ast.walk(source) if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==name)
        b=copy.deepcopy(next(n for n in ast.walk(target) if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==name))
        if name=='rollout':
            calls=[n for n in ast.walk(b) if isinstance(n,ast.Call) and len(n.args)>2 and isinstance(n.args[1],ast.Attribute) and isinstance(n.args[1].value,ast.Name) and n.args[1].value.id=='H' and n.args[1].attr=='select']
            require(len(calls)==1,'exactly one policy-selection call');call=calls[0]
            require(isinstance(call.args[2],ast.Name) and call.args[2].id=='sampler','dedicated sampler not used')
            call.args[2]=ast.Name(id='policy',ctx=ast.Load())
            kw=next(x for x in call.keywords if x.arg=='deterministic')
            require(isinstance(kw.value,ast.Constant) and kw.value.value is False,'sampling not explicit')
            kw.value=ast.UnaryOp(op=ast.Not(),operand=ast.Name(id='train',ctx=ast.Load()))
        require(ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False),'scientific core changed: '+name)
        verified.append(name)
    original=read(REUSE/'EVAL_RULE.receipt.json');projected=E.projected_rule_receipt(original,p,ROOT)
    verify_receipt(projected,comparison_contract(p));atomic(OUT/'EVAL_RULE.projected.receipt.json',projected)
    rejected=[]
    for key in ('fixed','common_policy','rule','evaluation','original_common_input_identity','tape_sha256','namespace'):
        changed=copy.deepcopy(original['payload']);changed['comparison_contract'][key]={'unexpected':True}
        # Only the initial receipt verification is mocked; projection must still
        # reject every common-contract change independently of file validity.
        with patch.object(E,'verify_receipt',return_value=changed):
            try:E.projected_rule_receipt(original,p,ROOT)
            except (ValueError,KeyError):rejected.append(key)
            else:raise AssertionError('common contract mutation accepted: '+key)
    W.OUT=OUT
    forbidden=[]
    for label,allowed,stage in [('pending_budget',False,'EVAL_FINAL_RL'),('rule_rerun',True,'EVAL_RULE')]:
        q=copy.deepcopy(p);q['evaluation_authorized']=allowed;q['execution']['stage']=stage
        expected='evaluation-only authorization required' if not allowed else 'only the missing actor arm may execute'
        with patch.object(W,'read',side_effect=lambda f:q if Path(f).name=='protocol.json' else {'protocol_sha256':'fixture'}),patch.object(W,'sha',return_value='fixture'):
            try:W.verify()
            except ValueError as error:require(str(error)==expected,'wrong rejection');forbidden.append(label)
            else:raise AssertionError('forbidden execution admitted')
    budget=W.validate_independent_budget(p,lambda s,n,d:check_stage_budget(s,n,d,p))
    return dict(unchanged_core_AST=verified,only_rollout_delta='H.select receives frozen sampler and deterministic=False',
        rejected_common_contract_changes=rejected,forbidden_execution_rejected=forbidden,budget_boundaries=budget,
        reuse=aggregate(projected,None),rule_actions_and_outcome_unchanged=True)

def check():
    from r20_6g_tsn.research.kj1_progress_journal_v1 import AppendProgress
    log=AppendProgress(TECH/'progress.jsonl');spec=read(TECH/'spec.json');q=read(TECH/'protocol.json')
    next_report=0.;phase='IMPORT'
    def guard():
        nonlocal next_report
        now=time.perf_counter()
        if now>=spec['billing_entry_perf']+55:raise TimeoutError('TECHNICAL_CAP')
        if (TECH/'STOP_REQUEST.json').exists():raise RuntimeError('COOPERATIVE_STOP')
        if now>=next_report:log.publish(dict(phase=phase,optimizer_updates=0));next_report=now+1
    result=dict(complete=False,optimizer_updates=0,new_business_evaluations=0,environment_constructed=False)
    try:
        guard();require(sha(OUT/'protocol.draft.json')==q['draft_sha256'],'draft changed')
        p=read(OUT/'protocol.draft.json')
        require(Path(sys.executable).name.lower()=='pythonw.exe' and sha(sys.executable)==p['interpreter_sha256'],'verified windowless interpreter required')
        for file,h in q['inputs'].items():guard();require(sha(ROOT/file)==h,'changed input: '+file)
        import torch
        from r20_6g_tsn.research.kj1_frozen_last_evaluation_v1 import restore_and_validate
        from r20_6g_tsn.research.kj1_frozen_probability_evaluator_v1 import validate_sampling
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        phase='FROZEN_LAST';policy,session=restore_and_validate(p,guard,TECH)
        phase='SAMPLING';result['sampling']=validate_sampling(policy,session,p,TECH,guard)
        phase='COMMON_CONTRACT';result['structure']=structural_checks(p);guard()
        result.update(complete=True,status='PASS_TECHNICAL__WHOLE_BUDGET_APPROVAL_PENDING')
    except BaseException as error:result.update(reason=str(error),traceback=traceback.format_exc())
    atomic(TECH/'results.json',result);log.close();return 0 if result['complete'] else 1

def settle_check():
    q=read(TECH/'protocol.json');m=read(TECH/'settlement.json');r=read(TECH/'results.json');old=q['inherited']
    require(m['final'] and m['training_updates_exact'] and m['training_updates']==0,'technical settlement missing')
    charge=m['phase_charged_seconds'];new=copy.deepcopy(old)
    for key in ('same_E1_identity_spent_lower_seconds','same_E1_identity_spent_upper_seconds',
                'cumulative_charge_lower_seconds','cumulative_conservative_occupancy_seconds','E1_lineage_recorded_lower_seconds'):
        new[key]+=charge
    new['conservative_remaining_seconds']=new['same_E1_identity_authorized_cap_seconds']-new['same_E1_identity_spent_upper_seconds']
    review=dict(status='READY_FOR_EXPLICIT_WHOLE_BUDGET_DECISION' if r['complete'] and m['target_return_code']==0 and charge<=60 else 'TECHNICAL_STOP',
        technical_charge_seconds=charge,cost=new,proposed_package_includes_this_charge=True,
        proposed_package_remaining_seconds=3600-charge,automatic_evaluation_authorized=False,
        old_SR_stop_retained=True,new_full_business_evaluations=0)
    atomic(OUT/'review.json',review);return review

def prepare_evaluation(authorization):
    require(not (RUN/'protocol.json').exists(),'one actor attempt only')
    review=read(OUT/'review.json');p=read(OUT/'protocol.draft.json');a=read(authorization)
    require(review['status']=='READY_FOR_EXPLICIT_WHOLE_BUDGET_DECISION','technical gate did not pass')
    require(a.get('user_approved') is True and a.get('whole_package_seconds')==3600 and a.get('exact_user_message'),
        'explicit user approval of the whole 3600-second package required')
    require(a.get('draft_sha256')==sha(OUT/'protocol.draft.json'),'approval must bind this draft')
    require(a.get('old_balance_added_seconds')==0,'old balance cannot be stacked')
    p['evaluation_authorized']=True;p['authorization']=a['exact_user_message']
    p['execution']['authorization_reference']=rel(authorization);p['inherited']=review['cost']
    p['budget']['package_spent_before_run_seconds']=review['technical_charge_seconds']
    p['budget']['identity_total_cap_seconds']=p['budget']['proposed_identity_cap_seconds']
    for path in [authorization,OUT/'review.json',OUT/'protocol.draft.json',OUT/'EVAL_RULE.projected.receipt.json',TECH/'results.json',TECH/'settlement.json']:
        p['inputs'][rel(path)]=sha(path)
    for f,h in p['inputs'].items():require(sha(ROOT/f)==h,'changed input: '+f)
    require(sha(TECH/'protocol.json')==read(TECH/'spec.json')['inherited_evidence_sha256'],'technical protocol changed')
    atomic(RUN/'protocol.json',p)
    atomic(RUN/'launch.json',dict(registration_seconds=0,protocol_sha256=sha(RUN/'protocol.json'),
        registration_included_in_supervisor_interval=True))
    remaining=3600-review['technical_charge_seconds']
    meter_spec(RUN,WORKER,['worker',str(RUN),'--deadline',str(ENTER+remaining)],remaining,review['cost'],RUN/'protocol.json','ONE_FROZEN_LAST_SAMPLING_EVALUATION')

def admit():
    from r20_6g_tsn.research.kj1_stage_reuse_v1 import admit_completed_evaluation,verify_receipt,aggregate,seal,write_new
    p=read(RUN/'protocol.json');r=read(RUN/'results.json');m=read(RUN/'settlement.json')
    charge=p['budget']['package_spent_before_run_seconds']+m['phase_charged_seconds']
    require(charge<=3600 and charge-r['phase_seconds']['EVAL_FINAL_RL']<=180,'whole package/common budget exceeded')
    sampling=read(RUN/'sampling_state.json')
    require(sampling['original_policy_generator_unchanged'] and sampling['training_updates']==0,'frozen sampling state')
    for which in ('initial','final'):require(sha(RUN/('evaluation_rng_'+which+'.pt'))==sampling[which+'_sha256'],'sampling RNG binding')
    receipt=admit_completed_evaluation(RUN,RUN/'completed_base.receipt.json')['payload']
    receipt['sampling']=sampling
    for path in [RUN/'sampling_state.json',RUN/'evaluation_rng_initial.pt',RUN/'evaluation_rng_final.pt',OUT/'EVAL_RULE.projected.receipt.json']:
        receipt['artifacts'][rel(path)]=sha(path)
    receipt=seal(receipt);verify_receipt(receipt);write_new(OUT/'EVAL_FINAL_RL.receipt.json',receipt)
    paired=aggregate(read(OUT/'EVAL_RULE.projected.receipt.json'),receipt)
    paired.update(whole_successor_package_seconds=charge,old_SR_stop_retained=True)
    write_new(OUT/'comparison.json',paired);return paired

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare-check','check','settle-check','prepare-evaluation','admit'])
    parser.add_argument('--authorization',type=Path)
    args=parser.parse_args()
    if args.command=='prepare-check':prepare_check()
    elif args.command=='check':sys.exit(check())
    elif args.command=='settle-check':print(json.dumps(settle_check(),ensure_ascii=False))
    elif args.command=='prepare-evaluation':prepare_evaluation(args.authorization.resolve())
    else:print(json.dumps(admit(),ensure_ascii=False))

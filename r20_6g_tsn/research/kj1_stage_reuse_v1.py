"""Completed-stage receipts and fail-closed, independent evaluation dispatch.

No training, simulation, task launch or automatic retry in this module.
Receipts reference immutable source artifacts; they never resume environments.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_windowless_evaluation_v1_20261031'
OUT=ROOT/'r20_6g_tsn/artifacts/kj1_stage_reuse_v1_20261031'
STAGES=('EVAL_RULE','EVAL_FINAL_RL')

def read(path):return json.loads(Path(path).read_text('utf-8-sig'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def require(condition,message):
    if not condition:raise ValueError(message)
def write_new(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Published only after serialization; a partial file cannot validate its seal.
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
def seal(value):return dict(payload=value,sha256=digest(value))
def unseal(receipt):
    require(digest(receipt['payload'])==receipt['sha256'],'receipt changed')
    return receipt['payload']

def file_bindings(paths,root=ROOT):
    return {Path(p).resolve().relative_to(root.resolve()).as_posix():sha(p) for p in paths}

def comparison_contract(p):
    """Exact common comparison identity; actor checkpoint is separately recorded.

    Include the full originally frozen input map conservatively. A future actor
    may reference these unchanged common assets and bind its new weights apart.
    Altered common code/config cannot be silently approved by a cached receipt.
    Budget, output directory and goal document path are not business semantics.
    """
    return dict(fixed=p['design']['fixed'],common_policy=p['design']['method']['common'],
        rule=p['design']['rule'],evaluation=p['design']['evaluation'],
        original_common_input_identity=p.get('common_input_identity',p['inputs']),
        tape_sha256=p['recovery']['eval_tape_sha256'],namespace=p['recovery']['eval_namespace'])

def validate_outcome(outcome,contract):
    require(outcome.get('complete') is True,'incomplete stage is not reusable')
    require(outcome.get('role')=='EVAL/0','not the registered evaluation role')
    require(outcome.get('tape_sha256')==contract['tape_sha256'],'different evaluation tape')
    evaluation=outcome['evaluation'];classes=evaluation['classes']
    expected={'A0':500,'A1':500,'B0':250,'B1':250,'E2':10000}
    require(contract['fixed']['all_generated']==11500 and evaluation['generated']==11500,'full denominator required')
    require(set(classes)==set(expected),'class set mismatch')
    for name,n in expected.items():
        c=classes[name];require(c['generated']==n,'class denominator mismatch')
        require(all(type(c[k]) is int and c[k]>=0 for k in ('timely','late','undelivered')),'invalid class count')
        require(sum(c[k] for k in ('timely','late','undelivered'))==n,'class settlement mismatch')
    require(sum(c['timely'] for c in classes.values())==evaluation['timely'],'total settlement mismatch')
    return evaluation

def evaluation_receipt(stage,outcome,contract,artifacts,source_attempt,policy_sha256=None):
    require(stage in STAGES,'unknown stage');validate_outcome(outcome,contract)
    return seal(dict(kind='COMPLETE_EVALUATION_STAGE_V1',stage=stage,complete=True,
        comparison_contract=contract,contract_sha256=digest(contract),outcome=outcome,
        artifacts=artifacts,source_attempt=source_attempt,policy_sha256=policy_sha256,
        environment_resume=False,reuse_does_not_charge_original_run_again=True))

def verify_receipt(receipt,expected_contract=None,root=ROOT):
    v=unseal(receipt);require(v.get('complete') is True,'partial artifact')
    for name,h in v['artifacts'].items():require(sha(root/name)==h,'artifact changed: '+name)
    if v['kind']=='COMPLETE_EVALUATION_STAGE_V1':
        require(digest(v['comparison_contract'])==v['contract_sha256'],'contract seal mismatch')
        if expected_contract is not None:require(v['contract_sha256']==digest(expected_contract),'incompatible common comparison contract')
        validate_outcome(v['outcome'],v['comparison_contract'])
    return v

def aggregate(rule_receipt,actor_receipt,root=ROOT):
    a=verify_receipt(rule_receipt,root=root)
    require(a['stage']=='EVAL_RULE','rule receipt required')
    if actor_receipt is None:
        return dict(complete=False,paired_delta_timely=None,paired_delta_classes=None,
            missing=['EVAL_FINAL_RL'],rule_result=a['outcome']['evaluation'],
            run_authorized=False,stop_preserved=True)
    b=verify_receipt(actor_receipt,a['comparison_contract'],root)
    require(b['stage']=='EVAL_FINAL_RL','actor receipt required')
    x=a['outcome']['evaluation'];y=b['outcome']['evaluation']
    delta={k:y['classes'][k]['timely']-x['classes'][k]['timely'] for k in x['classes']}
    return dict(complete=True,paired_delta_timely=y['timely']-x['timely'],paired_delta_classes=delta,
        descriptive_protected_signal=y['timely']>x['timely'] and min(delta.values())>=0,
        formal_contract_PASS=None,unknown_thresholds=dict(rho=None,delta=None,epsilon=None),
        unique_source_attempts=sorted({a['source_attempt'],b['source_attempt']}),
        cost_rule='source attempt ledgers counted once; reuse verification is new overhead only',
        independent_confirmation=False)

def dispatch_one(stage,rule,actor):
    require(stage in STAGES,'unknown independent stage')
    return rule() if stage=='EVAL_RULE' else actor()

def check_stage_budget(seconds,now,deadline,p):
    if now>=deadline:raise TimeoutError('E1_TOTAL_WALL')
    stage=p['execution']['stage'];common='integration_data_import_save_closeout'
    require(set(seconds)<={common,stage},'unregistered independent phase')
    b=p['budget']
    if seconds.get(stage,0)>=b['stage_cap_seconds']:raise TimeoutError('PHASE_WALL:'+stage)
    if seconds.get(common,0)>=b['common_cap_seconds']-b['closeout_reserve_seconds']:
        raise TimeoutError('PHASE_WALL:'+common)

def admit_completed_evaluation(folder,destination):
    """Seal one completed independent arm only after final metered exit."""
    folder=Path(folder).resolve();p=read(folder/'protocol.json');r=read(folder/'results.json')
    meter=read(folder/'settlement.json');launch=read(folder/'launch.json')
    require(sha(folder/'protocol.json')==launch['protocol_sha256'],'protocol changed')
    require(meter['final'] and meter['target_return_code']==0 and meter['training_updates_exact']
        and meter['training_updates']==0,'no successful final zero-update settlement')
    require(r['complete'] and r.get('unselected_stage_executed') is False,'not an independent completed stage')
    stage=r['independent_stage'];require(stage==p['execution']['stage'],'wrong stage')
    require(set(r['rollouts'])=={stage} and r['data_roles_accessed']==['EVAL/0'],'unexpected stage or data access')
    require(r['optimizer_updates']==0 and r['selected_EVAL_from_empty_environment'],'state contamination')
    b=p['budget'];charge=launch['registration_seconds']+meter['phase_charged_seconds']
    require(charge<=b['wall_cap_seconds'],'total budget exceeded')
    common=charge-r['phase_seconds'][stage]
    require(r['phase_seconds'][stage]<=b['stage_cap_seconds'] and common<=b['common_cap_seconds'],'stage/common budget exceeded')
    for name,h in p['inputs'].items():require(sha(ROOT/name)==h,'execution input changed: '+name)
    state=read(folder/'frozen_state_validation.json')
    require(state['model_optimizer_generator_exact_after_selected_arm'],'policy state changed')
    contract=comparison_contract(p)
    receipt=evaluation_receipt(stage,read(folder/stage/'results.json'),contract,
        file_bindings([folder/'protocol.json',folder/'results.json',folder/'settlement.json',
            folder/'frozen_state_validation.json',folder/stage/'results.json',folder/stage/'actions.jsonl']),
        sha(folder/'protocol.json'),p['recovery']['checkpoint_sha256'] if stage=='EVAL_FINAL_RL' else None)
    verify_receipt(receipt,contract);write_new(destination,receipt)
    return receipt

def register_existing():
    require(not (OUT/'registry.json').exists(),'registration exists; verify, do not overwrite')
    p=read(SOURCE/'protocol.json');review=read(SOURCE/'review.json')
    contract=comparison_contract(p);attempt=sha(SOURCE/'protocol.json')
    require(review['status']=='RULE_COMPLETE__RL_SR_SCOPE_EXIT__PAIRED_INCOMPLETE','wrong source state')
    require(review['stopped_policy_review']['model_optimizer_generator_exact_to_LAST'],'LAST integrity not established')
    # Explicitly preserve the original path migration; do not edit old binding.
    require(sha(ROOT/'THESIS_GOALS.md')==p['inputs']['goals.md'],'goal body differs from original')
    for name,h in p['inputs'].items():
        path=ROOT/('THESIS_GOALS.md' if name=='goals.md' else name)
        require(sha(path)==h,'source input changed: '+name)
    boundary=ROOT/'r20_6g_tsn/artifacts/standard_nr_kj1_phase_boundary_e1_v1_20261031'
    training=read(boundary/'results.json')
    require(training['rollouts']['TRAIN_1']['complete'],'TRAIN1 incomplete')
    require(training['policy_lifetime_optimizer_updates']==6604 and training['update_results']['UPDATE_1']['complete'],
        'wrong or incomplete learning boundary')
    checkpoint=ROOT/p['recovery']['checkpoint_path'];require(sha(checkpoint)==p['recovery']['checkpoint_sha256'],'LAST changed')
    learning=seal(dict(kind='COMPLETE_LEARNING_BOUNDARY_V1',complete=True,
        assets=p['recovery'],learning=p['learning'],seed=p['seed'],training_resume_authorized=False,
        model_updates=6604,completed_episode_updates=2,all_historical_updates=10387,
        environment_resume=False,source_attempt=sha(boundary/'protocol.json'),
        artifacts=file_bindings([checkpoint,boundary/'protocol.json',boundary/'results.json',
            boundary/'checkpoint_review.json',SOURCE/'review.json'])))
    rule=evaluation_receipt('EVAL_RULE',read(SOURCE/'EVAL_RULE/results.json'),contract,
        file_bindings([SOURCE/'EVAL_RULE/results.json',SOURCE/'EVAL_RULE/protocol.json',
            SOURCE/'EVAL_RULE/actions.jsonl',SOURCE/'data/EVAL_0/manifest.json',
            ROOT/p['recovery']['eval_tape_path'],SOURCE/'protocol.json',SOURCE/'review.json',SOURCE/'settlement.json']),attempt)
    verify_receipt(learning);verify_receipt(rule,contract)
    write_new(OUT/'LAST.receipt.json',learning);write_new(OUT/'EVAL_RULE.receipt.json',rule)
    write_new(OUT/'comparison_contract.json',seal(contract))
    decision=aggregate(rule,None)
    decision.update(reuse=['TRAIN0/UPDATE0/TRAIN1/UPDATE1 provenance through LAST','LAST','EVAL_RULE'],
        source_rule_seconds=read(SOURCE/'EVAL_RULE/results.json')['seconds'],
        blocked_stage='EVAL_FINAL_RL',blocked_reason=read(SOURCE/'results.json')['reason'],
        remaining_old_budget_not_permission=True,automatic_jobs=[],
        independent_worker='r20_6g_tsn.research.kj1_independent_evaluation_v1',
        goal_path_migration=dict(original='goals.md',current='THESIS_GOALS.md',same_body=True))
    write_new(OUT/'execution_status.json',decision)
    write_new(OUT/'registry.json',seal(dict(receipts=file_bindings([OUT/'LAST.receipt.json',OUT/'EVAL_RULE.receipt.json']),
        old_stop=sha(SOURCE/'results.json'),ledger_source=str(SOURCE/'review.json'),
        inherited_cost=review['cost'],new_business_runs=0,new_training_updates=0,run_authorized=False)))
    return decision

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['register','verify','status'])
    args=parser.parse_args()
    if args.command=='register':v=register_existing()
    else:
        registry=unseal(read(OUT/'registry.json'))
        for f,h in registry['receipts'].items():require(sha(ROOT/f)==h,'registry receipt changed')
        verify_receipt(read(OUT/'LAST.receipt.json'));verify_receipt(read(OUT/'EVAL_RULE.receipt.json'))
        v=read(OUT/'execution_status.json')
    print(json.dumps(v,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

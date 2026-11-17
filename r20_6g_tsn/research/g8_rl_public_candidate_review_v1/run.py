import json
from pathlib import Path
from fractions import Fraction as F
from hashlib import sha256
from time import monotonic

BASE=Path(__file__).resolve().parents[2];ROOT=BASE.parent
PARENT=BASE/'artifacts/g8_rl_research_reassessment_v1'
REAL=BASE/'artifacts/g8_rl_exploratory_learning_v2'
OUT=BASE/'artifacts/g8_rl_public_candidate_review_v1'
REPORT=BASE/'docs/G8_RL_PUBLIC_MINIMAL_CANDIDATE_20261016.md'
KEYS=('time_excess','average_excess','worst_flow_miss','on_time_ratio','satisfied_ratio')
SIGNS=(1,1,1,-1,-1)


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return sha256(p.read_bytes()).hexdigest()
def rational(v):
    if isinstance(v,F):return str(v)
    if isinstance(v,dict):return {str(k):rational(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [rational(x) for x in v]
    return v
def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(rational(value),f,ensure_ascii=False,indent=2)
def phi(mean):
    active=[j for j in range(1,5) if mean[j]>F(1,100000000)]
    return tuple(F(j in active,len(active)) for j in range(5)) if active else (F(1),F(0),F(0),F(0),F(0))


def main():
    started=monotonic();assert not OUT.exists()
    parent=PARENT/'delivery_manifest.json';receipt=PARENT/'final_receipt.json'
    assert read(receipt)['passed'] and read(receipt)['manifest_sha256']==sha(parent)
    bindings=dict(read(parent)['bindings']);assert len(bindings)==7497
    for name,h in bindings.items():assert sha(ROOT/name)==h,name
    refs_path=BASE/'artifacts/g8_rl_exploratory_learning_v1/training_baselines.json'
    refs=read(refs_path);models=read(REAL/'model_results.json')
    source_files=[refs_path,REAL/'model_results.json',REPORT,*Path(__file__).parent.glob('*.py')]
    records={};nonzero=[]
    for p in sorted((REAL/'completed').glob('*.json')):
        row=read(p);meta=row.get('metadata',{})
        if meta.get('kind')!='training':continue
        source_files.append(p)
        delta=tuple(100*s*(F(row['values'][k])-F(refs[str(meta['index'])][k])) for k,s in zip(KEYS,SIGNS))
        key=meta['seed'],meta['arm'],meta['episode'];assert key not in records
        records[key]=dict(metadata=meta,costs=delta)
        if delta[0]:nonzero.append(dict(**meta,time_cost_delta_pp=delta[0]))
    assert len(records)==384 and len(nonzero)==10
    assert all(r['time_cost_delta_pp']>0 and r['index']==0 and r['episode'] in (1,33) for r in nonzero)
    assert {r['episode'] for r in nonzero if r['seed']==42}=={1}
    assert len({(r['split'],r['index']) for r in nonzero})==1
    bookkeeping=[];old_included=0;pre_included=0;old_time_batches=0;pre_time_batches=0
    for model in models:
        seed=model['seed'];arm=model['arm'];previous_mean=None;batchrows=[]
        for index,log in enumerate(model['logs']):
            batch=[records[seed,arm,i] for i in range(index*8+1,index*8+9)]
            mean=tuple(sum(r['costs'][j] for r in batch)/8 for j in range(5))
            assert all(abs(float(x)-y)<1e-12 for x,y in zip(mean,log['mean_cost_delta_pp']))
            old=phi(mean)
            assert all(abs(float(x)-y)<1e-14 for x,y in zip(old,log['coefficients']))
            pre=(F(1),F(0),F(0),F(0),F(0)) if previous_mean is None else phi(previous_mean)
            previous_mean=mean
            incidents=[r['metadata']['episode'] for r in batch if r['costs'][0]!=0]
            old_included+=len(incidents)*bool(old[0]);pre_included+=len(incidents)*bool(pre[0])
            old_time_batches+=bool(old[0]);pre_time_batches+=bool(pre[0])
            batchrows.append(dict(update=index+1,mean=mean,old_current_batch_coeff=old,
                proposed_prebatch_coeff_from_frozen_previous=pre,nonzero_time_episodes=incidents,
                hypothetical_loss_eligibility_only=True))
        assert sum(r['old_current_batch_coeff'][0]>0 for r in batchrows)==sum(r['proposed_prebatch_coeff_from_frozen_previous'][0]>0 for r in batchrows)
        bookkeeping.append(dict(seed=seed,arm=arm,batches=batchrows))
    assert (old_included,pre_included,old_time_batches,pre_time_batches)==(0,10,26,26)
    for seed in (42,43,44):
        for episode in range(1,65):assert records[seed,'noVQ',episode]['costs']==records[seed,'VQ',episode]['costs']
    for p in (BASE/'research/g8_rl_exploratory_learning_v2/learn.py',
              BASE/'research/g8_rl_exploratory_learning_v2/run.py',
              BASE/'research/g8_rl_exploratory_learning_v2/audit.py',
              BASE/'research/g8_rl_exploratory_learning_v2/common.py',
              BASE/'research/g8_rl_exploratory_learning_v2/runtime.py',
              BASE/'structured_rl/observer.py'):
        source_files.append(p)
    additional={p.relative_to(ROOT).as_posix():sha(p) for p in source_files}
    save(OUT/'coefficient_bookkeeping.json',dict(models=bookkeeping,
        training_episodes=384,nonzero_time_cost_episodes=nonzero,independent_exogenous_indices=[0],
        time_improvement_episodes=0,time_degradation_episodes=10,
        old_nonzero_time_records_with_time_coeff=old_included,
        hypothetical_prebatch_nonzero_time_records_with_time_coeff=pre_included,
        old_time_batches=old_time_batches,hypothetical_prebatch_time_batches=pre_time_batches,
        no_policy_or_optimizer_update=True,
        caveat='Frozen-history coefficient bookkeeping only; new-policy histories, acceptance and business outcomes were not evaluated.'))
    save(OUT/'candidate_specification.json',dict(status='SPEC_ONLY_NOT_ADMITTED',
        candidate='precommit_proposal_coefficients_from_previous_completed_batch',
        first_batch_coeff=[1,0,0,0,0],later_coeff='original Phi(previous completed batch mean costs)',
        current_batch_guard='unchanged v2 active/proxy/backtracking/KL checks',
        optimizer_network_features_and_deployment='unchanged',batch_size=8,
        VQ_role='unchanged public Z/Y features in actor and critic; not new multipliers or new reward',
        information='only previously released and fully settled terminal reports and recorded reference feedback',
        public_terminal_cost_reconstruction_verified=False,
        no_oracle_values_or_future_outcomes=True,training_started=False,
        no_guarantee_of_global_feasibility_or_advantage=True))
    save(OUT/'decision.json',dict(analysis_only=True,candidate_specified=True,
        real_training_admitted=False,full_fair_comparison_admitted=False,
        recommendation='Conclude current performance-optimization phase; preserve this hypothesis without new training.',
        rationale=['No positive time examples in frozen training.',
            'All informative time penalties come from repeated exogenous index0.',
            'Public terminal reward reconstruction, accepted updates and business effects not verified.',
            'A plausible use-of-feedback correction is not evidence of RL/VQ independent gain.'],
        fair_admission_conditions=['public terminal cost chain verified',
            'coefficients committed before current sampling and current guard unchanged',
            'actual accepted informative updates and feasible nonconcentrated development improvement',
            'old/new x noVQ/VQ controls and strong rule/BC with explicit information and compute costs',
            'fresh confirmation after freezing methods; original substantive-effect criterion retained'],
        boundary_execution_deferred_by_user=True,old_branch_stopped=True,real_v2_stopped=True,
        G8_original=False,old_real_task_starts=578,new_paths=0,new_real_tasks=0,new_real_training=0,
        new_Q_updates=0,new_value_propagations=0,new_policy_evaluations=0,new_optimizer_updates=0))
    for name,h in bindings.items():assert sha(ROOT/name)==h,name
    for name,h in additional.items():assert sha(ROOT/name)==h,name
    bindings.update(additional)
    for p in (parent,receipt,*OUT.glob('*.json')):bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    save(OUT/'delivery_manifest.json',dict(bindings=bindings,historical_inputs_unchanged=True,
        parent_manifest_sha256=sha(parent),analysis_only=True))
    for name,h in bindings.items():assert sha(ROOT/name)==h,name
    save(OUT/'final_receipt.json',dict(passed=True,verified_bindings=len(bindings),
        manifest_sha256=sha(OUT/'delivery_manifest.json'),audit_seconds=monotonic()-started,
        new_paths=0,new_real_tasks=0,new_real_training=0,new_Q_updates=0,
        new_value_propagations=0,new_policy_evaluations=0,new_optimizer_updates=0,
        old_real_task_starts=578))
    print(dict(passed=True,verified_bindings=len(bindings),nonzero_time_records=10,
        unique_exogenous_indices=[0],old_time_eligible=0,hypothetical_prebatch_time_eligible=10,
        old_time_batches=26,hypothetical_prebatch_time_batches=26,
        real_training_admitted=False,new_optimizer_updates=0,audit_seconds=monotonic()-started),flush=True)


if __name__=='__main__':main()

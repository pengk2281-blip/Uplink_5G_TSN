"""One bounded audit using only frozen logs; no learning or live policy driver."""
import argparse
import gzip
import json
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from time import monotonic
from .core import (COST_KEYS,TAU,KL_LIMIT,BACKTRACKING,terminal_costs,cost_delta,
    mean_cost,feasible,proposal_gate,aggregate_assessment,deployment_eligibility)

BASE=Path(__file__).resolve().parents[2];ROOT=BASE.parent
PARENT=BASE/'artifacts/g8_rl_acceptance_semantics_review_v1'
REAL=BASE/'artifacts/g8_rl_exploratory_learning_v2'
OLD=BASE/'artifacts/g8_rl_exploratory_learning_v1'
OUT=BASE/'artifacts/g8_rl_unified_acceptance_v1'
PROTO=BASE/'docs/G8_RL_UNIFIED_ACCEPTANCE_V1_PROTOCOL.md'
REPORT=BASE/'docs/G8_RL_UNIFIED_ACCEPTANCE_FINDINGS_20261016.md'
PARENT_SHA='99615dbe2026093b75cd505a95bff7b7fe9d4ace087498d45427619ffc66fc1e'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return sha256(p.read_bytes()).hexdigest()
def plain(x):
    if isinstance(x,F):return str(x)
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    return x
def save(name,value):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as stream:json.dump(plain(value),stream,ensure_ascii=False,indent=2,allow_nan=False)

def verify_parent(check=lambda:None):
    p=PARENT/'delivery_manifest.json';receipt=read(PARENT/'final_receipt.json')
    assert sha(p)==PARENT_SHA==receipt['manifest_sha256'] and receipt['passed']
    bindings=dict(read(p)['bindings']);assert len(bindings)==7536
    for name,digest in bindings.items():
        check();assert sha(ROOT/name)==digest,name
    return bindings


def audit():
    started=monotonic();assert not OUT.exists()
    def check():
        if monotonic()-started>=120:raise TimeoutError('frozen offline audit budget')
    verify_parent(check)
    paths=[PROTO,*Path(__file__).parent.glob('*.py'),BASE/'configs/stage8c3c.json',
        REAL/'model_results.json',REAL/'sample_results.json',REAL/'weights_seal.json',REAL/'decision.json',
        OLD/'training_baselines.json',PARENT/'minimal_repair_specification.json',PARENT/'saved_proxy_review.json',
        BASE/'research/g8_rl_exploratory_learning_v2/learn.py',BASE/'research/g8_rl_exploratory_learning_v2/finish.py',
        BASE/'research/g8_rl_exploratory_learning_v2/runtime.py',BASE/'research/g8_rl_exploratory_learning_v2/run.py']
    bindings={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    save('entry.json',dict(protocol_sha256=sha(PROTO),sources=bindings,parent_manifest_sha256=PARENT_SHA,
        new_paths=0,new_training=0,network_or_optimizer_imported=False,max_offline_seconds=120))
    cfg=read(BASE/'configs/stage8c3c.json');refs=read(OLD/'training_baselines.json')
    models=read(REAL/'model_results.json');records=[];terminals=[];baseline={};cache={}
    def load_existing(path,digest=None):
        check();actual=sha(path)
        if digest is not None:assert actual==digest
        bindings[path.relative_to(ROOT).as_posix()]=actual
        with gzip.open(path,'rt',encoding='utf-8') as stream:tr=json.load(stream)
        metrics=tr['metrics']
        payload=dict(accounting_tick=metrics['accounting_tick'],final_release_tick=metrics['final_release_tick'],
            full_FLUSH=tr['full_FLUSH'],flows=[{k:r[k] for k in ('flow','traffic_class','N','M','U_ticks')} for r in metrics['flows']])
        costs=terminal_costs(payload,cfg)
        return tr,payload,costs
    for p in sorted((REAL/'completed').glob('*.json')):
        bindings[p.relative_to(ROOT).as_posix()]=sha(p);r=read(p)
        tr,payload,values=load_existing(ROOT/r['path'],r['sha256'])
        assert all(values[k]==F(r['values'][k]) for k in COST_KEYS)
        assert tr.get('learning_metadata')==r['metadata']
        r=dict(r,unified_values=values,greedy=tr.get('greedy'),full_FLUSH=tr['full_FLUSH'])
        records.append(r)
        terminals.append(dict(path=r['path'],values=values,raw_reports_saved=any(k in tr for k in ('report_log','released_reports','cost_ledger','terminal_reports')),
            accounting_tick=payload['accounting_tick'],final_release_tick=payload['final_release_tick']))
        meta=r['metadata']
        if meta['kind']=='baseline':baseline['validation',meta['index']]=values
        if meta['kind'] in ('training','final'):
            cache[meta['kind'],meta['seed'],meta['arm'],meta.get('episode'),meta['split'],meta['index']]=r
    assert len(records)==545
    for i in range(32):
        p=OLD/'runs/baseline/train'/f'tape{i}.json.gz';tr,payload,values=load_existing(p)
        assert all(values[k]==F(refs[str(i)][k]) for k in COST_KEYS)
        baseline['train',i]=values
        terminals.append(dict(path=p.relative_to(ROOT).as_posix(),values=values,
            raw_reports_saved=any(k in tr for k in ('report_log','released_reports','cost_ledger','terminal_reports')),
            accounting_tick=payload['accounting_tick'],final_release_tick=payload['final_release_tick']))
    assert len(terminals)==577
    save('terminal_cost_equivalence.json',dict(traces=577,exact_cost_comparisons=2885,all_exact=True,
        raw_report_streams_available=sum(r['raw_reports_saved'] for r in terminals),
        public_report_ingress_verified=None,rows=terminals,
        cost_inputs='whitelist terminal N/M/U, identity/class, accounting/release clock, FLUSH, original contracts',
        private_packet_outcomes_or_decodes_used_for_costs=False))

    sample_old={(r['seed'],r['arm'],r['split'],r['index']):r for r in read(REAL/'sample_results.json')}
    seals={(r['seed'],r['arm']):r for r in read(REAL/'weights_seal.json')['models']}
    old_review={(r['seed'],r['arm'],r['update']):r for r in read(PARENT/'saved_proxy_review.json')['rows']}
    saved_proposals=[];model_rows=[];all_final_samples=0;batch_comparisons=0
    for model in models:
        check();seed=model['seed'];arm=model['arm'];logs=model['logs'];model_status=Counter()
        seal=seals[seed,arm];p=ROOT/seal['path'];assert sha(p)==seal['sha256'];bindings[p.relative_to(ROOT).as_posix()]=sha(p)
        final_actor=logs[-1]['actor_after'];online_hashes=[];online=[]
        for j,log in enumerate(logs):
            batch=[]
            for episode in range(j*8+1,j*8+9):
                i=(episode-1)%32;r=cache['training',seed,arm,episode,'train',i]
                assert r['greedy'] is False
                delta=cost_delta(r['unified_values'],baseline['train',i]);batch.append(delta)
                online.append(dict(episode=episode,actor_hash=log['actor_before'],cost_delta_pp=delta))
                online_hashes.append(log['actor_before'])
            exact_mean=mean_cost(batch);assert all(abs(float(a)-b)<1e-12 for a,b in zip(exact_mean,log['mean_cost_delta_pp']))
            batch_comparisons+=1
            decision=proposal_gate(log['mean_cost_delta_pp'],log['proxy_cost_delta_pp'],log['sampled_state_KL'])
            prior=old_review[seed,arm,j+1]
            if prior['new_violations']:assert not decision['proposal_passed'] and 'SIDE_BOUNDARY' in decision['reasons']
            if decision['proposal_passed']:
                assert not prior['component_cap_failures']
                assert decision['mode']!='TIME' or decision['proxy_feasible']
                assert decision['mode']!='REPAIR' or decision['repair_progress']
            if prior['side_increases'] and not prior['new_violations'] and not prior['existing_violations_growing']:
                assert 'SIDE_BOUNDARY' not in decision['reasons']
            model_status[decision['status']]+=1
            saved_proposals.append(dict(seed=seed,arm=arm,update=j+1,original_accepted=log['accepted'],
                saved_candidate_alpha=log['step_fraction'] if log['accepted'] else .125,
                decision=decision,old_saved_proxy_only=True,new_line_search_or_new_policy_evaluated=False))
        assessments={}
        for split,count in (('train',8),('validation',16)):
            deltas=[]
            for i in range(count):
                r=cache['final',seed,arm,None,split,i];assert r['greedy'] is True
                delta=cost_delta(r['unified_values'],baseline[split,i]);deltas.append(delta)
                prior=sample_old[seed,arm,split,i]
                assert delta==tuple(F(v) for v in prior['cost_delta_pp']);all_final_samples+=1
            assessment=aggregate_assessment(deltas)
            original=model['train_subset' if split=='train' else 'validation']
            assert assessment['mean_cost_delta_pp']==tuple(F(v) for v in original['mean_cost_delta_pp'])
            assert assessment['side_feasible']==original['empirical_side_feasible']
            assert assessment['substantive_time_gain']==original['substantive_time_gain']
            assert assessment['all_deletions_joint_positive']==original['sensitivity']['all_deletions_joint_positive']
            for lhs,rhs in zip(assessment['deletion_cost_vectors'],original['sensitivity']['leave_one_out']):
                assert lhs==tuple(F(v) for v in rhs['cost_delta_pp'])
                assert feasible(lhs)==rhs['side_constraints_noninferior']
            assessments[split]=assessment
        matching=[r for r in online if r['actor_hash']==final_actor]
        assert not matching, 'Unexpected fixed-final-policy evidence: stop rather than silently change coverage protocol'
        greedy=dict(mode='greedy',fixed_policy=True,actor_hash=final_actor,scope='validation0..15;H1966080;recent',
            complete_scope=True,full_FLUSH=True,assessment=assessments['validation'],
            identity_binding='original sealed run source, weights seal and final metadata; no per-trace parameter hash')
        old_eligibility=deployment_eligibility(None,greedy,None)
        repaired_eligibility=deployment_eligibility(None,None,None)
        assert old_eligibility['status']=='UNKNOWN' and not old_eligibility['deployment_qualified']
        assert old_eligibility['greedy_business_screen'] is False
        assert repaired_eligibility['status']=='UNKNOWN' and repaired_eligibility['greedy_business_screen'] is None
        model_rows.append(dict(seed=seed,arm=arm,saved_proposal_statuses=dict(model_status),
            original_fixed_greedy=assessments,final_actor_hash=final_actor,weight_file_sha256=seal['sha256'],
            online_training_records=len(online),distinct_online_actor_hashes=len(set(online_hashes)),
            training_records_at_final_actor_hash=len(matching),
            fixed_final_sampled_assessment=None,original_weights_deployment_eligibility=old_eligibility,
            repaired_trained_weights=None,repaired_version_deployment_eligibility=repaired_eligibility))
    assert len(saved_proposals)==48 and all_final_samples==144 and batch_comparisons==48
    total=Counter(r['decision']['status'] for r in saved_proposals)
    save('frozen_proposal_decisions.json',dict(status_counts=dict(total),rows=saved_proposals,
        not_a_retrained_policy_acceptance_rate=True,unrecorded_backtracking_outcomes=None,
        fixed_KL_limit=KL_LIMIT,fixed_backtracking=BACKTRACKING,tolerance_pp=TAU))
    save('deployment_qualification.json',dict(models=model_rows,old_model_final_greedy_assessments=12,
        final_samples_reproduced=144,batch_means_reproduced=48,
        repaired_trained_policy_performance=None,actual_report_ingress_verified=None,
        qualification_positive_branch_with_real_evidence_covered=False,
        mixed_online_training_records_not_promoted_to_fixed_policy_evidence=True))
    save('decision.json',dict(version_implemented=True,implementation_scope='isolated offline contracts; no live learner or receiver integration',
        common_terminal_costs_verified=True,component_protection_verified_on_saved_proxies=True,
        qualification_unknown_is_blocked=True,public_report_ingress_verified=None,
        repaired_RL_business_performance=None,repaired_RL_or_VQ_advantage=None,
        full_fair_comparison_recommended_now=False,full_fair_comparison_admitted=False,
        reasoning=['Semantics are now consistent, but no repaired fixed policy was generated or evaluated.',
            'All old final greedy differences are zero; observed useful time signals are penalties concentrated at index0.',
            'Public report ingress and fixed sampled-policy evidence remain absent.',
            'A tighter gate adds no beneficial actions or proven feasible policy support; complete comparison is not currently a priority.'],
        unknown_performance_is_not_a_failure=True,no_requirement_to_prove_RL_wins_before_comparison=True,
        next_action='Conclude local mechanism work; retain one implemented specification. No automatic follow-up experiments.',
        possible_future_resource_decision='One separately authorized full comparison may include an initial public-interface stop gate, original/repaired methods, noVQ/VQ and strong same-information baselines; no new local-mechanism ladder.',
        old_branch_stopped=True,real_v2_stopped=True,H_unchanged=True,G8_original=False,BOUNDARY_executed=False,
        old_real_task_starts=578,new_paths=0,new_real_tasks=0,new_training=0,new_optimizer_updates=0,
        new_policy_evaluations=0,new_graph_propagations=0))
    verify_parent(check)
    for name,digest in bindings.items():
        check();assert sha(ROOT/name)==digest,name
    elapsed=monotonic()-started;assert elapsed<120
    save('input_bindings.json',bindings)
    save('audit_receipt.json',dict(passed=True,offline_seconds=elapsed,max_offline_seconds=120,
        parent_bindings_unchanged=7536,terminal_summaries=577,exact_cost_comparisons=2885,
        batch_means=48,saved_proposals=48,final_sample_deltas=144,old_fixed_greedy_assessments=12,
        new_paths=0,new_training=0,new_optimizer_updates=0,new_policy_evaluations=0))
    print(json.dumps(dict(passed=True,status_counts=dict(total),offline_seconds=elapsed,
        old_qualification='UNKNOWN',new_qualification='UNKNOWN',full_comparison_recommended=False),ensure_ascii=False),flush=True)


def seal():
    started=monotonic();bindings=verify_parent();assert REPORT.exists() and read(OUT/'audit_receipt.json')['passed']
    for name,digest in read(OUT/'input_bindings.json').items():
        assert sha(ROOT/name)==digest,name
        bindings[name]=digest
    for p in (PARENT/'delivery_manifest.json',PARENT/'final_receipt.json',PROTO,REPORT,*Path(__file__).parent.glob('*.py'),*OUT.glob('*.json')):
        bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    save('delivery_manifest.json',dict(bindings=bindings,parent_manifest_sha256=PARENT_SHA,historical_inputs_unchanged=True))
    for name,digest in bindings.items():assert sha(ROOT/name)==digest,name
    save('final_receipt.json',dict(passed=True,verified_bindings=len(bindings),manifest_sha256=sha(OUT/'delivery_manifest.json'),
        seal_seconds=monotonic()-started,old_real_task_starts=578,new_paths=0,new_training=0,new_optimizer_updates=0,new_policy_evaluations=0))
    print(json.dumps(read(OUT/'final_receipt.json'),ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seal',action='store_true');args=parser.parse_args()
    if args.seal:seal()
    else:
        try:audit()
        except Exception as error:
            if OUT.exists() and not (OUT/'failure.json').exists():save('failure.json',dict(error=repr(error),stopped=True,new_training=0))
            raise

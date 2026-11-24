"""All fixed scenarios, matched policy seeds, exact reload repeats and losses."""
from fractions import Fraction
import json
import math
from time import perf_counter_ns
from .stage7_suite import load_suite
from .stage8_protocol import PACK,settings,runtime_bindings
from .run_stage7 import semantic_value,digest,portable
from ..verification.stage7_integrity import WORKSPACE,sha,write
from ..verification.stage7_bounds import audit_report
from ..mechanisms.vq_environment import VQEnvironment
from rl_training.stage8_vq_runtime import Stage8PPO


def normalized(value):
    value=semantic_value(value)
    if isinstance(value,dict):return {k:normalized(v) for k,v in value.items() if k not in ('actor_cpu_ns','mechanism_step_cpu_ns')}
    if isinstance(value,list):return [normalized(v) for v in value]
    return value


def load_actor(directory):
    manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    if sha(directory/'last.pt')!=manifest['last_sha256']:raise ValueError('checkpoint modified')
    expected=runtime_bindings();expected['variant_settings']=manifest['bindings']['variant_settings']
    if manifest['bindings']!=expected:raise ValueError('current numerical/mechanism sources changed')
    return Stage8PPO.load(directory/'last.pt',expected_bindings=expected),manifest


def replay(scenario,c,directory):
    actor,manifest=load_actor(directory);recipe=settings();recipe.update(manifest['bindings']['variant_settings'])
    env=VQEnvironment(c,actor.variant,recipe);obs,info=env.reset(scenario,seed=0)
    entropies=[];actions=[];actor_cost=[];step_cost=[];choice=[]
    while not info['terminated']:
        begin=perf_counter_ns();probabilities=actor.probabilities(obs)
        action,_,_=actor.act(obs,deterministic=True);actor_cost.append(perf_counter_ns()-begin)
        entropy=-sum(p*math.log(p) for p in probabilities if p>0)
        entropies.append(entropy);actions.append(action)
        if sum(obs.action_mask)>1:choice.append((action,entropy))
        begin=perf_counter_ns();obs,_,done,truncated,_=env.step(action);step_cost.append(perf_counter_ns()-begin)
        if truncated:raise ValueError('frozen complete-drain evaluation required')
        info={'terminated':done}
    report=portable(env.report());base=env.base._sim
    actual={'packet_specs':[portable(base._specs[p.packet_id].__dict__) for p in scenario.packets],
        'TB_outcomes':base.outcomes._outcomes,'gateway_entries':base._gateway_entries,
        'integer_model':report['effective_integer_config'],'evaluation_seed':0}
    report['shared_actual_environment_sha256']=digest(actual)
    report['actor_cpu_ns']=actor_cost;report['mechanism_step_cpu_ns']=step_cost
    report['policy_entropies']=entropies
    report['choice_states']={'count':len(choice),'non_idle_choices':sum(a!=0 for a,_ in choice),
        'mean_entropy':sum(e for _,e in choice)/len(choice) if choice else None}
    report['checkpoint_sha256']=manifest['last_sha256']
    report['proxy_accuracy_scope']='Only generated radio packets. Gateway-only cases have no local radio proxy denominator.'
    return report


def mechanism_audit(report,scenario,c,variant):
    audit=audit_report(report,scenario,c)
    radio_ids=set(p.packet_id for p in scenario.packets)-set(dict(scenario.gateway_entries))
    settlements=report['proxy_settlements'];accounted=[p for s in settlements for p in s['packet_ids']]
    true_miss={pid for pid in radio_ids if not report['packets'][pid]['on_time']}
    proxy_miss={pid for s in settlements for pid in s['proxy_miss_ids']}
    coeff=Fraction(settings()['penalty_coefficient']) if variant in ('C','C_calibrated') else Fraction(0)
    if variant=='C_calibrated':coeff*=Fraction(settings()['calibrated_confidence'])
    components=report['reward_components']
    correct_rewards=all(abs(row['reward']-(row['base_reward']-float(coeff*Fraction(row['pressure']))))<1e-12 for row in components)
    checks={'same_radio_proxy_denominator':set(accounted)==radio_ids and len(accounted)==len(set(accounted)),
        'nonnegative_debt':all(Fraction(z)>=0 for row in report['vq_trajectory'] for z in row['Z'].values()),
        'reward_decomposition':correct_rewards,
        'original_actual_base_reward':report['rl_reward_sum']==report['metrics']['on_time'],
        'no_unexpected_invalid_action':not report['invalid_rl_actions']}
    audit['checks'].update(checks);audit['passed'] &= all(checks.values())
    # Accuracy is measured, not imposed as a universal validity criterion.
    audit['proxy_comparison']={'radio_packets':len(radio_ids),'true_misses':len(true_miss),'proxy_misses':len(proxy_miss),
        'disagreements':sorted(true_miss.symmetric_difference(proxy_miss))}
    return audit


def evaluate():
    recipe=settings();_,suite=load_suite()
    frozen=json.loads((WORKSPACE/'artifacts/stage7/evaluation/review.json').read_text(encoding='utf-8'))
    metrics={};checks={};hashes={};costs={}
    for s,c,definition,trace_seed,overlay in suite:
        metrics[s.name]={};checks[s.name]={};hashes[s.name]={};costs[s.name]={}
        for seed in recipe['training_seeds']:
            for variant in recipe['variants']:
                key=variant+':'+str(seed);directory=PACK/'training'/variant/f'seed{seed}'
                report=replay(s,c,directory);repeated=replay(s,c,directory)
                audit=mechanism_audit(report,s,c,variant)
                audit['checks']['exact_reload_replay']=normalized(report)==normalized(repeated)
                audit['checks']['same_frozen_environment_inputs']=report['shared_actual_environment_sha256']==frozen['shared_environment_fingerprints'][s.name]['PPO_without_VQ']
                audit['passed'] &= audit['checks']['exact_reload_replay'] and audit['checks']['same_frozen_environment_inputs']
                report.update(scenario=s.name,definition=definition,trace_seed=trace_seed,overlay=overlay,
                    audit=audit,policy_seed=seed,evaluation_trace_sha256=recipe['evaluation_trace_sha256'],
                    FDRS_comparison_label='FDRS (paper-level reimplementation; R20 adapter; R1 timing assumption)')
                write(PACK/'evaluation/replays'/(s.name+'_'+variant+'_'+str(seed)+'.json'),report)
                metrics[s.name][key]={'actual':report['metrics'],'proxy':audit['proxy_comparison'],
                    'choice_states':report['choice_states'],
                    'maximum_debt':max((float(Fraction(z)) for row in report['vq_trajectory'] for z in row['Z'].values()),default=0),
                    'maximum_shadow_R':max((row['R'] for row in report['vq_trajectory']),default=0),
                    'reward_sum':report['mechanism_reward_sum']}
                checks[s.name][key]=audit;hashes[s.name][key]=digest(normalized(report))
                costs[s.name][key]={'actor_mean_ns':sum(report['actor_cpu_ns'])/len(report['actor_cpu_ns']) if report['actor_cpu_ns'] else None,
                    'step_mean_ns_including_kernel':sum(report['mechanism_step_cpu_ns'])/len(report['mechanism_step_cpu_ns']) if report['mechanism_step_cpu_ns'] else None,
                    'scope':'actor diagnostics include probability/entropy probe; step cost includes physical kernel and mechanism, not pure decision latency'}
        print('evaluated '+s.name,flush=True)
    result={'passed':all(r['passed'] for values in checks.values() for r in values.values()),
        'scenario_count':len(suite),'policy_replays':len(suite)*len(recipe['variants'])*len(recipe['training_seeds']),
        'each_replayed_twice':True,'metrics':metrics,'checks':checks,'semantic_hashes':hashes,'CPU_diagnostics':costs,
        'paired_training_seeds':recipe['training_seeds'],'variants':recipe['variants'],
        'evaluation_trace_sha256':recipe['evaluation_trace_sha256'],'claims_method_improvement':False}
    write(PACK/'evaluation/review.json',result);return result


if __name__=='__main__':
    result=evaluate();print(json.dumps({k:v for k,v in result.items() if k not in ('metrics','checks','semantic_hashes','CPU_diagnostics')},indent=2))
    raise SystemExit(0 if result['passed'] else 2)

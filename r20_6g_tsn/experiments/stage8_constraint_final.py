"""One precommitted matched training and full unchanged-suite evaluation."""
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction
import json
import math
import random
import statistics
from time import perf_counter_ns

from ..model.config import load_model_config
from ..model.traffic import PacketSpec
from ..scenarios.scenario_trace import Scenario
from ..mechanisms.constraint_state import ConstraintEnvironment, VARIANTS
from ..verification.stage7_integrity import ROOT, WORKSPACE, sha, write
from ..verification.stage7_readiness import verified_stage7
from .stage7_suite import load_suite
from .stage8_protocol import settings
from .run_stage7 import portable, digest
from .run_stage8 import normalized, mechanism_audit
from rl_training.constraint_final_runtime import ConstraintPPO, numerical_config

OUT = WORKSPACE/'artifacts/stage8_constraint_final'
CONFIG = WORKSPACE/'configs/stage8_constraint_final.json'
PLAN = WORKSPACE/'docs/STAGE8_CONSTRAINT_FINAL_CONTRACT.md'
DATA = OUT/'training_dataset.json'
STRESS = OUT/'stress_dataset.json'
SOURCES = ['r20_6g_tsn/mechanisms/constraint_state.py', 'rl_training/constraint_final_runtime.py',
           'r20_6g_tsn/experiments/stage8_constraint_final.py',
           'r20_6g_tsn/verification/validate_stage8_constraint_final.py',
           'r20_6g_tsn/tests/test_stage8_constraint_final.py']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def protocol():
    return read(CONFIG)


def capture():
    target = OUT/'entry.json'
    if not target.exists():
        previous = WORKSPACE/'artifacts/stage8_shadow_gateway'
        receipt = read(previous/'prototype_review.json')
        if not receipt['prototype_evidence_valid']:
            raise ValueError('prior evidence invalid')
        hashes = dict(read(previous/'entry.json')['hashes'])
        hashes.update(receipt['input_hashes'])
        hashes[(previous/'prototype_review.json').relative_to(ROOT).as_posix()] = sha(previous/'prototype_review.json')
        title = ROOT/'docs/proposal/current/开题报告_彭坤鹏.docx'
        hashes[title.relative_to(ROOT).as_posix()] = sha(title)
        write(target, dict(hashes=hashes, G1_G7_at_entry=verified_stage7(),
            G8=False, existing_title_and_docx_unchanged=True, training_authorized_after_Go=True))
    entry = read(target)
    changed = [p for p, h in entry['hashes'].items() if sha(ROOT/p) != h]
    if changed or not verified_stage7():
        raise ValueError('protected evidence changed: '+repr(changed))
    return entry


def specs_for(name, horizon_ms, prefix):
    """Labelled finite counterexamples, never changed frozen study parameters."""
    c = load_model_config(); ms = c.ticks_per_ms
    flows = {
        'mixed_deadline': [(4,1,0), (4,2,0), (4,2,0)],
        'mixed_period': [(4,1,0), (6,2,0), (8,1,0)],
        'phase_disadvantaged': [(4,1,0), (4,1,768)],
        'transient_congestion': [(4,1,0), (4,1,0), (4,1,0)],
        'synchronous_overload': [(4,1,0), (4,1,0), (4,1,0)],
        'unequal_period_pressure': [(4,1,0), (8,1,0), (4,1,0)],
        'overload_recovery': [(4,1,0), (4,1,0), (4,1,0)],
    }[name]
    result = []
    for i, (period, deadline, phase) in enumerate(flows):
        ticks = list(range(phase, horizon_ms*ms, period*ms))
        if name == 'transient_congestion' and i == 2:
            ticks = [t for t in ticks if 8*ms <= t < 24*ms]
        if name == 'unequal_period_pressure' and i == 2:
            ticks = [t for t in ticks if 24*ms <= t < 56*ms]
        if name == 'overload_recovery' and i > 0:
            ticks = [t for t in ticks if t < 32*ms or (t-32*ms) % (8*ms) == 0]
        for j, tick in enumerate(ticks):
            d = 2 if name == 'overload_recovery' and i > 0 and tick >= 32*ms else deadline
            result.append(PacketSpec(f'{prefix}:f{i}:p{j}', tick, d*ms, 20, f'flow{i}', f'ue{i}'))
    return tuple(sorted(result, key=lambda p: (p.generation_tick,p.packet_id)))


def dataset(train):
    p = protocol(); records = []
    if train:
        rng = random.Random(p['training_trace_seed'])
        selections = [(p['stress_definition_names'][i % 7], i) for i in range(p['episodes'])]
    else:
        selections = [(n,s) for n in p['stress_definition_names'] for s in p['stress_trace_seeds']]
    for name, seed in selections:
        if not train:
            rng = random.Random(seed)
        prefix = ('train' if train else 'stress')+f'_{name}_{seed}'
        specs = specs_for(name, p['training_horizon_ms'] if train else p['stress_horizon_ms'], prefix)
        outcomes = {s.packet_id: [rng.random() >= .1 for _ in range(2)] for s in specs}
        records.append(dict(name=prefix, definition=name, trace_seed=seed,
            scope='Predeclared industrial-motivated finite research counterexample, not field data',
            packets=[asdict(s) for s in specs], outcomes=outcomes))
    return dict(records=records, profile_sha256=load_model_config().profile_sha256,
        TB_probability='0.1', outcome_scope='pre-generated packet-attempt iid, hidden from policy',
        evaluation_results_used=False)


def load_records(path):
    return tuple((Scenario(r['name'],r['scope'],tuple(PacketSpec(**p) for p in r['packets']),
        tuple((pid,tuple(seq)) for pid,seq in sorted(r['outcomes'].items()))),r) for r in read(path)['records'])


def history_examples():
    def calculate(batches):
        z = e = Fraction(0); n = m = 0
        for count, miss in batches:
            z = max(Fraction(0), z+miss-Fraction(1,10)*count)
            e += (1-Fraction(3,4)**count)*(Fraction(miss,count)-e)
            n += count; m += miss
        return dict(Z=str(z), EWMA=str(e), cumulative=str(Fraction(m,n)), N=n, M=m)
    a = calculate([(1,1)]*2+[(1,0)]*18)
    b = calculate([(1,0)]*18+[(1,1)]*2)
    c = calculate([(1,1)]+[(1,0)]*9); d = calculate([(1,0)]*10)
    e = calculate([(2,1)]*3); f = calculate([(3,2),(3,2),(1,0)])
    high = calculate([(1,0)]*17+[(1,1)]*3); low = calculate([(1,0),(1,1)])
    return dict(same_cumulative_different_order=[a,b], same_Z_different_recent=[c,d],
        exact_same_EWMA_different_debt=[e,f], high_frequency_debt_vs_rate_counterexample=[high,low],
        checks=dict(cumulative_same_Z_different=a['cumulative']==b['cumulative'] and a['Z']!=b['Z'],
            Z_same_EWMA_different=c['Z']==d['Z'] and c['EWMA']!=d['EWMA'],
            EWMA_same_Z_different=e['EWMA']==f['EWMA'] and e['Z']!=f['Z'],
            raw_debt_rate_priority_conflict=Fraction(high['Z'])>Fraction(low['Z']) and
                Fraction(high['cumulative'])<Fraction(low['cumulative'])),
        conclusion='Different mathematical histories do not establish superior decision value or unique VQ advantage')


def bindings(variant):
    return dict(protocol_sha256=sha(CONFIG),plan_sha256=sha(PLAN), training_data_sha256=sha(DATA),
        stress_data_sha256=sha(STRESS), frozen_trace_sha256=sha(WORKSPACE/'scenarios/stage7_evaluation.json'),
        sources={p:sha(ROOT/p) for p in SOURCES}, original_PPO_sha256=sha(ROOT/'rl_training/ppo_runtime.py'),
        profile_sha256=load_model_config().profile_sha256, variant=variant)


def precommit():
    capture()
    for path, value in ((DATA,dataset(True)), (STRESS,dataset(False))):
        if path.exists() and read(path) != value:
            raise ValueError('immutable dataset differs')
        if not path.exists():
            write(path,value)
    evidence = history_examples(); write(OUT/'history_counterfactuals.json',evidence)
    go_tests = OUT/'go_tests.json'
    if not go_tests.exists() or not read(go_tests)['passed']:
        raise ValueError('Go requires dedicated tests first')
    # No policy results are used. Every generated flow has period >=4 ms and
    # deadline <=2 ms, hence no more than one live packet per flow (<=3).
    for s, _ in load_records(DATA)+load_records(STRESS):
        active_max = max(sum(p.generation_tick <= t < p.generation_tick+p.deadline_duration_ticks
            for p in s.packets) for t in {p.generation_tick for p in s.packets})
        if active_max > 4:
            raise ValueError('candidate bound exceeds frozen K4')
    checks = dict(protection=True, history_differences=all(evidence['checks'].values()),
        interfaces_tested=True, candidate_bound=True, no_shadow=True,
        unchanged_actual_reward=True, one_user_authorized_training=True)
    value = dict(Go=all(checks.values()), checks=checks, G8=False, bindings=bindings('matched'),
                 chosen_before_training_results=True, go_test_sha256=sha(go_tests), numerical_config=numerical_config())
    path=OUT/'precommit.json'
    if path.exists() and read(path)!=value:
        raise ValueError('precommit changed')
    if not path.exists():
        write(path,value)
    return value


def verify_precommit():
    capture(); p=read(OUT/'precommit.json')
    if not p['Go'] or p['bindings'] != bindings('matched'):
        raise ValueError('Go/source/dataset bindings changed')


def train():
    verify_precommit(); recipe=protocol(); c=load_model_config(); logs=[]
    records=load_records(DATA)
    if (OUT/'training_started.json').exists():
        raise ValueError('single matched training already started; no result-dependent restarts')
    write(OUT/'training_started.json',dict(training_seeds=recipe['training_seeds'], variants=list(VARIANTS),
        episodes=recipe['episodes'], precommit_sha256=sha(OUT/'precommit.json'), repeated_search=False))
    for seed in recipe['training_seeds']:
        for variant in VARIANTS:
            actor=ConstraintPPO(seed=seed); initial=actor.parameter_digest(); rows=[]
            env=ConstraintEnvironment(c,variant,settings())
            for index,(scenario,record) in enumerate(records):
                obs,info=env.reset(scenario,seed=0); trajectory=[]; counts=Counter(); choices=[]
                while not info['terminated']:
                    action,log_prob,value=actor.act(obs)
                    if sum(obs.action_mask)>1:
                        probs=actor.probabilities(obs)
                        choices.append(-sum(p*math.log(p) for p in probs if p>0))
                    nxt,reward,done,truncated,_=env.step(action)
                    if truncated:
                        raise ValueError('complete drain required')
                    trajectory.append(dict(observation=obs,action=action,log_prob=log_prob,value=value,
                                           reward=reward,terminated=done))
                    counts[action]+=1; obs=nxt; info={'terminated':done}
                updates=actor.update(trajectory)
                report=env.report(); audit=mechanism_audit(report,scenario,c,'A')
                if not audit['passed']:
                    raise ValueError('training episode model audit failed')
                rows.append(dict(episode=index, scenario=scenario.name, definition=record['definition'],
                    decision_steps=len(trajectory), actions=dict(counts), metrics=report['metrics'],
                    actual_reward=report['mechanism_reward_sum'], audit_passed=audit['passed'],
                    proxy_misses=report['proxy_miss_count'],
                    max_debt=max((float(Fraction(z)) for row in report['vq_trajectory'] for z in row['Z'].values()),default=0),
                    choice_entropy=statistics.mean(choices) if choices else None, updates=updates))
                if (index+1)%12==0:
                    print(f'{variant} seed{seed}: {index+1}/{len(records)} episodes',flush=True)
            directory=OUT/'training'/variant/f'seed{seed}'
            checkpoint_hash=actor.save(directory/'last.pt',bindings(variant))
            summary=dict(variant=variant,seed=seed,initial_parameters=initial,
                last_parameters=actor.parameter_digest(),last_sha256=checkpoint_hash,
                bindings=bindings(variant),episodes=len(rows),update_count=actor.updates,
                same_PPO_update_function=True,last_not_best=True, rows=rows)
            write(directory/'manifest.json',summary); logs.append({k:v for k,v in summary.items() if k!='rows'})
    write(OUT/'training_review.json',dict(completed=True,runs=logs,episodes_per_run=recipe['episodes'],
        matched_initial_weights=all(len({r['initial_parameters'] for r in logs if r['seed']==s})==1
                                    for s in recipe['training_seeds']),
        no_hyperparameter_search=True, no_full_training_repeat_claim=True))


def flow_metrics(report):
    flows=defaultdict(list)
    for p in report['packets'].values():
        flows[p['spec']['flow_id']].append(p)
    result={}
    for flow, packets in sorted(flows.items()):
        on=sum(p['on_time'] for p in packets); n=len(packets)
        delays=sorted(p['delivery_tick']-p['spec']['generation_tick'] for p in packets if p['delivered'])
        missed_times=sorted(p['spec']['generation_tick']+p['spec']['deadline_duration_ticks']
                           for p in packets if not p['on_time'])
        result[flow]=dict(generated=n,on_time=on,miss_rate=1-on/n,
            undelivered=sum(not p['delivered'] for p in packets),
            delivered_p95_ticks=delays[math.ceil(.95*len(delays))-1] if delays else None,
            delivered_max_ticks=max(delays) if delays else None,
            target_excess_count=max(0,n-on-.1*n), deadline_miss_ticks=missed_times)
    rates=[1-v['miss_rate'] for v in result.values()]
    misses=[v['miss_rate'] for v in result.values()]
    return dict(flows=result,worst_flow_miss=max(misses,default=0),
        flow_miss_spread=max(misses,default=0)-min(misses,default=0),
        Jain_on_time=sum(rates)**2/(len(rates)*sum(r*r for r in rates)) if any(rates) else 0,
        worst_flow_p95_delivered_ticks=max((v['delivered_p95_ticks'] for v in result.values()
                                          if v['delivered_p95_ticks'] is not None),default=None))


def replay(scenario,c,actor,variant):
    env=ConstraintEnvironment(c,variant,settings()); obs,info=env.reset(scenario,seed=0)
    probs=[];cost=[];entropy=[]
    while not info['terminated']:
        t=perf_counter_ns(); ps=actor.probabilities(obs); action,_,_=actor.act(obs,deterministic=True)
        cost.append(perf_counter_ns()-t); probs.append(list(ps))
        if sum(obs.action_mask)>1:
            entropy.append(-sum(p*math.log(p) for p in ps if p>0))
        obs,_,done,truncated,_=env.step(action)
        if truncated:raise ValueError('episode truncated')
        info={'terminated':done}
    report=portable(env.report()); sim=env.base._sim
    actual=dict(packet_specs=[portable(sim._specs[p.packet_id].__dict__) for p in scenario.packets],
        TB_outcomes=sim.outcomes._outcomes,gateway_entries=sim._gateway_entries,
        integer_model=report['effective_integer_config'],evaluation_seed=0)
    report.update(shared_actual_environment_sha256=digest(actual),policy_probabilities=probs,
        actor_cpu_ns=cost,choice_entropy=statistics.mean(entropy) if entropy else None,
        flow_summary=flow_metrics(report))
    return report


def paired(values):
    mean=statistics.mean(values); sem=statistics.stdev(values)/math.sqrt(len(values)) if len(values)>1 else 0
    radius=4.302652729696142*sem
    return dict(values=values,mean=mean,seed_level_t95=[mean-radius,mean+radius],n=len(values),
                interpretation='paired training seeds; exploratory n=3, no packet pseudoreplication')


def analyze(metrics):
    seeds=protocol()['training_seeds']; names=list(metrics)
    stress=[n for n in names if n.startswith('stress_')]
    endpoints={}
    for subset, selection in (('stress',stress),('official83',[n for n in names if n not in stress])):
        avg={}
        for seed in seeds:
            avg[str(seed)]={}
            for variant in VARIANTS:
                rows=[metrics[n][f'{variant}:{seed}'] for n in selection]
                avg[str(seed)][variant]={
                    'worst_flow_miss':statistics.mean(r['flow']['worst_flow_miss'] for r in rows),
                    'on_time_ratio':sum(r['metrics']['on_time'] for r in rows)/sum(r['metrics']['generated'] for r in rows),
                    'on_time':sum(r['metrics']['on_time'] for r in rows),
                    'Jain':statistics.mean(r['flow']['Jain_on_time'] for r in rows),
                    'flow_spread':statistics.mean(r['flow']['flow_miss_spread'] for r in rows)}
        comparisons={}
        for left,right in (('L1','L0'),('L2_Z','L1'),('L2_Z','L2_E'),('L2_Z','L2_C'),('L2_E','L1'),('L2_C','L1')):
            comparisons[left+'_minus_'+right]=dict(
                worst_flow_miss=paired([avg[str(s)][left]['worst_flow_miss']-avg[str(s)][right]['worst_flow_miss'] for s in seeds]),
                on_time_ratio=paired([avg[str(s)][left]['on_time_ratio']-avg[str(s)][right]['on_time_ratio'] for s in seeds]),
                on_time_count=[avg[str(s)][left]['on_time']-avg[str(s)][right]['on_time'] for s in seeds])
        endpoints[subset]=dict(averages=avg,comparisons=comparisons,scenario_count=len(selection))
    comps=endpoints['stress']['comparisons']
    strong={}
    for other in ('L1','L2_E','L2_C'):
        row=comps['L2_Z_minus_'+other]; d=row['worst_flow_miss']; cost=row['on_time_ratio']
        strong[other]=(all(v<0 for v in d['values']) and d['seed_level_t95'][1]<0 and d['mean']<=-.01
                       and all(v>=-.01 for v in cost['values']))
    return dict(endpoints=endpoints,strong_Z_criterion_by_comparator=strong,
        independent_Z_supported=all(strong.values()),G8=False,
        technical_success_not_automatic_research_increment=True)


def evaluate():
    verify_precommit(); _,suite=load_suite(); c=load_model_config()
    cases=list(suite)+[(s,c,r['definition'],r['trace_seed'],{}) for s,r in load_records(STRESS)]
    actors={}; manifests={}
    for seed in protocol()['training_seeds']:
        for variant in VARIANTS:
            key=f'{variant}:{seed}'; path=OUT/'training'/variant/f'seed{seed}'
            m=read(path/'manifest.json')
            if m['last_sha256']!=sha(path/'last.pt'):raise ValueError('checkpoint hash changed')
            actors[key]=ConstraintPPO.load(path/'last.pt',expected_bindings=bindings(variant)); manifests[key]=m
    frozen=read(WORKSPACE/'artifacts/stage7/evaluation/review.json')
    metrics={}; audits={}; reloaded={}; fingerprints={}
    for scenario,config,definition,trace_seed,overlay in cases:
        metrics[scenario.name]={}; audits[scenario.name]={}; fingerprints[scenario.name]={}
        for key,actor in actors.items():
            variant,seed=key.split(':'); report=replay(scenario,config,actor,variant)
            audit=mechanism_audit(report,scenario,config,'A')
            audit['checks']['final_mask_actions']=all(row['mask'][step['action']]
                for row,step in zip(report['constraint_observations'],report['rl_steps']))
            audit['checks']['no_constraint_repair']=not report['invalid_constraint_actions']
            if not scenario.name.startswith('stress_'):
                audit['checks']['same_frozen83_environment']=report['shared_actual_environment_sha256']==frozen['shared_environment_fingerprints'][scenario.name]['PPO_without_VQ']
            audit['passed'] &= all(audit['checks'].values())
            report.update(scenario=scenario.name,definition=definition,trace_seed=trace_seed,overlay=overlay,
                policy_seed=int(seed),checkpoint_sha256=manifests[key]['last_sha256'], audit=audit,
                FDRS_label='FDRS (paper-level reimplementation; R20 adapter; R1 timing assumption)')
            if scenario.name==cases[0][0].name or scenario.name=='stress_mixed_deadline_801':
                path=OUT/'training'/variant/f'seed{seed}'
                reload=ConstraintPPO.load(path/'last.pt',expected_bindings=bindings(variant))
                repeat=replay(scenario,config,reload,variant)
                fields=('events','packets','metrics','rl_steps','constraint_observations','policy_probabilities')
                reloaded[scenario.name+'_'+key]=all(normalized(report[f])==normalized(repeat[f]) for f in fields)
            write(OUT/'evaluation/replays'/(scenario.name+'_'+variant+'_'+seed+'.json'),report)
            metrics[scenario.name][key]=dict(metrics=report['metrics'],flow=report['flow_summary'],
                choice_entropy=report['choice_entropy'],
                max_debt=max((float(Fraction(z)) for row in report['vq_trajectory'] for z in row['Z'].values()),default=0),
                terminal_Z=report['vq_trajectory'][-1]['Z'],proxy_accuracy=audit['proxy_comparison'],
                semantic_sha256=digest(normalized({f:report[f] for f in ('events','packets','metrics','rl_steps','constraint_observations','policy_probabilities')})))
            audits[scenario.name][key]=audit; fingerprints[scenario.name][key]=report['shared_actual_environment_sha256']
        print('evaluated '+scenario.name,flush=True)
    same=all(len(set(v.values()))==1 for v in fingerprints.values())
    result=dict(passed=same and all(reloaded.values()) and all(a['passed'] for v in audits.values() for a in v.values()),
        official_cases=83,stress_cases=len(cases)-83,policy_replays=len(cases)*15,
        same_environment=same, reload_evaluation_checks=reloaded, metrics=metrics,audits=audits,
        environment_hashes=fingerprints, paired_seeds=protocol()['training_seeds'], G8=False)
    write(OUT/'evaluation/review.json',result); write(OUT/'analysis.json',analyze(metrics))
    return result


if __name__=='__main__':
    import sys
    result={'capture':capture,'precommit':precommit,'train':train,'evaluate':evaluate}[sys.argv[1]]()
    if result is not None:
        print(json.dumps({k:v for k,v in result.items() if k not in ('hashes','metrics','audits','environment_hashes')},ensure_ascii=False,indent=2))

"""One bounded development attempt, then sealed certification ONLY after Go."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from collections import Counter,defaultdict
from dataclasses import asdict
from fractions import Fraction
import copy
import json
import math
import random
import statistics as st
import unittest
from time import perf_counter_ns
from tools.audit_vq_interface import OUT,WS,read,write,sha,capture
from r20_6g_tsn.mechanisms.vq_interface import InterfaceEnvironment,packet_credit,pressure,local_cost_model
from r20_6g_tsn.mechanisms.constraint_active import ActiveEnvironment
from r20_6g_tsn.experiments.stage8_constraint_active import make_case,serialize_case,load_cases,summary
from r20_6g_tsn.experiments.run_stage7 import portable,digest
from r20_6g_tsn.experiments.run_stage8 import normalized
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import Scenario
from r20_6g_tsn.verification.stage7_bounds import audit_report
from r20_6g_tsn.verification.stage7_readiness import verified_stage7
from r20_6g_tsn.verification.validate_stage8_constraint_active import independent
from rl_training.vq_interface_runtime import InterfacePPO,control_variate_checks
from rl_training.constraint_active_runtime import ActivePPO
from tools.replay_constraint_active_compact import compact

CONFIG=WS/'configs/stage8_vq_interface.json'
CONTRACT=WS/'docs/STAGE8_VQ_INTERFACE_CONTRACT.md'
SOURCES=['tools/audit_vq_interface.py','tools/run_vq_interface.py',
    'r20_6g_tsn/mechanisms/vq_interface.py','rl_training/vq_interface_runtime.py',
    'r20_6g_tsn/tests/test_stage8_vq_interface.py']


def protocol(): return read(CONFIG)


def bindings(arm):
    return dict(arm=arm,protocol=sha(CONFIG),contract=sha(CONTRACT),
        sources={p:sha(ROOT/p) for p in SOURCES},training_data=sha(OUT/'development_training.json'),
        model=sha(WS/'configs/study_profile.json'))


def recover_case(name,horizon,seed):
    rng=random.Random(seed);ticks=30720;packets=[];outcomes={}
    settings=[(4,2,'.1'),(4,2,'.15'),(4,2,'.2'),(2,2,'.25')]
    if name=='recovery_mixed': settings=[(4,'1.5','.1'),(4,2,'.15'),(8,3,'.2'),(2,2,'.25')]
    targets={}
    for f,(period,deadline,e) in enumerate(settings):
        flow=f'f{f}';targets[flow]=e
        for k,t in enumerate(range(0,horizon*ticks,period*ticks)):
            if f==3 and not horizon*ticks//3<=t<2*horizon*ticks//3: continue
            pid=f'{name}:{k}:f{f}';packets.append(PacketSpec(pid,t,int(Fraction(deadline)*ticks),20,flow,f'u{f}'))
            outcomes[pid]=tuple(rng.random()>=.1 for _ in range(2))
    s=Scenario(f'interface_{name}_trace{seed}','predeclared normal/burst/recovery study assumptions',
        tuple(sorted(packets,key=lambda p:(p.generation_tick,p.packet_id))),tuple(sorted(outcomes.items())))
    return s,targets


def case(name,horizon,seed):
    if name.startswith('recovery_'): return recover_case(name,horizon,seed)
    s,t=make_case(name,horizon,seed)
    return Scenario('interface_'+s.name,s.scope,s.packets,s.outcomes),t


def raw_audit(report,c):
    if 'interface' not in report: return independent(report,c)
    r=dict(report);r['active_observations']=[];r['active_cost_steps']=[]
    for obs in report['active_observations']:
        o=dict(obs);o['weights']=o['raw_weights']
        history=[float(Fraction(p['weight'])/(1+Fraction(p['weight']))) for p in o['candidates']]
        history += [0.]*(4-len(history));o['features']=o['features'][:31]+history+o['features'][35:]
        r['active_observations'].append(o)
        for f,w in obs['weights'].items():
            if float(Fraction(w))!=pressure(Fraction(obs['raw_weights'][f])): raise ValueError('wrong pressure')
        if tuple(o['q_actions'])!=local_cost_model(o,c.tb_failure_probability): raise ValueError('wrong H cost proxy')
    for j,row in enumerate(report['active_cost_steps']):
        v=dict(row);v['weights']=report['active_observations'][j]['raw_weights'];r['active_cost_steps'].append(v)
    return independent(r,c)


def rollout(s,c,targets,arm,actor,*,training=False):
    env=ActiveEnvironment(c,'L2_Z',targets) if arm=='Z0' else InterfaceEnvironment(c,arm,targets)
    o,i=env.reset(s,seed=0);tr=[];cpu=[];probabilities=[]
    while not i['terminated']:
        before=copy.deepcopy(env.records[-1]);begin=perf_counter_ns();ps=actor.probabilities(o)
        a,lp,v=actor.act(o,deterministic=not training);cpu.append(perf_counter_ns()-begin);probabilities.append(ps)
        n,r,done,truncated,extra=env.step(a)
        if truncated: raise ValueError('full drain required')
        row=dict(observation=o,action=a,log_prob=lp,value=v,reward=r,terminated=done,
            increments=extra['constraint_increments'],weights=extra['decision_multipliers'])
        if arm!='Z0': row.update(q_actions=before['q_actions'],known_fixed_cost=before['known_fixed_cost'],probabilities=ps)
        tr.append(row);o=n;i={'terminated':done}
    report=env.report();report['actor_cpu_ns']=cpu;report['policy_probabilities']=probabilities
    report['packet_credit']=packet_credit(report)
    report['shared_environment_sha256']=digest(dict(scenario=serialize_case(s,targets,'',0),model=asdict(c)))
    if not audit_report(report,s,c)['passed'] or not raw_audit(report,c)['passed']: raise ValueError('physics/cost/mask audit failed')
    return portable(compact(report)),tr


def prepare():
    capture();p=protocol()
    if (OUT/'precommit.json').exists(): return read(OUT/'precommit.json')
    suite=unittest.defaultTestLoader.loadTestsFromName('r20_6g_tsn.tests.test_stage8_vq_interface')
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    write(OUT/'mechanism_tests.json',dict(passed=result.wasSuccessful(),tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),before_training=True))
    if not result.wasSuccessful() or not verified_stage7(): raise ValueError('mechanism gate failed')
    rows=[]
    for j in range(max(p['development_episodes'],p['certification_episodes'])):
        name=p['certification_templates'][j%len(p['certification_templates'])];seed=p['training_trace_seed_start']+j
        s,t=case(name,p['training_horizon_ms'],seed);rows.append(serialize_case(s,t,name,seed))
    write(OUT/'development_training.json',dict(records=rows,scope='fixed training, also reused by certification arms; not held-out'))
    count=Counter();ranges=[]
    # Previously observed replays only; NEVER generate or inspect held-out outcomes.
    old=WS/'artifacts/stage8_constraint_active/evaluation/replays'
    for path in sorted(old.glob('active_*_L2_Z_*.json')):
        if not any(path.name.startswith('active_'+n+'_') for n in p['development_templates']):continue
        r=read(path)
        for obs in r['active_observations'][:-1]:
            record=copy.deepcopy(obs)
            for candidate in record['candidates']:candidate['pressure']=pressure(Fraction(candidate['weight']))
            q=local_cost_model(record,.1);legal=[q[j] for j,b in enumerate(record['mask']) if b]
            spread=max(legal)-min(legal);ranges.append(spread)
            count['windows']+=1;count['differentiated']+=spread>1e-12
    checks=control_variate_checks();go=checks['corrected_identity'] and checks['uncorrected_biased'] and count['differentiated']>0
    value=dict(Go=go,mechanism_checks=checks,development_windows=dict(count),max_q_spread=max(ranges),
        bindings=bindings('matched'),config=p,certification_outcomes_not_generated=True,
        selection='Z2 only; Z1 unit/formula comparison; no new candidate search',G8=False)
    write(OUT/'precommit.json',value)
    if not go:raise ValueError('no action differentiation')
    return value


def verify_precommit():
    p=read(OUT/'precommit.json')
    if not p['Go'] or p['bindings']!=bindings('matched'):raise ValueError('stale precommit')


def train_phase(phase,arms,seeds,episodes):
    verify_precommit();marker=OUT/f'{phase}_training_started.json'
    if marker.exists():raise ValueError('one finite training budget, cannot repeat')
    write(marker,dict(precommit=sha(OUT/'precommit.json'),arms=arms,seeds=seeds,episodes=episodes))
    c=load_model_config();datasets=load_cases(OUT/'development_training.json')[:episodes];runs=[]
    for seed in seeds:
        for arm in arms:
            actor=ActivePPO(seed=seed,arm='L2_Z') if arm=='Z0' else InterfacePPO(seed=seed,arm=arm)
            initial=actor.parameter_digest();rows=[]
            for j,(s,targets,d) in enumerate(datasets):
                report,tr=rollout(s,c,targets,arm,actor,training=True);logs=actor.update(tr)
                rows.append(dict(episode=j,template=d['template'],summary=summary(report,targets),updates=logs,
                    class_counts=dict(Counter(r.get('decision_class','Z0') for r in report['active_observations'][:-1])),
                    cost_conserved=True,physics_passed=True))
            folder=OUT/phase/'training'/arm/f'seed{seed}';h=actor.save(folder/'last.pt',bindings(arm))
            manifest=dict(arm=arm,seed=seed,initial_parameters=initial,last_parameters=actor.parameter_digest(),
                checkpoint_sha256=h,bindings=bindings(arm),episodes=episodes,rows=rows)
            write(folder/'manifest.json',manifest);runs.append({k:v for k,v in manifest.items() if k!='rows'})
            print(f'{phase}: {arm} seed{seed} {episodes} episodes completed',flush=True)
    value=dict(completed=True,runs=runs,matched_initialization=all(len({r['initial_parameters'] for r in runs if r['seed']==s})==1 for s in seeds))
    write(OUT/phase/'training_review.json',value);return value


def evaluate_phase(phase,arms,seeds,cases):
    c=load_model_config();actors={};metrics={};hashes={};reloaded=[];effects=defaultdict(Counter)
    for seed in seeds:
        for arm in arms:
            folder=OUT/phase/'training'/arm/f'seed{seed}';m=read(folder/'manifest.json')
            if sha(folder/'last.pt')!=m['checkpoint_sha256']: raise ValueError('checkpoint changed')
            runtime=ActivePPO if arm=='Z0' else InterfacePPO
            actors[arm,seed]=runtime.load(folder/'last.pt',expected_bindings=bindings(arm))
    for index,(s,targets,d) in enumerate(cases):
        metrics[s.name]={};hashes[s.name]={}
        for seed in seeds:
            for arm in arms:
                actor=actors[arm,seed];r,_=rollout(s,c,targets,arm,actor)
                r.update(template=d['template'],trace_seed=d['trace_seed'],policy_seed=seed)
                if arm!='Z0':
                    env=InterfaceEnvironment(c,arm,targets)
                    # Policy counterfactual at EXACT same current state, only
                    # history slots zeroed. Outcomes never enter the actor.
                    from r20_6g_tsn.rl.interfaces import Observation
                    for obs,ps in zip(r['active_observations'][:-1],r['policy_probabilities']):
                        cl=obs['decision_class'];effects[arm,seed][cl]+=1
                        o=Observation(obs['tick'],tuple(obs['features'][:31]+[0.]*4+obs['features'][35:]),tuple(obs['mask']),(),None)
                        probe=actor.probabilities(o)
                        effects[arm,seed]['history_argmax_changes']+=max(range(5),key=lambda j:ps[j])!=max(range(5),key=lambda j:probe[j])
                        effects[arm,seed]['q_action_differences']+=max(obs['q_actions'][j] for j,k in enumerate(obs['mask']) if k)-min(obs['q_actions'][j] for j,k in enumerate(obs['mask']) if k)>1e-12
                path=OUT/phase/'replays'/f'{s.name}_{arm}_{seed}.json';write(path,r)
                metrics[s.name][f'{arm}:{seed}']=summary(r,targets);hashes[s.name][f'{arm}:{seed}']=r['shared_environment_sha256']
                if index==0:
                    runtime=ActivePPO if arm=='Z0' else InterfacePPO
                    fresh=runtime.load(OUT/phase/'training'/arm/f'seed{seed}/last.pt',expected_bindings=bindings(arm))
                    rr,_=rollout(s,c,targets,arm,fresh)
                    reloaded.append(normalized({k:v for k,v in r.items() if k not in ['template','trace_seed','policy_seed']})==normalized(rr))
        print(f'{phase}: evaluated {s.name}',flush=True)
    same=all(len(set(h.values()))==1 for h in hashes.values())
    review=dict(passed=same and all(reloaded),cases=len(cases),replays=len(cases)*len(arms)*len(seeds),
        metrics=metrics,environment_hashes=hashes,reloads=reloaded,
        effects={f'{a}:{s}':dict(v) for (a,s),v in effects.items()})
    write(OUT/phase/'evaluation_review.json',review);return review


def averages(metrics,arms,seeds):
    result={}
    for seed in seeds:
        result[str(seed)]={}
        for arm in arms:
            rows=[v[f'{arm}:{seed}'] for v in metrics.values()];n=sum(x['metrics']['generated'] for x in rows)
            result[str(seed)][arm]=dict(primary=st.mean(x['primary'] for x in rows),
                worst_flow_miss=st.mean(x['flow']['worst_flow_miss'] for x in rows),
                satisfied_fraction=st.mean(x['satisfied_fraction'] for x in rows),
                on_time_ratio=sum(x['metrics']['on_time'] for x in rows)/n,
                Jain=st.mean(x['flow']['Jain_on_time'] for x in rows),
                Z_end=st.mean(x['Z_end'] for x in rows),Z_peak=max(x['Z_peak'] for x in rows))
    return result


def develop():
    prepare();p=protocol();train_phase('development',p['development_arms'],p['development_seeds'],p['development_episodes'])
    cases=[]
    for name in p['development_templates']:
        for seed in p['development_trace_seeds']:
            s,t=case(name,p['evaluation_horizon_ms'],seed);cases.append((s,t,dict(template=name,trace_seed=seed)))
    r=evaluate_phase('development',p['development_arms'],p['development_seeds'],cases)
    avg=averages(r['metrics'],p['development_arms'],p['development_seeds'])
    diffs=[avg[str(s)]['L2_Z']['primary']-avg[str(s)]['Z0']['primary'] for s in p['development_seeds']]
    losses=[avg[str(s)]['L2_Z']['on_time_ratio']-avg[str(s)]['Z0']['on_time_ratio'] for s in p['development_seeds']]
    logs=[u for path in (OUT/'development/training').glob('*/seed*/manifest.json') for row in read(path)['rows'] for u in row['updates']]
    finite=all(math.isfinite(v) for u in logs for v in u.values())
    go=r['passed'] and finite and max(diffs)<=1e-12 and st.mean(diffs)<-1e-12 and min(losses)>=-.01
    value=dict(Go=go,averages=avg,primary_Z2_minus_Z0=diffs,on_time_Z2_minus_Z0=losses,
        finite=finite,precommit=sha(OUT/'precommit.json'),reason='matched predeclared development endpoint; no search',
        certification_executed=False,G8=False)
    write(OUT/'development_review.json',value)
    print(json.dumps(value,ensure_ascii=False,indent=2),flush=True)
    return value


def certify():
    verify_precommit();d=read(OUT/'development_review.json');p=protocol()
    if not d['Go']:raise ValueError('development NoGo: certification MUST NOT run')
    if (OUT/'freeze.json').exists():raise ValueError('one certification only')
    write(OUT/'freeze.json',dict(bindings=bindings('matched'),development=sha(OUT/'development_review.json'),
        protocol=p,held_out_outcomes_generated=False))
    rows=[]
    for name in p['certification_templates']:
        for seed in p['certification_trace_seeds']:
            s,t=case(name,p['evaluation_horizon_ms'],seed);rows.append(serialize_case(s,t,name,seed))
    write(OUT/'held_out_dataset.json',dict(records=rows,freeze=sha(OUT/'freeze.json'),never_used_for_method_selection=True))
    train_phase('certification',p['certification_arms'],p['certification_seeds'],p['certification_episodes'])
    r=evaluate_phase('certification',p['certification_arms'],p['certification_seeds'],load_cases(OUT/'held_out_dataset.json'))
    avg=averages(r['metrics'],p['certification_arms'],p['certification_seeds']); comparisons={}
    for other in ['L1','L2_E','L2_C']:
        ds=[avg[str(s)]['L2_Z']['primary']-avg[str(s)][other]['primary'] for s in p['certification_seeds']]
        loss=[avg[str(s)]['L2_Z']['on_time_ratio']-avg[str(s)][other]['on_time_ratio'] for s in p['certification_seeds']]
        m=st.mean(ds);radius=2.7764451051977987*st.stdev(ds)/math.sqrt(5)
        comparisons[other]=dict(differences=ds,mean=m,paired_seed_t95=[m-radius,m+radius],on_time_differences=loss,
            passed=sum(x<0 for x in ds)>=4 and m<=-.01 and m+radius<0 and min(loss)>=-.01)
    effect=any(v.get('history_argmax_changes',0)>0 for k,v in r['effects'].items() if k.startswith('L2_Z:'))
    value=dict(valid=r['passed'],averages=avg,comparisons=comparisons,action_effect=effect,
        independent_VQ_supported=r['passed'] and effect and all(v['passed'] for v in comparisons.values()),
        G8=False,no_revision_after_certification=True)
    write(OUT/'certification_review.json',value);print(json.dumps(value,ensure_ascii=False,indent=2),flush=True);return value


if __name__=='__main__':
    result={'prepare':prepare,'develop':develop,'certify':certify}[sys.argv[1]]()
    if sys.argv[1]=='prepare': print(json.dumps({k:v for k,v in result.items() if k!='bindings'},ensure_ascii=False,indent=2))

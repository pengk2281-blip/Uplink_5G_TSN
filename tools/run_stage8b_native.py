"""One new architecture, one finite development budget. No-Go seals certification."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from collections import Counter,defaultdict
from dataclasses import asdict,replace
from fractions import Fraction
import copy
import json
import math
import statistics as st
from time import perf_counter_ns
import unittest
from tools.stage8b_common import WS,OUT,read,write,sha,capture
from tools.run_vq_interface import bindings as old_bindings,rollout as old_rollout,case,averages
from tools.replay_constraint_active_compact import compact
from r20_6g_tsn.mechanisms.vq_native import NativeEnvironment,with_signals,multiplier
from r20_6g_tsn.experiments.stage8_constraint_active import load_cases,serialize_case,summary
from r20_6g_tsn.experiments.run_stage7 import portable,digest
from r20_6g_tsn.experiments.run_stage8 import normalized
from r20_6g_tsn.model.config import load_model_config
from r20_6g_tsn.model.traffic import PacketSpec
from r20_6g_tsn.scenarios.scenario_trace import Scenario
from r20_6g_tsn.verification.stage7_bounds import audit_report
from r20_6g_tsn.verification.stage7_readiness import verified_stage7
from r20_6g_tsn.verification.validate_stage8_constraint_active import independent
from rl_training.vq_native_runtime import NativeRL
from rl_training.vq_interface_runtime import InterfacePPO
from rl_training.constraint_active_runtime import ActivePPO

CONFIG=WS/'configs/stage8b_vq_native.json'
CONTRACT=WS/'docs/STAGE8B_VQ_NATIVE_CONTRACT.md'
RATIONALE=WS/'docs/VQ_NATIVE_RL_DESIGN_RATIONALE.md'
SOURCES=['tools/run_stage8b_native.py','tools/stage8b_common.py',
    'r20_6g_tsn/mechanisms/vq_native.py','rl_training/vq_native_runtime.py',
    'r20_6g_tsn/tests/test_stage8b_native.py']
OLD=WS/'artifacts/stage8_vq_interface'


def protocol():return read(CONFIG)


def bindings():
    return dict(protocol=sha(CONFIG),contract=sha(CONTRACT),rationale=sha(RATIONALE),
        sources={s:sha(ROOT/s) for s in SOURCES},training_data=sha(ROOT/protocol()['training_dataset']),
        physics=sha(WS/'configs/study_profile.json'))


def protected():
    entry=capture();bad=[p for p,h in entry['hashes'].items() if sha(ROOT/p)!=h]
    if bad:raise ValueError('historical protection failed '+repr(bad[:5]))
    return len(entry['hashes'])


def counterfactuals():
    c=load_model_config();targets={'f0':'.1','f1':'.2'}
    def obs(deadline=61440):
        ps=(PacketSpec('p0',0,deadline,20,'f0','u0'),PacketSpec('p1',0,61440,20,'f1','u1'))
        s=Scenario('structure_probe','algebraic current-state probe',ps,tuple((p.packet_id,(True,True)) for p in ps))
        return NativeEnvironment(c,'L2_Z',targets).reset(s)[0]
    actor=NativeRL(seed=7);o=obs();base=actor.probabilities(o);rows=[]
    def add(name,before,after,condition,scope='fixed-state architectural response, not performance'):
        rows.append(dict(case=name,before=before,after=after,passed=bool(condition),scope=scope))
    high=actor.probabilities(with_signals(o,(5,0,0,0)))
    add('both_reachable_different_Z',base,high,high[1]>base[1])
    impossible=replace(o,repayability=(0.,)+o.repayability[1:])
    a=actor.probabilities(impossible);b=actor.probabilities(with_signals(impossible,(100,0,0,0)))
    add('high_Z_unrepayable',a,b,a==b)
    critical=obs(30720);p=actor.probabilities(with_signals(critical,(0,100,0,0)))
    add('low_Z_last_retry',actor.probabilities(critical),p,p[1]==1 and p[2]==0)
    q=actor.probabilities(with_signals(critical,(0,1e6,0,0)))
    add('high_Z_conflicts_H',p,q,q[1]==1)
    swapped=actor.probabilities(with_signals(o,(0,5,0,0)))
    add('same_H_different_Z',high,swapped,high[1]>swapped[1] and swapped[2]>high[2])
    samez=actor.probabilities(with_signals(critical,(5,0,0,0)))
    add('same_Z_different_H',high,samez,samez[1]==1 and high[1]<1)
    e=actor.probabilities(with_signals(o,(0,.8,0,0)))
    add('EWMA_Z_rank_difference',high,e,high[1]>e[1] and e[2]>base[2])
    z=Fraction(0)
    for g in [Fraction(9,10)]*3+[Fraction(-1,10)]:z=max(0,z+g)
    recovery=actor.probabilities(with_signals(o,(float(z),0,0,0)))
    add('overload_then_recovery_debt_retained',base,recovery,z==Fraction(26,10) and recovery[1]>base[1],
        'toy unchanged debt recurrence; full recovery experiment separately reported')
    return dict(passed=all(r['passed'] for r in rows),cases=rows,seed=7,before_training=True,
        architecture_monotonicity_only=True,optimality_proved=False)


def prepare():
    protected()
    if (OUT/'precommit.json').exists():
        p=read(OUT/'precommit.json')
        if p['bindings']!=bindings():raise ValueError('stale precommit')
        return p
    suite=unittest.defaultTestLoader.loadTestsFromName('r20_6g_tsn.tests.test_stage8b_native')
    r=unittest.TextTestRunner(verbosity=1).run(suite)
    write(OUT/'mechanism_tests.json',dict(passed=r.wasSuccessful(),tests=r.testsRun,failures=len(r.failures),errors=len(r.errors),before_training=True))
    cf=counterfactuals();write(OUT/'counterfactuals.json',cf)
    controls={}
    for seed in protocol()['training_seeds']:
        for arm in ['L1','Z0']:
            folder=OLD/'development/training'/arm/f'seed{seed}';m=read(folder/'manifest.json')
            if m['episodes']!=6 or m['bindings']!=old_bindings(arm) or sha(folder/'last.pt')!=m['checkpoint_sha256']:
                raise ValueError('old matched control changed')
            controls[f'{arm}:{seed}']=dict(checkpoint=str((folder/'last.pt').relative_to(ROOT).as_posix()),
                checkpoint_sha256=m['checkpoint_sha256'],episodes=m['episodes'],bindings=m['bindings'])
    go=r.wasSuccessful() and cf['passed'] and verified_stage7()
    p=dict(Go=go,bindings=bindings(),config=protocol(),controls=controls,
        old_routes_frozen=True,protected_files=protected(),held_out_outcomes_not_generated=True,
        development_first_and_only_new_architecture=True,G8=False)
    write(OUT/'precommit.json',p)
    if not go:raise ValueError('no-training mechanism gate failed')
    return p


def verify_precommit():
    p=read(OUT/'precommit.json')
    if not p['Go'] or p['bindings']!=bindings():raise ValueError('invalid/stale mechanism precommit')
    protected();return p


def native_audit(report,c):
    # Existing independent validator retains raw39 state, all g, exact H/reward.
    independent(report,c)
    for o in report['active_observations']:
        n=o['native']
        for j,r in enumerate(o['candidates']):
            x=n['candidate_features'][j]
            expected=o['features'][:7]+o['features'][7+6*j:13+6*j]+[r['H_now']/2,r['H_skip']/2,
                (r['deadline_tick']-r['current_success_delivery_tick'])/c.deadline_ticks,float(Fraction(r['epsilon']))]
            if list(x)!=expected or n['raw_signals'][j]!=float(Fraction(r['weight'])):raise ValueError('wrong native actor state')
            legal=o['mask'][j+1] and r['ready_tick']<=o['tick'] and r['attempt_count']<c.max_attempts and r['pdu_bits']<=c.windows[0].budget_bits
            feasible=r['current_success_delivery_tick']<=r['deadline_tick'] and o['tick'] in r['nominal_slots']
            rho=float(1-c.tb_failure_probability) if legal and feasible else 0.
            if rho!=n['repayability'][j]:raise ValueError('noncausal/incorrect repayability')
    return True


def rollout(s,c,targets,actor,training=False):
    env=NativeEnvironment(c,'L2_Z',targets);o,i=env.reset(s,seed=0)
    tr=[];cpu=[];prob=[];components=[];effect=Counter()
    while not i['terminated']:
        begin=perf_counter_ns();ps=actor.probabilities(o);a,lp,v,aux=actor.act(o,deterministic=not training)
        cpu.append(perf_counter_ns()-begin);prob.append(ps)
        if not training:
            zero=actor.probabilities(with_signals(o,(0,0,0,0)));legal=sum(o.action_mask)
            candidates=sum(o.action_mask[1:]);critical=any(r['tier']<2 for r in env.records[-1]['candidates'])
            category='empty' if candidates==0 else 'single' if legal==1 else 'critical_multi' if critical else 'feasible_multi'
            effect[category]+=1
            changed=max(range(5),key=lambda j:ps[j])!=max(range(5),key=lambda j:zero[j])
            effect['debt_argmax_changes']+=changed
            if changed:
                selected=a-1
                valid=legal>1 and selected>=0 and o.repayability[selected]>0 and o.raw_signals[selected]>0
                if not valid:raise ValueError('debt changed preference outside repayable legal candidate')
                effect['repayable_changed']+=1
            spread=len({o.raw_signals[j] for j in range(4) if o.action_mask[j+1]})>1
            effect['debt_different_multi']+=legal>1 and spread
            for j in range(4):
                if not o.action_mask[j+1] or o.repayability[j]<=0 or legal<=1:continue
                f=o.candidate_flows[j];signal=list(o.raw_signals)
                for k in range(4):
                    if o.candidate_flows[k]==f:signal[k]+=1
                higher=actor.probabilities(with_signals(o,signal))
                current=sum(ps[k+1] for k in range(4) if o.candidate_flows[k]==f)
                raised=sum(higher[k+1] for k in range(4) if o.candidate_flows[k]==f)
                if raised+2e-6<current:raise ValueError('monotonic flow response broken')
                effect['monotonic_checks']+=1
            components.append(dict(u=aux['u'],v=aux['v'],k=aux['k'],zero_debt_probabilities=zero,
                decision_class=category,argmax_changed=changed))
        n,r,done,truncated,extra=env.step(a)
        if truncated:raise ValueError('full drain required')
        if training:tr.append(dict(observation=o,action=a,log_prob=lp,value=v,aux=aux,reward=r,terminated=done,
            increments=extra['constraint_increments'],weights={f:multiplier(w) for f,w in extra['decision_multipliers'].items()}))
        o=n;i={'terminated':done}
    report=env.report();report['actor_cpu_ns']=cpu;report['policy_probabilities']=prob
    if not training:report['policy_components']=components;report['native_effects']=dict(effect)
    report['shared_environment_sha256']=digest(dict(scenario=serialize_case(s,targets,'',0),model=asdict(c)))
    if not audit_report(report,s,c)['passed'] or not native_audit(report,c):raise ValueError('shared event/debt audit failed')
    return portable(compact(report)),tr


def train():
    prepare();pre=verify_precommit();p=protocol();marker=OUT/'development_training_started.json'
    if marker.exists():raise ValueError('finite training already started; no restart/search')
    write(marker,dict(precommit=sha(OUT/'precommit.json'),seeds=p['training_seeds'],episodes=p['episodes'],only_NEW=True))
    c=load_model_config();data=load_cases(ROOT/p['training_dataset'])[:p['episodes']];runs=[]
    for seed in p['training_seeds']:
        actor=NativeRL(seed=seed);initial=actor.parameter_digest();rows=[]
        for j,(s,t,d) in enumerate(data):
            report,tr=rollout(s,c,t,actor,training=True);logs=actor.update(tr)
            rows.append(dict(episode=j,template=d['template'],summary=summary(report,t),updates=logs,physics_passed=True))
        folder=OUT/'development/training/NEW'/f'seed{seed}';h=actor.save(folder/'last.pt',bindings())
        manifest=dict(arm='NEW',seed=seed,initial_parameters=initial,last_parameters=actor.parameter_digest(),
            checkpoint_sha256=h,bindings=bindings(),episodes=p['episodes'],rows=rows)
        write(folder/'manifest.json',manifest);runs.append({k:v for k,v in manifest.items() if k!='rows'})
        print(f'NEW seed{seed}: exactly {p["episodes"]} development episodes saved',flush=True)
    write(OUT/'development/training_review.json',dict(completed=True,runs=runs,old_training_performed=False))


def load_actor(arm,seed):
    if arm=='NEW':return NativeRL.load(OUT/'development/training/NEW'/f'seed{seed}'/'last.pt',expected_bindings=bindings())
    path=OLD/'development/training'/arm/f'seed{seed}'/'last.pt'
    return (ActivePPO if arm=='Z0' else InterfacePPO).load(path,expected_bindings=old_bindings(arm))


def evaluate(cases,label):
    p=protocol();c=load_model_config();actors={(a,s):load_actor(a,s) for s in p['training_seeds'] for a in p['arms']}
    metrics={};hashes={};reloads=[];effects=defaultdict(Counter)
    for index,(scenario,targets,definition) in enumerate(cases):
        metrics[scenario.name]={};hashes[scenario.name]={}
        for seed in p['training_seeds']:
            for arm in p['arms']:
                actor=actors[arm,seed]
                r,_=rollout(scenario,c,targets,actor) if arm=='NEW' else old_rollout(scenario,c,targets,arm,actor)
                environment=r['shared_environment_sha256']
                metrics[scenario.name][f'{arm}:{seed}']=summary(r,targets);hashes[scenario.name][f'{arm}:{seed}']=environment
                if arm=='NEW':effects[f'{arm}:{seed}'].update(r['native_effects'])
                if index==0:
                    fresh=load_actor(arm,seed)
                    rr,_=rollout(scenario,c,targets,fresh) if arm=='NEW' else old_rollout(scenario,c,targets,arm,fresh)
                    reloads.append(normalized(r)==normalized(rr))
                r.update(template=definition['template'],trace_seed=definition['trace_seed'],policy_seed=seed,variant=arm)
                write(OUT/label/'replays'/f'{scenario.name}_{arm}_{seed}.json',r)
        print(f'{label}: {scenario.name} replayed in three shared-policy arms',flush=True)
    same=all(len(set(v.values()))==1 for v in hashes.values())
    result=dict(passed=same and all(reloads),cases=len(cases),replays=len(cases)*6,metrics=metrics,
        environment_hashes=hashes,reloads=reloads,effects={k:dict(v) for k,v in effects.items()})
    write(OUT/label/'evaluation_review.json',result);return result


def decide(review):
    p=protocol();avg=averages(review['metrics'],p['arms'],p['training_seeds']);checks={};diffs=[]
    for seed in p['training_seeds']:
        r=avg[str(seed)];new=r['NEW'];old=r['Z0'];diffs.append(new['worst_flow_miss']-old['worst_flow_miss'])
        checks[str(seed)]=dict(primary_nonworse=all(new['primary']<=r[a]['primary']+1e-12 for a in ['L1','Z0']),
            SLA_nonworse=all(new['satisfied_fraction']>=r[a]['satisfied_fraction']-1e-12 for a in ['L1','Z0']),
            worst_nonworse=all(new['worst_flow_miss']<=r[a]['worst_flow_miss']+1e-12 for a in ['L1','Z0']),
            worst_strict_vs_Z0=new['worst_flow_miss']<old['worst_flow_miss']-1e-12,
            on_time_loss_acceptable=all(new['on_time_ratio']>=r[a]['on_time_ratio']-.01 for a in ['L1','Z0']))
    logs=[u for f in (OUT/'development/training/NEW').glob('seed*/manifest.json') for row in read(f)['rows'] for u in row['updates']]
    finite=all(math.isfinite(v) for row in logs for k,v in row.items() if k!='branch')
    response=all(review['effects'][f'NEW:{s}'].get('repayable_changed',0)>0 for s in p['training_seeds'])
    go=review['passed'] and finite and response and all(all(row.values()) for row in checks.values()) and st.mean(diffs)<=-.01
    value=dict(Go=go,averages=avg,checks=checks,mean_worst_difference_vs_Z0=st.mean(diffs),
        worst_differences_vs_Z0=diffs,finite=finite,repayable_action_response=response,
        certification_executed=False,held_out_outcomes_generated=False,G8=False,
        stop_new_architectures=not go,no_rule_revision_after_results=True)
    write(OUT/'development_review.json',value);return value


def develop():
    train();p=protocol();cases=[]
    for name in p['development_templates']:
        for seed in p['development_trace_seeds']:
            s,t=case(name,p['evaluation_horizon_ms'],seed);cases.append((s,t,dict(template=name,trace_seed=seed)))
    review=evaluate(cases,'development');value=decide(review)
    recovery=[x for x in load_cases(ROOT/p['training_dataset'])[:6] if x[2]['template'] in p['recovery_templates']]
    evaluate(recovery,'recovery')
    print(json.dumps(value,ensure_ascii=False,indent=2),flush=True);return value


if __name__=='__main__':
    result={'prepare':prepare,'develop':develop}[sys.argv[1]]()
    if sys.argv[1]=='prepare':print(json.dumps({k:v for k,v in result.items() if k not in ['bindings','controls']},ensure_ascii=False,indent=2))

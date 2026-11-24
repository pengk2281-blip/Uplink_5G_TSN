"""One finite, predeclared heterogeneous-SLA experiment; no legacy writes."""
from collections import Counter,defaultdict
from dataclasses import asdict
from fractions import Fraction
import json
import math
import random
import statistics
from time import perf_counter_ns
from ..mechanisms.constraint_active import ActiveEnvironment,ARMS,GUIDED,label_conditions
from ..model.config import load_model_config
from ..model.traffic import PacketSpec
from ..scenarios.scenario_trace import Scenario
from ..verification.stage7_integrity import ROOT,WORKSPACE,sha,write
from ..verification.stage7_readiness import verified_stage7
from ..verification.stage7_bounds import audit_report
from .stage7_suite import load_suite
from .run_stage7 import portable,digest
from .run_stage8 import normalized
from .stage8_constraint_final import read,flow_metrics
from rl_training.constraint_active_runtime import ActivePPO

OUT = WORKSPACE/'artifacts/stage8_constraint_active'
CONFIG = WORKSPACE/'configs/stage8_constraint_active.json'
PLAN = WORKSPACE/'docs/STAGE8_CONSTRAINT_ACTIVE_CONTRACT.md'
SOURCES = ['r20_6g_tsn/mechanisms/constraint_active.py','rl_training/constraint_active_runtime.py',
    'r20_6g_tsn/experiments/stage8_constraint_active.py',
    'r20_6g_tsn/verification/validate_stage8_constraint_active.py',
    'r20_6g_tsn/tests/test_stage8_constraint_active.py']


def protocol(): return read(CONFIG)


def capture():
    entry = read(OUT/'entry.json')
    changed = [p for p,h in entry['hashes'].items() if sha(ROOT/p) != h]
    if changed or not verified_stage7(): raise ValueError('protected evidence changed '+repr(changed))
    return entry


def templates():
    # period, deadline, phase in ms; e_i are explicit study assumptions.
    return {
        'heterogeneous_SLA': [(2,2,0,'.10'),(2,2,0,'.15'),(4,2,0,'.20'),(4,2,0,'.25')],
        'mixed_period_deadline': [(2,'1.5',0,'.10'),(4,2,0,'.15'),(4,3,0,'.20'),(8,3,0,'.25')],
        'burst_recovery': [(2,2,0,'.10'),(2,2,0,'.15'),(4,2,0,'.20'),(4,2,0,'.25')],
        'light_attempt_overload': [(2,2,0,'.10'),(2,2,0,'.15'),(2,2,0,'.25'),(2,2,0,'.30')],
        'no_failures': [(2,2,0,'.10'),(2,2,0,'.15'),(2,2,0,'.25'),(2,2,0,'.30')],
        'impossible_SLA': [(2,1,0,'.10')]*4,
    }


def make_case(name,horizon_ms,trace_seed,*,no_failures=False):
    rng = random.Random(trace_seed); ms = 30720; packets = []; outcomes = {}
    targets = {}
    for i,(period,deadline,phase,epsilon) in enumerate(templates()[name]):
        flow = f'f{i}'; targets[flow] = epsilon
        for k,t in enumerate(range(int(Fraction(phase)*ms),horizon_ms*ms,int(Fraction(period)*ms))):
            if name == 'burst_recovery' and i == 3 and not horizon_ms*ms//4 <= t < 3*horizon_ms*ms//4: continue
            pid = f'{name}:{k}:f{i}'
            packets.append(PacketSpec(pid,t,int(Fraction(deadline)*ms),20,flow,f'u{i}'))
            seq = tuple(rng.random() >= .1 for _ in range(2))
            outcomes[pid] = (True,True) if no_failures or name == 'no_failures' else seq
    scenario = Scenario(f'active_{name}_trace{trace_seed}',
        'finite heterogeneous study-SLA diagnostic; identical frozen radio/CQF; not a replacement of official83',
        tuple(sorted(packets,key=lambda p:(p.generation_tick,p.packet_id))),tuple(sorted(outcomes.items())))
    return scenario,targets


def serialize_case(s,targets,template,trace_seed):
    return dict(name=s.name,scope=s.scope,packets=[asdict(p) for p in s.packets],
        outcomes={p:list(v) for p,v in s.outcomes},targets=targets,template=template,trace_seed=trace_seed)


def load_cases(path):
    return [(Scenario(r['name'],r['scope'],tuple(PacketSpec(**p) for p in r['packets']),
        tuple((pid,tuple(v)) for pid,v in sorted(r['outcomes'].items()))),r['targets'],r)
        for r in read(path)['records']]


def make_datasets():
    p = protocol(); train = []; evaluation = []
    for j in range(p['episodes']):
        name = p['primary_templates'][j%len(p['primary_templates'])]; seed = p['training_trace_seed_start']+j
        s,targets = make_case(name,p['training_horizon_ms'],seed)
        train.append(serialize_case(s,targets,name,seed))
    for name in p['primary_templates']+p['negative_controls']:
        for seed in p['evaluation_trace_seeds']:
            s,targets = make_case(name,p['evaluation_horizon_ms'],seed)
            evaluation.append(serialize_case(s,targets,name,seed))
    for filename,rows in (('training_dataset.json',train),('evaluation_dataset.json',evaluation)):
        value = dict(records=rows,selection='all predeclared templates and seeds; no outcome/policy selection')
        path = OUT/filename
        if path.exists() and read(path) != value: raise ValueError('dataset changed')
        if not path.exists(): write(path,value)


def bindings(arm):
    return dict(arm=arm,protocol_sha256=sha(CONFIG),plan_sha256=sha(PLAN),
        datasets={n:sha(OUT/n) for n in ('training_dataset.json','evaluation_dataset.json')},
        official83_sha256=sha(WORKSPACE/'scenarios/stage7_evaluation.json'),
        sources={p:sha(ROOT/p) for p in SOURCES})


def rollout(s,c,targets,arm,actor=None):
    env = ActiveEnvironment(c,arm,targets); obs,info = env.reset(s,seed=0)
    trajectory = []; cpu = []; probabilities = []
    while not info['terminated']:
        if actor:
            t = perf_counter_ns(); ps = actor.probabilities(obs); a,lp,value = actor.act(obs,deterministic=True)
            cpu.append(perf_counter_ns()-t); probabilities.append(ps)
        else:
            rows = env.records[-1]['candidates']; legal = [r for r in rows if obs.action_mask[r['action']]]
            # Causal reference, not an extra trained arm. Prefer earliest deadline,
            # then positive target deficit; uses no trace outcomes/next arrivals.
            ctx = env.base._context
            candidates = {p.packet_id:p for p in ctx.candidates} if ctx else {}
            key = lambda r:(candidates[r['packet_id']].deadline_tick,-float(env.ledger.Z[r['flow_id']]),r['packet_id'])
            a = min(legal,key=key)['action'] if legal else 0; lp=value=0.
        nxt,reward,done,truncated,extra = env.step(a)
        if truncated: raise ValueError('complete drain required')
        trajectory.append(dict(observation=obs,action=a,log_prob=lp,value=value,reward=reward,
            increments=extra['constraint_increments'],weights=extra['decision_multipliers'],terminated=done))
        obs = nxt; info = {'terminated':done}
    report = portable(env.report()); report['actor_cpu_ns'] = cpu; report['policy_probabilities'] = probabilities
    report['shared_environment_sha256'] = digest(dict(scenario=serialize_case(s,targets,'',0),model=asdict(c)))
    return report,trajectory


def freedom(report):
    rows = report['active_observations'][:-1]
    empty = sum(not r['candidates'] for r in rows)
    active = len(rows)-empty
    multi = sum(sum(r['mask'][1:]) >= 2 for r in rows)
    original_multi = sum(sum(r['original_mask'][1:]) >= 2 for r in rows)
    return dict(total=len(rows),empty=empty,nonempty=active,at_least2_packets=multi,
        fraction_of_nonempty=multi/active if active else 0.,
        mask_removes_competition=original_multi-multi,all_forced=sum(sum(r['mask'])==1 for r in rows))


def summary(report,targets):
    flow = flow_metrics(report); rows = list(flow['flows'].items()); excess = []
    for f,r in rows:
        e = float(Fraction(targets.get(f,'.1'))); r['epsilon'] = e
        r['target_excess_count'] = max(0,r['generated']-r['on_time']-e*r['generated'])
        r['positive_rate_excess'] = max(0,r['miss_rate']-e); excess.append(r['positive_rate_excess'])
    # Time windows are fixed32ms diagnostic subdivisions, not new control clocks.
    groups = defaultdict(lambda: [0,0])
    for packet in report['packets'].values():
        spec = packet['spec']; key = (spec['flow_id'],spec['generation_tick']//(32*30720))
        groups[key][0] += 1; groups[key][1] += int(not packet['on_time'])
    return dict(metrics=report['metrics'],flow=flow,primary=statistics.mean(excess) if excess else 0.,
        satisfied_fraction=sum(x<=1e-12 for x in excess)/len(excess) if excess else 1.,
        violation_count=sum(x>1e-12 for x in excess),freedom=freedom(report),
        window_violation_count=sum(m>float(Fraction(targets.get(f,'.1')))*n+1e-12 for (f,_),(n,m) in groups.items()),
        Z_peak=max((float(Fraction(r['Z_after'])) for r in report['proxy_settlements']),default=0.),
        Z_end=sum(float(Fraction(v)) for v in report['final_debt'].values()),
        actor_mean_ns=statistics.mean(report.get('actor_cpu_ns',[])) if report.get('actor_cpu_ns') else None)


def history_signatures(seq,epsilon='.1'):
    z=e=Fraction(0)
    for m in seq:
        z=max(Fraction(0),z+m-Fraction(epsilon)); e += (m-e)/4
    return dict(Z=str(z),E=str(e),C=str(Fraction(sum(seq),len(seq))))


def counterfactuals():
    import struct
    recovered = history_signatures([1]+[0]*10); zeros = history_signatures([0]*11)
    long = history_signatures([1]*100+[0]*80+[1]); short = history_signatures([0]*180+[1])
    f32 = lambda s: struct.pack('f',float(Fraction(s)))
    first = history_signatures([1,1,0,0]); second = history_signatures([0,0,1,1])
    different_e = [history_signatures([1]*10,x) for x in ('.1','.3')]
    # Algebraic two-action, equal throughput example with identical current H.
    # Serve f0 produces g=(-epsilon0,1-epsilon1), serving f1 the converse.
    z0,z1 = Fraction(4),Fraction(1); e0,e1 = Fraction(1,10),Fraction(1,4)
    serve0 = -z0*e0+z1*(1-e1); serve1 = z0*(1-e0)-z1*e1
    checks = dict(recovered_Z_same_E_different=recovered['Z']==zeros['Z'] and recovered['E']!=zeros['E'],
        float32_E_same_Z_different=f32(long['E'])==f32(short['E']) and long['Z']!=short['Z'],
        cumulative_same_recent_different=first['C']==second['C'] and first['E']!=second['E'],
        heterogeneous_epsilon_debt_growth=different_e[0]['Z']!=different_e[1]['Z'],
        equal_throughput_prefers_indebted=serve0<serve1,
        opposite_debt_opposite_preference=(-z1*e0+z0*(1-e1))>(z1*(1-e0)-z0*e1))
    return dict(passed=all(checks.values()),checks=checks,recovered=[recovered,zeros],
        float32_collision=[long,short],cumulative=[first,second],epsilon=different_e,
        equal_reward_costs=[str(serve0),str(serve1)],
        caveat='Finite numeric representation/constraint semantics differ; not an information-theoretic uniqueness or performance proof')


def audit_history():
    old = WORKSPACE/'artifacts/stage8_vq_guidance/evaluation/replays'; result = {}
    # All old G_Z stress paths, not one chosen seed/trace.
    for seed in protocol()['seeds'][:3]:
        totals = Counter()
        for path in sorted(old.glob(f'stress_*_G_Z_{seed}.json')):
            report = read(path)
            for r in report['constraint_observations'][:-1]:
                if not r['candidates']: totals['empty'] += 1
                else:
                    totals['nonempty'] += 1
                    totals['multi'] += sum(r['mask'][1:]) >= 2
                    totals['forced_nonempty'] += sum(r['mask']) == 1
                totals['total'] += 1
        result[str(seed)] = dict(totals)
    return result


def precommit():
    capture(); make_datasets(); c = load_model_config(); tests = read(OUT/'go_tests.json')
    cf = counterfactuals(); write(OUT/'counterfactuals.json',cf); checks = {}; reference = {}
    for name in protocol()['primary_templates']:
        s,targets = make_case(name,128,700,no_failures=True)
        r,_ = rollout(s,c,targets,'L1'); f = freedom(r)
        flowrates = [Fraction(1000,int(Fraction(p))) for p,*_ in templates()[name]]
        required = sum(rate*(1-Fraction(e)) for rate,(_,_,_,e) in zip(flowrates,templates()[name]))
        # Necessary iid expected success and attempt bounds, not sufficiency.
        bound = required/Fraction(9,10) <= 2000
        checks[name] = bound and r['metrics']['on_time']==r['metrics']['generated'] and f['fraction_of_nonempty']>=.25
        reference[name] = dict(freedom=f,nofailure_on_time=r['metrics']['on_time'],generated=r['metrics']['generated'],
            aggregate_required_success_pps=str(required),necessary_attempts_pps=str(required/Fraction(9,10)),
            joint_stochastic_SLA_feasibility='not_proved; no-failure causal schedule proves timing feasibility only')
    value = dict(Go=tests['passed'] and cf['passed'] and all(checks.values()),checks=checks,reference=reference,
        tests_sha256=sha(OUT/'go_tests.json'),counterfactual_sha256=sha(OUT/'counterfactuals.json'),
        bindings=bindings('matched'),before_training=True,old_freedom=audit_history(),
        budget='25 trainings x24episodes x128ms; only last; one budget no search',G8=False)
    path = OUT/'precommit.json'
    if path.exists() and read(path)!=value: raise ValueError('precommit changed')
    if not path.exists(): write(path,value)
    if not value['Go']: raise ValueError('Go failed '+repr(checks))
    return {k:v for k,v in value.items() if k!='bindings'}


def verify_precommit():
    p = read(OUT/'precommit.json')
    if not p['Go'] or p['bindings']!=bindings('matched'): raise ValueError('stale precommit')


def train():
    capture(); verify_precommit(); p = protocol(); c = load_model_config(); records = load_cases(OUT/'training_dataset.json')
    if (OUT/'training_started.json').exists(): raise ValueError('only one training budget')
    write(OUT/'training_started.json',dict(precommit_sha256=sha(OUT/'precommit.json'),protocol=p))
    runs = []
    for seed in p['seeds']:
        for arm in ARMS:
            actor = ActivePPO(seed=seed,arm=arm); initial = actor.parameter_digest(); rows = []
            for index,(s,targets,definition) in enumerate(records):
                env=ActiveEnvironment(c,arm,targets); obs,info=env.reset(s,seed=0); trajectory=[]; counts=Counter(); entropy=[]
                while not info['terminated']:
                    a,lp,v=actor.act(obs); ps=actor.probabilities(obs)
                    if sum(obs.action_mask)>1: entropy.append(-sum(x*math.log(x) for x in ps if x>0))
                    nxt,r,done,truncated,extra=env.step(a)
                    if truncated: raise ValueError('cannot truncate credit')
                    trajectory.append(dict(observation=obs,action=a,log_prob=lp,value=v,reward=r,
                        increments=extra['constraint_increments'],weights=extra['decision_multipliers'],terminated=done))
                    counts[a]+=1;obs=nxt;info={'terminated':done}
                log=actor.update(trajectory); report=env.report(); audit=audit_report(report,s,c)
                if not audit['passed']: raise ValueError('training physics audit failed')
                rows.append(dict(episode=index,template=definition['template'],actual_reward=report['rl_reward_sum'],
                    actions=dict(counts),decision_steps=len(trajectory),freedom=freedom(report),
                    choice_entropy=statistics.mean(entropy) if entropy else None,summary=summary(report,targets),
                    updates=log,physics_passed=True))
            folder=OUT/'training'/arm/f'seed{seed}'; h=actor.save(folder/'last.pt',bindings(arm))
            manifest=dict(arm=arm,seed=seed,episodes=len(rows),initial_parameters=initial,last_parameters=actor.parameter_digest(),
                checkpoint_sha256=h,bindings=bindings(arm),rows=rows,last_not_best=True)
            write(folder/'manifest.json',manifest); runs.append({k:v for k,v in manifest.items() if k!='rows'})
            print(f'{arm} seed{seed}: {len(rows)} episodes completed',flush=True)
    value=dict(completed=True,runs=runs,matched_initial_parameters=all(len({r['initial_parameters'] for r in runs if r['seed']==s})==1 for s in p['seeds']),
        no_budget_search=True,full_training_repeat_claim=False)
    write(OUT/'training_review.json',value);return dict(completed=True,runs=len(runs))


def evaluate():
    verify_precommit(); c=load_model_config(); p=protocol(); active=load_cases(OUT/'evaluation_dataset.json'); _,suite=load_suite()
    cases=[(s,c,t,r['template'],r['trace_seed']) for s,t,r in active]
    cases += [(s,model,{},'official83',seed) for s,model,_,seed,_ in suite]
    metrics={};environment={};checks=[];reloads=[];paths=[]
    actors={}
    for seed in p['seeds']:
        for arm in ARMS:
            folder=OUT/'training'/arm/f'seed{seed}'; m=read(folder/'manifest.json')
            if sha(folder/'last.pt')!=m['checkpoint_sha256']: raise ValueError('checkpoint changed')
            actors[arm,seed]=ActivePPO.load(folder/'last.pt',expected_bindings=bindings(arm))
    oldfingerprints=read(WORKSPACE/'artifacts/stage7/evaluation/review.json')['shared_environment_fingerprints']
    for s,model,targets,template,trace_seed in cases:
        metrics[s.name]={};environment[s.name]={}
        for seed in p['seeds']:
            for arm in ARMS:
                actor=actors[arm,seed]; report,_=rollout(s,model,targets,arm,actor)
                audit=audit_report(report,s,model)
                if not audit['passed']: raise ValueError('evaluation physics violation')
                from ..verification.validate_stage8_constraint_active import independent
                causal=independent(report,model)
                report.update(template=template,trace_seed=trace_seed,policy_seed=seed,audit=audit,causal_audit=causal)
                path=OUT/'evaluation/replays'/f'{s.name}_{arm}_{seed}.json';write(path,report);paths.append(path)
                metrics[s.name][f'{arm}:{seed}']=summary(report,targets)
                environment[s.name][f'{arm}:{seed}']=report['shared_environment_sha256']
                checks.append(causal['passed'])
                if template==p['primary_templates'][0] and trace_seed==p['evaluation_trace_seeds'][0]:
                    fresh=ActivePPO.load(OUT/'training'/arm/f'seed{seed}/last.pt',expected_bindings=bindings(arm))
                    repeated,_=rollout(s,model,targets,arm,fresh)
                    # Additional evaluator metadata was added after the original replay.
                    expected={k:v for k,v in report.items() if k not in ('template','trace_seed','policy_seed','audit','causal_audit')}
                    reloads.append(normalized(expected)==normalized(repeated))
        print('evaluated '+s.name,flush=True)
    same=all(len(set(values.values()))==1 for values in environment.values())
    result=dict(passed=same and all(checks) and all(reloads),same_environment=same,metrics=metrics,
        cases=len(cases),replays=len(paths),reload_checks=reloads,independent_cases=len(checks),
        environment_hashes=environment,official83_preserved=True)
    write(OUT/'evaluation/review.json',result);write(OUT/'analysis.json',analyze(metrics))
    return dict(passed=result['passed'],cases=len(cases),replays=len(paths),reloads=len(reloads))


def analyze(metrics):
    p=protocol(); endpoints={}
    selections={'constraint_active':[n for n in metrics if any(n.startswith('active_'+t+'_') for t in p['primary_templates'])],
        'negative_controls':[n for n in metrics if any(n.startswith('active_'+t+'_') for t in p['negative_controls'])],
        'official83':[n for n in metrics if not n.startswith('active_')]}
    for subset,names in selections.items():
        avg={}
        for seed in p['seeds']:
            avg[str(seed)]={}
            for arm in ARMS:
                rows=[metrics[n][f'{arm}:{seed}'] for n in names]
                generated=sum(r['metrics']['generated'] for r in rows)
                avg[str(seed)][arm]=dict(primary=statistics.mean(r['primary'] for r in rows),
                    worst_flow_miss=statistics.mean(r['flow']['worst_flow_miss'] for r in rows),
                    satisfied_fraction=statistics.mean(r['satisfied_fraction'] for r in rows),
                    violation_count=sum(r['violation_count'] for r in rows),
                    window_violation_count=sum(r['window_violation_count'] for r in rows),
                    on_time=sum(r['metrics']['on_time'] for r in rows),
                    on_time_ratio=sum(r['metrics']['on_time'] for r in rows)/generated,
                    Jain=statistics.mean(r['flow']['Jain_on_time'] for r in rows),
                    Z_peak=max(r['Z_peak'] for r in rows),Z_end=statistics.mean(r['Z_end'] for r in rows))
        comparisons={}
        for other in ('L1','L2_E','L2_C'):
            diffs=[avg[str(seed)]['L2_Z']['primary']-avg[str(seed)][other]['primary'] for seed in p['seeds']]
            mean=statistics.mean(diffs); radius=2.7764451051977987*statistics.stdev(diffs)/math.sqrt(5)
            losses=[avg[str(seed)]['L2_Z']['on_time_ratio']-avg[str(seed)][other]['on_time_ratio'] for seed in p['seeds']]
            comparisons[other]=dict(primary_diffs=diffs,paired_seed_t95=[mean-radius,mean+radius],mean=mean,
                on_time_ratio_diffs=losses,success=sum(x<0 for x in diffs)>=4 and mean<=-.01 and mean+radius<0 and min(losses)>=-.01)
        endpoints[subset]=dict(averages=avg,comparisons=comparisons)
    success=all(x['success'] for x in endpoints['constraint_active']['comparisons'].values())
    return dict(endpoints=endpoints,independent_VQ_supported=success,stop_VQ_optimization=not success,G8=False,
        interpretation='one fixed finite experiment; no universal negative theorem or stability certificate')


if __name__=='__main__':
    import sys
    f={'precommit':precommit,'train':train,'evaluate':evaluate}[sys.argv[1]]
    print(json.dumps(f(),ensure_ascii=False,indent=2))

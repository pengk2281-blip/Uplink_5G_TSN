"""One predeclared explicit-cost pilot, frozen physics and historical controls."""
from collections import Counter
from fractions import Fraction
import json
import math
import statistics
from time import perf_counter_ns
from ..mechanisms.vq_guidance import GuidanceEnvironment, MAPPING, GUIDED
from ..model.config import load_model_config
from ..model.traffic import PacketSpec
from ..scenarios.scenario_trace import Scenario
from ..rl.interfaces import Observation
from ..verification.stage7_integrity import ROOT, WORKSPACE, sha, write
from ..verification.stage7_readiness import verified_stage7
from .stage8_constraint_final import read, load_records, flow_metrics, paired
from .stage7_suite import load_suite
from .stage8_protocol import settings
from .run_stage7 import portable, digest
from .run_stage8 import normalized, mechanism_audit
from rl_training.vq_guidance_runtime import GuidancePPO

OUT=WORKSPACE/'artifacts/stage8_vq_guidance'
OLD=WORKSPACE/'artifacts/stage8_constraint_final'
CONFIG=WORKSPACE/'configs/stage8_vq_guidance.json'
PLAN=WORKSPACE/'docs/STAGE8_VQ_GUIDANCE_CONTRACT.md'
DATA=OUT/'training_dataset.json'
STRESS=OLD/'stress_dataset.json'
SOURCES=['r20_6g_tsn/mechanisms/vq_guidance.py','rl_training/vq_guidance_runtime.py',
    'r20_6g_tsn/experiments/stage8_vq_guidance.py',
    'r20_6g_tsn/verification/validate_stage8_vq_guidance.py',
    'r20_6g_tsn/tests/test_stage8_vq_guidance.py']


def protocol():
    return read(CONFIG)


def capture():
    target=OUT/'entry.json'
    if not target.exists():
        prior=read(OLD/'final_review.json')
        if not prior['valid'] or prior['G8']:
            raise ValueError('prior validation state incorrect')
        hashes=dict(read(OLD/'entry.json')['hashes']);hashes.update(prior['input_hashes'])
        hashes.update(read(OLD/'completion_manifest.json')['evidence'])
        for name in ('final_review.json','completion_manifest.json'):
            path=OLD/name;hashes[path.relative_to(ROOT).as_posix()]=sha(path)
        write(target,dict(hashes=hashes,G1_G7=verified_stage7(),G8=False,
            preservation='includes previous algorithms, checkpoints, title, all receipts and final reports'))
    entry=read(target)
    changed=[p for p,h in entry['hashes'].items() if sha(ROOT/p)!=h]
    if changed or not verified_stage7():raise ValueError('protected evidence changed '+repr(changed))
    return entry


def bindings(variant):
    return dict(variant=variant,protocol_sha256=sha(CONFIG),plan_sha256=sha(PLAN),
        dataset_sha256=sha(DATA),stress_sha256=sha(STRESS),
        frozen83_sha256=sha(WORKSPACE/'scenarios/stage7_evaluation.json'),
        sources={p:sha(ROOT/p) for p in SOURCES},
        frozen_runtime_sha256=sha(ROOT/'rl_training/constraint_final_runtime.py'),
        frozen_wrapper_sha256=sha(WORKSPACE/'mechanisms/constraint_state.py'),
        profile_sha256=load_model_config().profile_sha256)


def probe_scenario(bad_flow):
    c=load_model_config();ms=c.ticks_per_ms;specs=[];outcomes={}
    for k in range(4):
        for f in range(2):
            pid=f'prefix{k}:f{f}'
            specs.append(PacketSpec(pid,4*k*ms,ms,20,f'flow{f}',f'ue{f}'))
            outcomes[pid]=(False,False) if f==bad_flow else (True,True)
    for f in range(2):
        pid=f'probe:f{f}';specs.append(PacketSpec(pid,16*ms+7125,ms,20,f'flow{f}',f'ue{f}'))
        outcomes[pid]=(True,True)
    return Scenario('cost_counterfactual','causal diagnostic; fixed outcomes hidden from controller',
        tuple(specs),tuple(sorted(outcomes.items())))


def at_probe(bad_flow):
    c=load_model_config()
    env=GuidanceEnvironment(c,'G_Z',settings())
    obs,info=env.reset(probe_scenario(bad_flow))
    while not info['terminated']:
        candidates=env.inner.records[-1]['candidates']
        if candidates and all(row['packet_id'].startswith('probe:') for row in candidates):
            return env,obs
        # Build distinct realized histories without exposing outcomes to the actor.
        target=f'flow{bad_flow}' if obs.tick%c.calendar_period_ticks==7688 else f'flow{1-bad_flow}'
        legal=[row for row in candidates if obs.action_mask[row['action']] and row['flow_id']==target]
        action=legal[0]['action'] if legal else next(i for i,v in enumerate(obs.action_mask) if v)
        obs,_,done,_,_=env.step(action);info={'terminated':done}
    raise ValueError('probe not reached')


def finish_probe(bad_flow,serve_flow):
    env,obs=at_probe(bad_flow);before=len(env.cost_steps)
    action=next(row['action'] for row in env.inner.records[-1]['candidates'] if row['flow_id']==f'flow{serve_flow}')
    obs,_,done,_,_=env.step(action)
    while not done:
        action=next(i for i,x in enumerate(obs.action_mask) if x)
        obs,_,done,_,_=env.step(action)
    report=env.report()
    return dict(new_actual_reward=sum(s['base_reward'] for s in env.cost_steps[before:]),
        new_constraint_cost=str(sum((Fraction(s['constraint_cost']) for s in env.cost_steps[before:]),Fraction(0))),
        metrics=report['metrics'],flow=flow_metrics(report),cost_rows=env.cost_rows,
        audit=mechanism_audit(report,probe_scenario(bad_flow),load_model_config(),'A'))


def counterfactuals():
    env0,obs0=at_probe(0);env1,obs1=at_probe(1)
    choices=[]
    for bad in (0,1):
        high=finish_probe(bad,bad);low=finish_probe(bad,1-bad)
        choices.append(dict(bad_flow=bad,serve_high_debt=high,serve_low_debt=low))
    z=Fraction(0);e=Fraction(0)
    histories=[]
    for seq in ([1]*16+[0]*24,[0,1]):
        z=e=Fraction(0)
        for m in seq:
            z=max(Fraction(0),z+m-Fraction(1,10));e+=(Fraction(m)-e)/4
        histories.append(dict(Z=str(z),EWMA=str(e),cumulative=str(Fraction(sum(seq),len(seq)))))
    drift=[]
    for z in map(Fraction,(0,1,3,10)):
        for n in (1,2,3):
            for m in range(n+1):
                g=Fraction(m)-Fraction(1,10)*n;zp=max(Fraction(0),z+g)
                drift.append((zp*zp-z*z)/2<=z*g+g*g/2)
    checks=dict(same_instantaneous31=obs0.features[:31]==obs1.features[:31],same_mask=obs0.action_mask==obs1.action_mask,
        both_choices_legal=sum(obs0.action_mask)==2,
        opposite_high_debt=[env0.inner.records[-1]['candidates'][0]['raw_Z'],env1.inner.records[-1]['candidates'][1]['raw_Z']]==['18/5','18/5'],
        equal_throughput=all(r['serve_high_debt']['new_actual_reward']==r['serve_low_debt']['new_actual_reward']==1 for r in choices),
        cost_prefers_debt=all(Fraction(r['serve_high_debt']['new_constraint_cost'])<Fraction(r['serve_low_debt']['new_constraint_cost']) for r in choices),
        worst_flow_improves=all(r['serve_high_debt']['flow']['worst_flow_miss']<r['serve_low_debt']['flow']['worst_flow_miss'] for r in choices),
        physical_audits=all(r[k]['audit']['passed'] for r in choices for k in ('serve_high_debt','serve_low_debt')),
        histories_disagree=Fraction(histories[0]['Z'])>Fraction(histories[1]['Z']) and
            Fraction(histories[0]['EWMA'])<Fraction(histories[1]['EWMA']) and Fraction(histories[0]['cumulative'])<Fraction(histories[1]['cumulative']),
        drift_inequality=all(drift))
    return dict(passed=all(checks.values()),checks=checks,choices=choices,history_conflict=histories,
        same31=list(obs0.features[:31]),tick=obs0.tick,
        limitation='Known past bad channel realizes debt, future successful branch is only evaluator case; no superiority or feasible 90% guarantee')


def precommit():
    capture();recipe=protocol()
    dataset=dict(read(OLD/'training_dataset.json'));dataset['records']=dataset['records'][:recipe['episodes']]
    dataset['selection']='first21 predetermined frozen records; no result based selection'
    dataset['source_sha256']=sha(OLD/'training_dataset.json')
    if DATA.exists() and read(DATA)!=dataset:raise ValueError('pilot data changed')
    if not DATA.exists():write(DATA,dataset)
    cf=counterfactuals();write(OUT/'counterfactuals.json',cf)
    tests=read(OUT/'go_tests.json')
    value=dict(Go=cf['passed'] and tests['passed'],G8=False,bindings=bindings('matched'),
        counterfactual_sha256=sha(OUT/'counterfactuals.json'),go_tests_sha256=sha(OUT/'go_tests.json'),
        before_training=True,budget='18 runs x21 episodes, one fixed V=1, no search')
    path=OUT/'precommit.json'
    if path.exists() and read(path)!=value:raise ValueError('precommit changed')
    if not path.exists():write(path,value)
    if not value['Go']:raise ValueError('mechanism Go failed')
    return value


def verify_precommit():
    capture();p=read(OUT/'precommit.json')
    if not p['Go'] or p['bindings']!=bindings('matched'):raise ValueError('stale pilot bindings')
    if sha(OUT/'counterfactuals.json')!=p['counterfactual_sha256'] or sha(OUT/'go_tests.json')!=p['go_tests_sha256']:
        raise ValueError('mechanism Go evidence changed')


def train():
    verify_precommit();p=protocol();records=load_records(DATA);c=load_model_config();runs=[]
    if (OUT/'training_started.json').exists():raise ValueError('single pilot already started')
    write(OUT/'training_started.json',dict(precommit_sha256=sha(OUT/'precommit.json'),protocol=p))
    for seed in p['training_seeds']:
        for variant in p['variants']:
            actor=GuidancePPO(seed=seed,variant=variant);initial=actor.parameter_digest();rows=[]
            env=GuidanceEnvironment(c,variant,settings())
            for index,(s,record) in enumerate(records):
                obs,info=env.reset(s,seed=0);trajectory=[];counts=Counter();entropies=[]
                while not info['terminated']:
                    action,log_prob,value=actor.act(obs);ps=actor.probabilities(obs)
                    if sum(obs.action_mask)>1:entropies.append(-sum(x*math.log(x) for x in ps if x>0))
                    nxt,reward,done,truncated,next_info=env.step(action)
                    if truncated:raise ValueError('cannot truncate cost credit')
                    trajectory.append(dict(observation=obs,action=action,log_prob=log_prob,value=value,
                        reward=reward,constraint_cost=next_info['constraint_cost'],terminated=done))
                    counts[action]+=1;obs=nxt;info={'terminated':done}
                updates=actor.update(trajectory);report=env.report();audit=mechanism_audit(report,s,c,'A')
                if not audit['passed']:raise ValueError('pilot physical audit failed')
                rows.append(dict(episode=index,definition=record['definition'],decision_steps=len(trajectory),
                    actual_reward=report['mechanism_reward_sum'],constraint_cost=report['constraint_cost_total'],
                    initial_cost=report['initial_constraint_cost'],metrics=report['metrics'],
                    actions=dict(counts),choice_entropy=statistics.mean(entropies) if entropies else None,
                    updates=updates,audit_passed=True))
            path=OUT/'training'/variant/f'seed{seed}'
            checkpoint_hash=actor.save(path/'last.pt',bindings(variant))
            manifest=dict(variant=variant,seed=seed,episodes=len(rows),initial_parameters=initial,
                last_parameters=actor.parameter_digest(),last_sha256=checkpoint_hash,bindings=bindings(variant),
                guided_cost=variant in GUIDED,rows=rows,last_not_best=True)
            write(path/'manifest.json',manifest);runs.append({k:v for k,v in manifest.items() if k!='rows'})
            print(f'{variant} seed{seed}: {len(rows)} pilot episodes completed',flush=True)
    result=dict(completed=True,runs=runs,matched_initial_weights=all(len({r['initial_parameters'] for r in runs if r['seed']==s})==1 for s in p['training_seeds']),
        full_training_repeat_claim=False,episodes=p['episodes'],no_budget_or_weight_search=True)
    write(OUT/'training_review.json',result);return dict(completed=True,runs=len(runs))


def replay(s,c,actor,variant):
    env=GuidanceEnvironment(c,variant,settings());obs,info=env.reset(s,seed=0);probabilities=[];cpu=[];entropy=[]
    while not info['terminated']:
        start=perf_counter_ns();ps=actor.probabilities(obs);a,_,_=actor.act(obs,deterministic=True)
        cpu.append(perf_counter_ns()-start);probabilities.append(list(ps))
        if sum(obs.action_mask)>1:entropy.append(-sum(x*math.log(x) for x in ps if x>0))
        obs,_,done,truncated,_=env.step(a)
        if truncated:raise ValueError('truncated replay')
        info={'terminated':done}
    report=portable(env.report());sim=env.base._sim
    actual=dict(packet_specs=[portable(sim._specs[p.packet_id].__dict__) for p in s.packets],
        TB_outcomes=sim.outcomes._outcomes,gateway_entries=sim._gateway_entries,
        integer_model=report['effective_integer_config'],evaluation_seed=0)
    report.update(shared_actual_environment_sha256=digest(actual),policy_probabilities=probabilities,actor_cpu_ns=cpu,
        choice_entropy=statistics.mean(entropy) if entropy else None,flow_summary=flow_metrics(report))
    return report


def analyze(metrics):
    p=protocol();endpoints={}
    for subset,names in (('stress',[n for n in metrics if n.startswith('stress_')]),
                        ('official83',[n for n in metrics if not n.startswith('stress_')])):
        avg={}
        for seed in p['training_seeds']:
            avg[str(seed)]={}
            for v in p['variants']:
                rows=[metrics[n][f'{v}:{seed}'] for n in names]
                flows=[f for r in rows for f in r['flow']['flows'].values()]
                avg[str(seed)][v]=dict(worst_flow_miss=statistics.mean(r['flow']['worst_flow_miss'] for r in rows),
                    on_time=sum(r['metrics']['on_time'] for r in rows),
                    on_time_ratio=sum(r['metrics']['on_time'] for r in rows)/sum(r['metrics']['generated'] for r in rows),
                    constraint_satisfied_flow_fraction=sum(f['miss_rate']<=.1+1e-12 for f in flows)/len(flows),
                    flow_target_excess_count=sum(f['target_excess_count'] for f in flows),
                    Jain=statistics.mean(r['flow']['Jain_on_time'] for r in rows),
                    undelivered=sum(r['metrics']['undelivered'] for r in rows),
                    max_Z=max(r['max_debt'] for r in rows))
        comparisons={}
        for a,b in (('L1','L0'),('G_Z','L1'),('G_Z','OLD_Z'),('G_Z','G_E'),('G_Z','G_C'),('G_E','L1'),('G_C','L1')):
            comparisons[a+'_minus_'+b]={field:paired([avg[str(s)][a][field]-avg[str(s)][b][field] for s in p['training_seeds']])
                for field in ('worst_flow_miss','on_time_ratio','constraint_satisfied_flow_fraction','Jain')}
            comparisons[a+'_minus_'+b]['on_time_count']=[avg[str(s)][a]['on_time']-avg[str(s)][b]['on_time'] for s in p['training_seeds']]
        endpoints[subset]=dict(averages=avg,comparisons=comparisons,scenario_count=len(names))
    strong={}
    for b in ('L1','OLD_Z','G_E','G_C'):
        row=endpoints['stress']['comparisons']['G_Z_minus_'+b];d=row['worst_flow_miss'];c=row['on_time_ratio']
        strong[b]=all(x<0 for x in d['values']) and d['mean']<=-.01 and d['seed_level_t95'][1]<0 and all(x>=-.01 for x in c['values'])
    return dict(endpoints=endpoints,independent_VQ_supported=all(strong.values()),support_by_comparator=strong,
        G8=False,stop_current_guidance_iteration=not all(strong.values()),
        interpretation='single exploratory n=3 pilot, no stability/convergence guarantee or coefficient search')


def evaluate():
    verify_precommit();p=protocol();c=load_model_config();_,suite=load_suite()
    cases=list(suite)+[(s,c,r['definition'],r['trace_seed'],{}) for s,r in load_records(STRESS)]
    actors={};manifests={}
    for seed in p['training_seeds']:
        for v in p['variants']:
            path=OUT/'training'/v/f'seed{seed}';m=read(path/'manifest.json')
            if m['last_sha256']!=sha(path/'last.pt'):raise ValueError('checkpoint changed')
            key=f'{v}:{seed}';manifests[key]=m;actors[key]=GuidancePPO.load(path/'last.pt',expected_bindings=bindings(v))
    frozen=read(WORKSPACE/'artifacts/stage7/evaluation/review.json');metrics={};audits={};reloads={};fingerprints={}
    for s,c,definition,trace_seed,overlay in cases:
        metrics[s.name]={};audits[s.name]={};fingerprints[s.name]={}
        for key,actor in actors.items():
            v,seed=key.split(':');r=replay(s,c,actor,v);audit=mechanism_audit(r,s,c,'A')
            audit['checks']['mask_legal']=all(row['mask'][step['action']] for row,step in zip(r['constraint_observations'],r['rl_steps']))
            if not s.name.startswith('stress_'):
                audit['checks']['same_frozen83']=r['shared_actual_environment_sha256']==frozen['shared_environment_fingerprints'][s.name]['PPO_without_VQ']
            audit['passed'] &= all(audit['checks'].values())
            r.update(scenario=s.name,definition=definition,trace_seed=trace_seed,overlay=overlay,policy_seed=int(seed),
                checkpoint_sha256=manifests[key]['last_sha256'],audit=audit)
            if s.name==cases[0][0].name or s.name=='stress_mixed_deadline_801':
                actor2=GuidancePPO.load(OUT/'training'/v/f'seed{seed}'/'last.pt',expected_bindings=bindings(v))
                repeated=replay(s,c,actor2,v)
                fields=('events','packets','metrics','rl_steps','constraint_observations','policy_probabilities','guidance_cost_rows','guidance_cost_steps')
                reloads[s.name+'_'+key]=all(normalized(r[f])==normalized(repeated[f]) for f in fields)
            write(OUT/'evaluation/replays'/(s.name+'_'+v+'_'+seed+'.json'),r)
            metrics[s.name][key]=dict(metrics=r['metrics'],flow=r['flow_summary'],choice_entropy=r['choice_entropy'],
                max_debt=max((float(Fraction(z)) for row in r['vq_trajectory'] for z in row['Z'].values()),default=0),
                terminal_Z=r['vq_trajectory'][-1]['Z'],proxy_accuracy=audit['proxy_comparison'],
                constraint_cost=r['constraint_cost_total'],
                mean_actor_cpu_ns=statistics.mean(r['actor_cpu_ns']) if r['actor_cpu_ns'] else None)
            audits[s.name][key]=audit;fingerprints[s.name][key]=r['shared_actual_environment_sha256']
        print('evaluated '+s.name,flush=True)
    same=all(len(set(x.values()))==1 for x in fingerprints.values())
    result=dict(passed=same and all(reloads.values()) and all(a['passed'] for x in audits.values() for a in x.values()),
        same_environment=same,reload_checks=reloads,official_cases=83,stress_cases=21,
        policy_replays=len(cases)*len(actors),metrics=metrics,audits=audits,environment_hashes=fingerprints,G8=False)
    write(OUT/'evaluation/review.json',result);write(OUT/'analysis.json',analyze(metrics))
    return dict(passed=result['passed'],policy_replays=result['policy_replays'])


def policy_probes():
    """Common realized stress states, zero-history intervention; no retraining."""
    verify_precommit();p=protocol();result={}
    for seed in p['training_seeds']:
        z=GuidancePPO.load(OUT/'training/G_Z'/f'seed{seed}'/'last.pt',expected_bindings=bindings('G_Z'))
        old=GuidancePPO.load(OUT/'training/OLD_Z'/f'seed{seed}'/'last.pt',expected_bindings=bindings('OLD_Z'))
        rows=[];steps=freedom=forced=competition=0
        for s,_ in load_records(STRESS):
            r=read(OUT/'evaluation/replays'/(s.name+'_G_Z_'+str(seed)+'.json'))
            for state in r['constraint_observations'][:-1]:
                steps+=1;mask=tuple(state['mask'])
                if sum(mask)==1:forced+=1
                else:freedom+=1
                if sum(mask[1:])<2:continue
                competition+=1
                obs=Observation(state['tick'],tuple(state['features']),mask,tuple(state['candidate_ids']),None)
                zero=Observation(obs.tick,obs.features[:31]+(0.,)*4,mask,obs.candidate_ids,None)
                probs=z.probabilities(obs);blank=z.probabilities(zero);control=old.probabilities(obs)
                best=lambda ps:max(range(len(ps)),key=lambda i:ps[i])
                rows.append(dict(tick=obs.tick,scenario=s.name,history=list(obs.features[31:]),
                    action=best(probs),zero_history_action=best(blank),old_policy_action=best(control),
                    probability_l1=sum(abs(a-b) for a,b in zip(probs,blank)),
                    update_channel_probability_l1=sum(abs(a-b) for a,b in zip(probs,control))))
        result[str(seed)]=dict(steps=steps,forced=forced,free=freedom,competitions=competition,
            history_argmax_changes=sum(r['action']!=r['zero_history_action'] for r in rows),
            new_vs_old_argmax_changes=sum(r['action']!=r['old_policy_action'] for r in rows),
            mean_history_probability_l1=statistics.mean(r['probability_l1'] for r in rows) if rows else 0,
            mean_update_channel_probability_l1=statistics.mean(r['update_channel_probability_l1'] for r in rows) if rows else 0,
            rows=rows)
    out=dict(seeds=result,G8=False,scope='post-training causal input interventions; not performance or exclusive Z attribution')
    write(OUT/'policy_probes.json',out)
    return {s:{k:v for k,v in r.items() if k!='rows'} for s,r in result.items()}


if __name__=='__main__':
    import sys
    result={'capture':capture,'precommit':precommit,'train':train,'evaluate':evaluate,'counterfactuals':counterfactuals,'policy-probes':policy_probes}[sys.argv[1]]()
    if result is not None:print(json.dumps({k:v for k,v in result.items() if k!='hashes'},ensure_ascii=False,indent=2))

"""Exactly one registered development run. No held-out loader exists here."""
from dataclasses import replace
from fractions import Fraction as F
import hashlib
import math
from time import perf_counter_ns
from rl_training.stage8c4_runtime import VectorLearner,DevelopmentActor,VectorCritic,torch,parameter_hash
from r20_6g_tsn.structured_rl.comparators import GuidanceRule,SharedDecisionView
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from .common import ROOT,REPO,OUT,PRE,read,write,sha,simulate,metrics,behavior,canonical,encode

def strip_time(value):
    if isinstance(value,dict):return {k:strip_time(v) for k,v in value.items() if not k.endswith('_ns') and k not in ('elapsed_ns','cpu_ns')}
    if isinstance(value,list):return [strip_time(v) for v in value]
    return value

def semantic(sim,records):
    return dict(decisions=[dict(tick=r['context'].tick,action=r['action'],probabilities=r['out']['probabilities'].tolist()) for r in records],
                events=strip_time(encode(sim.log)),metrics=metrics(sim),costs=sim.observer.cost_ledger)

def audit_rows(records):
    return [dict(tick=r['context'].tick,action=r['action'],observation=r['obs'],O=r['O'],
        actor=r['out'],critic=r['value'],context=r['context'],logp=r['old_logp']) for r in records]

def role_audit(actor,records):
    roles={k:[] for k in ('Z','Y','O')};high_nohelp=[];class_conflicts=[]
    with torch.no_grad():
        for row in records:
            obs,O,ctx=row['obs'],row['O'],row['context'];out=actor(obs,O,ctx)
            original=actor.action(out,O,greedy=True)
            zeroO=replace(O,delta_X=tuple(tuple(F(0) for _ in obs.flows) for _ in O.action_ids),
                             delta_U=tuple(tuple(F(0) for _ in obs.flows) for _ in O.action_ids))
            zs=replace(obs,flows=tuple(replace(v,Z=F(0)) for v in obs.flows))
            ys=replace(obs,flows=tuple(replace(v,Y=F(0) if v.contract.has_time else None) for v in obs.flows))
            for key,ob,op in (('Z',zs,O),('Y',ys,O),('O',obs,zeroO)):
                cf=actor(ob,op,ctx);changed=actor.action(cf,op,greedy=True)
                shift=float((out['probabilities']-cf['probabilities']).abs().sum())
                if changed!=original or shift>1e-9:
                    roles[key].append(dict(tick=ctx.tick,actual=original,without=changed,action_changed=changed!=original,
                        probability_L1_change=shift,legal_candidates=sum(O.legal_mask)))
            for j,v in enumerate(obs.flows):
                if (v.Z>0 or (v.Y is not None and v.Y>0)) and all(O.delta_X[a][j]==0 and O.delta_U[a][j]==0 for a in range(len(O.action_ids))):
                    high_nohelp.append(dict(tick=ctx.tick,flow=v.contract.flow_id,Z=v.Z,Y=v.Y,
                        marginal_contributions=out['contributions'][:,j].tolist(),selected=original))
            if any(v.Y is not None and v.Y>0 for v in obs.flows) and any(not v.contract.has_time and v.Z>0 for v in obs.flows):
                class_conflicts.append(dict(tick=ctx.tick,selected=original,guidance=out['guidance'].tolist(),H_mask=O.legal_mask))
    return dict(roles=roles,summary={k:dict(probability_changed=len(rows),action_changed=sum(r['action_changed'] for r in rows)) for k,rows in roles.items()},
        high_debt_no_marginal_service=high_nohelp,blind_pressure_suppressed=all(all(x==0 for x in r['marginal_contributions']) for r in high_nohelp),
        class_conflicts=class_conflicts,interpretation='same-observation interventions; probability/action sensitivity is not an outcome improvement proof')

def evaluate(learner,scenarios,seed):
    rows=[]
    for scenario in scenarios:
        sim,records,cpu=simulate(scenario,learner.actor,learner.critic,greedy=True)
        data=dict(id=scenario['id'],metrics=metrics(sim),behavior=behavior(records),
            CPU=dict(total_ns=cpu,O_ns=sum(r['O'].elapsed_ns for r in records),actor_ns=sum(r['out']['elapsed_ns'] for r in records)),
            semantic_hash=hashlib.sha256(canonical(semantic(sim,records))).hexdigest())
        if learner.variant=='A5':
            data['causal_roles']=role_audit(learner.actor,records)
            # First five changed action interventions per channel, deterministic
            # predeclared cap; replay actual shared trace ONLY offline afterwards.
            outcome_tests=[]
            for key,changes in data['causal_roles']['roles'].items():
                selected=[x for x in changes if x['action_changed']][:5]
                for change in selected:
                    cf,cr,_=simulate(scenario,learner.actor,learner.critic,greedy=True,forced={change['tick']:change['without']})
                    outcome_tests.append(dict(role=key,tick=change['tick'],with_guidance=metrics(sim),without_at_tick=metrics(cf),
                                             common_private_outcomes_executor_only=True))
            data['causal_outcome_replays']=outcome_tests
            rule=GuidanceRule(DevelopmentActor('A5',seed))
            class RuleActor(DevelopmentActor):
                def action(self,out,O,greedy=False):return O.action_ids[int(out['guidance'].masked_fill(~out['action_mask'],-torch.inf).argmax())]
            rule_sim,rule_records,_=simulate(scenario,RuleActor('A5',seed),learner.critic,greedy=True)
            data['rule_metrics']=metrics(rule_sim)
            rule_actions={r['context'].tick:r['action'] for r in rule_records}
            data['different_from_rule']=sum(rule_actions.get(r['context'].tick)!=r['action'] for r in records)
            write(f'eval/{seed}/{scenario["id"]}_A5.json',dict(**data,decisions=audit_rows(records),events=sim.log,
                vector_costs=sim.observer.cost_ledger,transitions=sim.transitions.transitions))
        rows.append(data)
    return rows

def teacher(learners):
    source=read(ROOT/'artifacts/stage8c_guidance/opportunity_evidence.json')['enumeration']
    rows=[]
    for item in source:
        weights=tuple(F(x) for x in item['weights']);obs,ctx,O=fixture(deadlines=tuple(item['deadlines']),z=weights,
            attempts=tuple(item['initial_attempts']),L=item['opportunities'])
        choices={}
        with torch.no_grad():
            for name,actor in learners.items():
                out=actor(obs,O,ctx);choices[name]=actor.action(out,O,greedy=True)
        choices['rule']=GuidanceRule(DevelopmentActor()).select_shared(SharedDecisionView(ctx,obs,O))
        values={p:F(v) for p,v in item['first_action_values'].items()};best=max(values.values())
        bestH=max(values[a] for a,ok in zip(O.action_ids,O.legal_mask) if ok)
        rows.append(dict(label=item['label'],choices=choices,regret={n:str(best-values[a]) for n,a in choices.items()},
                         H_regret={n:str(bestH-values[a]) for n,a in choices.items()},all_legal=all(O.legal_mask[O.action_ids.index(a)] for a in choices.values())))
    summary={n:dict(free_DP_agreement=sum(F(r['regret'][n])==0 for r in rows),H_DP_agreement=sum(F(r['H_regret'][n])==0 for r in rows),
        mean_regret=float(sum(F(r['regret'][n]) for r in rows)/len(rows)),mean_H_regret=float(sum(F(r['H_regret'][n]) for r in rows)/len(rows))) for n in learners}
    summary['rule']=dict(free_DP_agreement=sum(F(r['regret']['rule'])==0 for r in rows),H_DP_agreement=sum(F(r['H_regret']['rule'])==0 for r in rows))
    return dict(states=len(rows),summary=summary,rows=rows,H_all_legal=all(r['all_legal'] for r in rows),
        interpretation='known offline diagnostic DP, not online input or model-selection target; regret not trained against oracle')

def main():
    torch.set_num_threads(1)
    plan=read(PRE/'training_plan.json');config=read(ROOT/'configs/stage8c4_training.json');freeze=read(OUT/'training_freeze.json')
    if any(sha(REPO/p)!=h for p,h in freeze['bindings'].items()):raise RuntimeError('training-side freeze changed')
    if not read(OUT/'gradient_utility_audit.json')['passed']:raise RuntimeError('preflight No-Go')
    marker=OUT/'training_started.json'
    if marker.exists():raise FileExistsError('fixed-budget training already started; no automatic rerun')
    scenarios=read(PRE/'development_traces.json')
    if [s['id'] for s in scenarios]!=config['trace_order'] or len(scenarios)!=6:raise ValueError('development ordering mismatch')
    write('training_started.json',dict(config_sha=sha(ROOT/'configs/stage8c4_training.json'),freeze_sha=sha(OUT/'training_freeze.json'),
        seeds=plan['seeds'],episodes=6,variants=config['variants'],certification_executed=False))
    all_runs=[];actors={}
    for seed in config['seed_order']:
        for variant in config['variants']:
            learner=VectorLearner(variant,seed,plan);episodes=[]
            for number,scenario in enumerate(scenarios,1):
                sim,records,cpu=simulate(scenario,learner.actor,learner.critic,greedy=False)
                before=metrics(sim);diag=learner.update(sim,records)
                info=dict(episode=number,trace=scenario['id'],metrics=before,behavior=behavior(records),update=diag,
                    CPU=dict(collection_ns=cpu,O_ns=sum(r['O'].elapsed_ns for r in records),actor_ns=sum(r['out']['elapsed_ns'] for r in records),
                             G4_and_monitor_residual_ns=cpu-sum(r['O'].elapsed_ns+r['out']['elapsed_ns'] for r in records)),
                    vector_costs=sim.observer.cost_ledger,prelude=sim.transitions.prelude,transitions=sim.transitions.transitions,
                    debt_trajectory=[dict(tick=r['context'].tick,flows=[dict(id=v.contract.flow_id,Z=v.Z,Y=v.Y,watermark=v.watermark) for v in r['obs'].flows]) for r in records],
                    decisions=audit_rows(records),physical_events=sim.log)
                write(f'runs/{variant}/{seed}/episode_{number}.json',info)
                episodes.append({k:v for k,v in info.items() if k not in ('decisions','physical_events','vector_costs','debt_trajectory')})
                print(f'{variant} seed{seed} episode{number}/6: on_time {before["on_time"]}/{before["generated"]}; critics EV '+
                    str({k:v['EV_after'] for k,v in diag['critics'].items()}),flush=True)
            checkpoint=OUT/f'checkpoints/{variant}_{seed}_last.pt';checkpoint.parent.mkdir(parents=True,exist_ok=True)
            checkpoint_sha=learner.save(checkpoint);loaded=VectorLearner.load(checkpoint)
            rng=torch.equal(learner.actor.generator.get_state(),loaded.actor.generator.get_state())
            base,br,_=simulate(scenarios[0],learner.actor,learner.critic,greedy=False)
            duplicate,dr,_=simulate(scenarios[0],loaded.actor,loaded.critic,greedy=False)
            repeat=canonical(semantic(base,br))==canonical(semantic(duplicate,dr))
            evaluation=evaluate(loaded,scenarios,seed)
            run=dict(variant=variant,seed=seed,episodes=episodes,evaluation=evaluation,checkpoint_sha256=checkpoint_sha,
                actor_hash=parameter_hash(loaded.actor),critic_hash=parameter_hash(loaded.critic),steps=learner.steps,
                parameter_count=sum(p.numel() for p in loaded.actor.parameters()),checkpoint_RNG_equal=rng,
                checkpoint_stochastic_replay_equal=repeat,training_episodes=6,
                additional_training_for_repeatability=False,certification_evaluations=0)
            write(f'{variant}_{seed}_summary.json',run);all_runs.append(run)
            if variant in ('A1','A4','A5'):actors[f'{variant}_{seed}']=loaded.actor
    print('Development budgets complete. Running frozen teacher diagnostics only.',flush=True)
    tt=teacher(actors);write('teacher_after_training.json',tt)
    write('development_results.json',dict(runs=all_runs,teacher_summary=tt['summary'],training_episodes=48,
        seeds=[42,7],episodes_per_variant_seed=6,certification_evaluations=0,model_selected=False,
        candidate_changed=False,hyperparameter_search=False))
    print('Saved development results; held-out executions 0.',flush=True)
if __name__=='__main__':main()

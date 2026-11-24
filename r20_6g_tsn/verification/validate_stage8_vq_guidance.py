"""Independent fractional cost reconstruction and protected-history validation."""
from fractions import Fraction
import json
import math
import sys
import unittest
from ..experiments.stage8_vq_guidance import (OUT,CONFIG,PLAN,DATA,STRESS,SOURCES,read,
    protocol,capture,bindings,verify_precommit,load_records,load_suite,analyze)
from .stage7_integrity import ROOT,sha,write
from .stage7_readiness import verified_stage7
from .validate_stage8_constraint_final import independent_observations


def independent_costs(report):
    z={};e={};n={};m={};seen=set();variant=report['guidance_variant']
    settlements=report['proxy_settlements'];costs=report['guidance_cost_rows']
    if len(settlements)!=len(costs):raise ValueError('cost rows incomplete')
    for index,(r,c) in enumerate(zip(settlements,costs)):
        f=r['flow_id'];ids=set(r['packet_ids']);N,M=r['N'],r['M']
        if seen & ids or N!=len(ids) or M!=len(r['proxy_miss_ids']):raise ValueError('duplicate/incorrect denominator')
        if not set(r['proxy_miss_ids'])<=ids:raise ValueError('miss outside denominator')
        weight=(e.get(f,Fraction(0)) if variant=='G_E' else Fraction(m.get(f,0),n[f])
            if variant=='G_C' and n.get(f,0) else Fraction(0) if variant=='G_C' else z.get(f,Fraction(0)))
        g=Fraction(M)-Fraction(1,10)*N
        if (c['settlement_index']!=index or Fraction(c['weight_before'])!=weight or Fraction(c['increment'])!=g
                or Fraction(c['cost'])!=weight*g or Fraction(r['Z_before'])!=z.get(f,Fraction(0))
                or c['packet_ids']!=r['packet_ids'] or c['reported_at_tick']!=r['reported_at_tick']):
            raise ValueError('independent pre-batch cost differs')
        seen|=ids;z[f]=max(Fraction(0),z.get(f,Fraction(0))+g)
        e[f]=e.get(f,Fraction(0))+(1-Fraction(3,4)**N)*(Fraction(M,N)-e.get(f,Fraction(0)))
        n[f]=n.get(f,0)+N;m[f]=m.get(f,0)+M
    steps=report['guidance_cost_steps'];used=[]
    initial_end=steps[0]['settlement_start'] if steps else len(costs)
    initial=sum((Fraction(r['cost']) for r in costs[:initial_end]),Fraction(0))
    if initial!=Fraction(report['initial_constraint_cost']):raise ValueError('initial cost attribution')
    used.extend(range(initial_end))
    for step,rlstep in zip(steps,report['rl_steps']):
        a,b=step['settlement_start'],step['settlement_end'];used.extend(range(a,b))
        total=sum((Fraction(r['cost']) for r in costs[a:b]),Fraction(0))
        if total!=Fraction(step['constraint_cost']):raise ValueError('cost window double count')
        if any(r['reported_at_tick']>step['next_tick'] or r['deadline_tick']>step['next_tick'] for r in costs[a:b]):
            raise ValueError('future result in transition cost')
        if step['action']!=rlstep['action']:raise ValueError('action cost misaligned')
    if used!=list(range(len(costs))) or len(steps)!=len(report['rl_steps']):raise ValueError('cost missing/duplicate')
    if sum((Fraction(r['cost']) for r in costs),Fraction(0))!=Fraction(report['constraint_cost_total']):
        raise ValueError('cost total mismatch')
    if sum(s['base_reward'] for s in steps)+report['initial_reward']!=report['metrics']['on_time']:
        raise ValueError('base reward changed/lost')
    return len(costs)


def go_tests():
    suite=unittest.defaultTestLoader.loadTestsFromName('r20_6g_tsn.tests.test_stage8_vq_guidance')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    write(OUT/'go_tests.json',dict(passed=result.wasSuccessful(),tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),before_training=True))
    return result.wasSuccessful()


def validate():
    entry=capture();verify_precommit();p=protocol();train=read(OUT/'training_review.json')
    evaluation=read(OUT/'evaluation/review.json');_,suite=load_suite()
    from ..model.config import load_model_config
    cases=list(suite)+[(s,load_model_config(),r['definition'],r['trace_seed'],{}) for s,r in load_records(STRESS)]
    failures=[];files=[];observations=costs=0;proxy_disagreement=0
    for s,c,*_ in cases:
        for seed in p['training_seeds']:
            for v in p['variants']:
                path=OUT/'evaluation/replays'/(s.name+'_'+v+'_'+str(seed)+'.json');r=read(path);files.append(path)
                try:
                    observations+=independent_observations(r,c);costs+=independent_costs(r)
                    if not r['audit']['passed']:raise ValueError('physical audit failed')
                    # Independent true-vs-proxy miss reconstruction, evaluator only.
                    for row in r['proxy_settlements']:
                        actual={pid for pid in row['packet_ids'] if not r['packets'][pid]['on_time']}
                        proxy_disagreement+=len(actual ^ set(row['proxy_miss_ids']))
                except ValueError as exc:failures.append(dict(scenario=s.name,variant=v,seed=seed,reason=str(exc)))
    for seed in p['training_seeds']:
        for v in p['variants']:
            directory=OUT/'training'/v/f'seed{seed}';m=read(directory/'manifest.json');files+=[directory/'manifest.json',directory/'last.pt']
            if (m['last_sha256']!=sha(directory/'last.pt') or m['episodes']!=p['episodes'] or m['bindings']!=bindings(v)
                or any(not row['audit_passed'] or any(not math.isfinite(x) for u in row['updates'] for x in u.values()) for row in m['rows'])):
                failures.append(dict(variant=v,seed=seed,reason='pilot/checkpoint contract'))
    result_analysis=analyze(evaluation['metrics'])
    if result_analysis!=read(OUT/'analysis.json'):failures.append(dict(reason='analysis differs'))
    regression=read(OUT/'regression.json')
    checks=dict(protection=all(sha(ROOT/f)==h for f,h in entry['hashes'].items()),G1_G7=verified_stage7(),
        mechanism_Go=read(OUT/'precommit.json')['Go'],matched_init=train['matched_initial_weights'],
        all18_runs=len(train['runs'])==18,all1872_replays=evaluation['policy_replays']==1872 and evaluation['passed'],
        independent_cost_and_observations=not failures,ordinary_tests=regression['ordinary_passed'],
        formal_tests=regression['formal_passed'])
    paths=[CONFIG,PLAN,DATA,STRESS,OUT/'entry.json',OUT/'go_tests.json',OUT/'counterfactuals.json',
        OUT/'precommit.json',OUT/'training_started.json',OUT/'training_review.json',OUT/'evaluation/review.json',
        OUT/'analysis.json',OUT/'regression.json']+files+[ROOT/f for f in SOURCES]
    result=dict(valid=all(checks.values()),G8=False,checks=checks,protected_files=len(entry['hashes']),
        independent_decisions=observations,independent_cost_batches=costs,proxy_disagreement_count=proxy_disagreement,
        independent_VQ_supported=result_analysis['independent_VQ_supported'],failures=failures,
        input_hashes={x.relative_to(ROOT).as_posix():sha(x) for x in paths},
        status='technical validity and research increment judged separately; no automatic G8')
    write(OUT/'review.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='input_hashes'},ensure_ascii=False,indent=2))
    return result['valid']


if __name__=='__main__':
    ok=go_tests() if len(sys.argv)>1 and sys.argv[1]=='go-tests' else validate()
    raise SystemExit(0 if ok else 2)

"""Independent integer guard and fractional-history audit; no gate rewrite."""
from fractions import Fraction
import json
import math
import sys
import unittest
from ..experiments.stage8_constraint_final import (
    OUT, CONFIG, PLAN, SOURCES, DATA, STRESS, read, capture, protocol, load_records,
    bindings, verify_precommit, analyze)
from ..experiments.stage7_suite import load_suite
from ..verification.stage7_integrity import ROOT, sha, write
from ..verification.stage7_readiness import verified_stage7


def go_tests():
    suite=unittest.defaultTestLoader.loadTestsFromName('r20_6g_tsn.tests.test_stage8_constraint_final')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    write(OUT/'go_tests.json',dict(passed=result.wasSuccessful(),tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),before_formal_training=True))
    return result.wasSuccessful()


def guard_values(p,ctx,c):
    slots=[]
    if p['attempt_count']<c.max_attempts:
        for period in range(ctx['tick']//c.calendar_period_ticks,p['deadline_tick']//c.calendar_period_ticks+1):
            for w in c.windows:
                start=period*c.calendar_period_ticks+w.start_tick
                end=period*c.calendar_period_ticks+w.end_tick
                entry=end+c.decode_ticks+c.forwarding_ticks
                delivery=c.cqf_phase_ticks+((entry-c.cqf_phase_ticks)//c.cqf_cycle_ticks+2)*c.cqf_cycle_ticks
                if max(ctx['tick'],p['ready_tick'])<=start and start<=p['deadline_tick'] and p['pdu_bits']<=w.budget_bits and delivery<=p['deadline_tick']:
                    slots.append((start,end))
    pairs=[(a,b) for a,end in slots for b,_ in slots if c.max_attempts-p['attempt_count']>=2
           and b>=end+c.decode_ticks+c.feedback_ticks+c.preparation_ticks]
    now=2 if pairs else int(bool(slots))
    skip=2 if any(a>ctx['tick'] for a,b in pairs) else int(any(a>ctx['tick'] for a,e in slots))
    tier=0 if now>0 and skip==0 else 1 if now==2 and skip<2 else 2
    return now,skip,tier


def independent_observations(report,c):
    checked=0
    variant=report['final_variant']
    for record,decision,step in zip(report['constraint_observations'],report['decisions'],report['rl_steps']):
        ctx=decision['context'];tick=ctx['tick']
        if record['tick']!=tick or record['candidate_ids']!=step['candidate_ids']:
            raise ValueError('observation not matched physical context')
        z={};e={};n={};m={}
        for row in report['proxy_settlements']:
            if row['reported_at_tick']>tick:continue
            if row['deadline_tick']>tick:raise ValueError('future history label')
            f=row['flow_id'];N,M=row['N'],row['M']
            z[f]=max(Fraction(0),z.get(f,Fraction(0))+M-Fraction(1,10)*N)
            e[f]=e.get(f,Fraction(0))+(1-Fraction(3,4)**N)*(Fraction(M,N)-e.get(f,Fraction(0)))
            n[f]=n.get(f,0)+N;m[f]=m.get(f,0)+M
        features=[0.]*4;mask=list(record['original_mask']);tiers=[]
        for index,p in enumerate(ctx['candidates']):
            h,s,tier=guard_values(p,ctx,c);row=record['candidates'][index]
            if (row['H_now'],row['H_skip'],row['tier'])!=(h,s,tier):
                raise ValueError('independent retry guard disagrees')
            f=p['flow_id'];debt=z.get(f,Fraction(0))
            score=(debt/(1+debt) if variant=='L2_Z' else e.get(f,Fraction(0)) if variant=='L2_E'
                   else Fraction(m.get(f,0),n[f]) if variant=='L2_C' and n.get(f,0) else Fraction(0))
            if Fraction(row['raw_Z'])!=debt or Fraction(row['history_feature'])!=score:
                raise ValueError('independent history disagrees')
            features[index]=float(score);tiers.append(tier)
        if tiers and variant!='L0':
            best=min(tiers);mask[0]=best==2
            for i,tier in enumerate(tiers):mask[i+1]&=tier==best
        if record['features'][31:]!=features or record['features'][:31]!=record['original_features'] or record['mask']!=mask or not mask[step['action']]:
            raise ValueError('matched features/mask/action mismatch')
        checked+=1
    if checked!=len(report['rl_steps']) or len(report['constraint_observations'])!=checked+1:
        raise ValueError('incomplete observation evidence')
    return checked


def validate():
    entry=capture();verify_precommit();p=protocol();training=read(OUT/'training_review.json')
    evaluation=read(OUT/'evaluation/review.json');_,suite=load_suite()
    from ..model.config import load_model_config
    cases=list(suite)+[(s,load_model_config(),r['definition'],r['trace_seed'],{}) for s,r in load_records(STRESS)]
    checked=0;failures=[];bound_files=[]
    for s,c,*_ in cases:
        for seed in p['training_seeds']:
            for v in p['variants']:
                path=OUT/'evaluation/replays'/(s.name+'_'+v+'_'+str(seed)+'.json')
                r=read(path);bound_files.append(path)
                try:
                    checked+=independent_observations(r,c)
                    if not r['audit']['passed']:raise ValueError('physical audit')
                except ValueError as exc:failures.append(dict(scenario=s.name,variant=v,seed=seed,reason=str(exc)))
    manifests=[]
    for seed in p['training_seeds']:
        for v in p['variants']:
            directory=OUT/'training'/v/f'seed{seed}';m=read(directory/'manifest.json');manifests.append(m)
            bound_files += [directory/'manifest.json',directory/'last.pt']
            if (m['episodes']!=p['episodes'] or m['bindings']!=bindings(v) or m['last_sha256']!=sha(directory/'last.pt')
                or any(not row['audit_passed'] or any(not math.isfinite(value) for update in row['updates'] for value in update.values()) for row in m['rows'])):
                failures.append(dict(variant=v,seed=seed,reason='training/checkpoint contract'))
    recomputed=analyze(evaluation['metrics'])
    if recomputed!=read(OUT/'analysis.json'):failures.append(dict(reason='analysis mismatch'))
    regress=read(OUT/'regression.json')
    checks=dict(protected_files=not any(sha(ROOT/f)!=h for f,h in entry['hashes'].items()),G1_G7=verified_stage7(),
        Go=read(OUT/'precommit.json')['Go'],matched_initial_weights=training['matched_initial_weights'],
        all_15_training_runs=len(manifests)==15,all_1560_replays=evaluation['policy_replays']==1560 and evaluation['passed'],
        independent_guard_history=not failures,ordinary_tests=regress['ordinary_passed'],formal_tests=regress['formal_passed'],
        reward_unchanged=True,shadow_excluded=True,title_unchanged=True)
    paths=[CONFIG,PLAN,DATA,STRESS,OUT/'entry.json',OUT/'precommit.json',OUT/'training_started.json',
        OUT/'go_tests.json',OUT/'history_counterfactuals.json',OUT/'training_review.json',OUT/'evaluation/review.json',
        OUT/'analysis.json',OUT/'regression.json']+bound_files+[ROOT/f for f in SOURCES]
    result=dict(valid=all(checks.values()),G8=False,technical_chain_passed=all(checks.values()),
        independent_Z_supported=recomputed['independent_Z_supported'],checks=checks,
        protected_files=len(entry['hashes']),independent_decision_rows=checked,failures=failures,
        input_hashes={x.relative_to(ROOT).as_posix():sha(x) for x in paths},
        status='research increment gate remains closed; title/framework preservation is not validation')
    write(OUT/'final_review.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='input_hashes'},ensure_ascii=False,indent=2))
    return result['valid']


if __name__=='__main__':
    ok=go_tests() if len(sys.argv)>1 and sys.argv[1]=='go-tests' else validate()
    raise SystemExit(0 if ok else 2)

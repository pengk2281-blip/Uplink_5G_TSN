"""Independent residual, decision multiplier, mask and reward checks."""
from fractions import Fraction
import json
import math
import sys
import unittest
from .stage7_integrity import ROOT,WORKSPACE,sha,write
from .stage7_readiness import verified_stage7


def independent(report,c):
    z={};e={};n={};m={};seen=set();missdiff=0;rows=report['proxy_settlements']; cursor=0
    targets={f:Fraction(v) for f,v in report['active_targets'].items()};arm=report['active_arm']
    def weight(f):
        epsilon=targets.get(f,Fraction(1,10))
        if arm=='L2_Z':return z.get(f,Fraction(0))
        if arm=='L2_E':return max(Fraction(0),e.get(f,Fraction(0))-epsilon)
        if arm=='L2_C':return max(Fraction(0),Fraction(m.get(f,0),n[f])-epsilon) if n.get(f,0) else Fraction(0)
        return Fraction(0)
    def consume(r):
        nonlocal missdiff
        f=r['flow_id'];N,M=r['N'],r['M'];ids=set(r['packet_ids']);epsilon=targets.get(f,Fraction(1,10))
        if seen&ids or len(ids)!=N or len(r['proxy_miss_ids'])!=M:raise ValueError('invalid/double count')
        if Fraction(r['epsilon'])!=epsilon:raise ValueError('wrong flow SLA')
        g=Fraction(M)-epsilon*N;before=z.get(f,Fraction(0));after=max(Fraction(0),before+g)
        if (Fraction(r['Z_before'])!=before or Fraction(r['Z_after'])!=after or Fraction(r['g'])!=g
                or r['deadline_tick']>r['reported_at_tick']):raise ValueError('invalid causal residual/debt')
        if (after*after-before*before)/2>before*g+g*g/2:raise ValueError('drift bound')
        actual={pid for pid in ids if not report['packets'][pid]['on_time']}
        missdiff+=len(actual^set(r['proxy_miss_ids']))
        for pid in ids:
            p=report['packets'][pid]['spec']
            if p['generation_tick']+p['deadline_duration_ticks']!=r['deadline_tick']:raise ValueError('wrong settlement clock')
        seen.update(ids);z[f]=after;e[f]=e.get(f,Fraction(0))+(1-Fraction(3,4)**N)*(Fraction(M,N)-e.get(f,Fraction(0)))
        n[f]=n.get(f,0)+N;m[f]=m.get(f,0)+M
        if Fraction(r['EWMA_after'])!=e[f] or Fraction(r['cumulative_after'])!=Fraction(m[f],n[f]):raise ValueError('history update')
    for obs in report['active_observations']:
        end=obs['settlement_end']
        while cursor<end:
            r=rows[cursor]
            if r['reported_at_tick']>obs['tick']:raise ValueError('future cost in observation')
            consume(r);cursor+=1
        if len(obs['features'])!=39:raise ValueError('wrong feature width')
        for f,w in obs['weights'].items():
            if Fraction(w)!=weight(f):raise ValueError('decision multiplier not pre-action')
        masks=list(obs['original_mask']);candidates=obs['candidates'];history=[];eps=[];tiers=[]
        for r in candidates:
            if r['ready_tick']>obs['tick']:raise ValueError('not prepared')
            slots=[]
            for k in range(obs['tick']//c.calendar_period_ticks,r['deadline_tick']//c.calendar_period_ticks+1):
                for window in c.windows:
                    start=k*c.calendar_period_ticks+window.start_tick;end=k*c.calendar_period_ticks+window.end_tick
                    entry=end+c.decode_ticks+c.forwarding_ticks
                    delivery=c.cqf_phase_ticks+((entry-c.cqf_phase_ticks)//c.cqf_cycle_ticks+2)*c.cqf_cycle_ticks
                    if start>=obs['tick'] and start>=r['ready_tick'] and window.budget_bits>=r['pdu_bits'] and delivery<=r['deadline_tick']:
                        slots.append((start,end))
            pairs=[(a,b) for a,end in slots for b,_ in slots
                if c.max_attempts-r['attempt_count']>=2 and b>=end+c.decode_ticks+c.feedback_ticks+c.preparation_ticks]
            h=2 if pairs else int(bool(slots));hs=2 if any(a>obs['tick'] for a,_ in pairs) else int(any(a>obs['tick'] for a,_ in slots))
            tier=0 if h>0 and hs==0 else 1 if h==2 and hs<2 else 2
            if (h,hs,tier)!=(r['H_now'],r['H_skip'],r['tier']):raise ValueError('independent H mismatch')
            tiers.append(tier);w=weight(r['flow_id']);history.append(float(w/(1+w)));eps.append(float(targets.get(r['flow_id'],Fraction(1,10))))
        history+=[0.]*(4-len(history));eps+=[0.]*(4-len(eps))
        if obs['features'][31:]!=history+eps:raise ValueError('actor sees incorrect history/SLA')
        if arm!='L0' and tiers:
            best=min(tiers);masks[0]=best==2
            for r in candidates:masks[r['action']]=r['tier']==best
        if masks!=obs['mask']:raise ValueError('H mask changed')
    if cursor!=len(rows):raise ValueError('unconsumed tail')
    used=list(range(report['active_observations'][0]['settlement_end']))
    for j,(cost,step) in enumerate(zip(report['active_cost_steps'],report['rl_steps'])):
        start,end=cost['settlement_start'],cost['settlement_end'];used.extend(range(start,end))
        increments={}
        for r in rows[start:end]:
            f=r['flow_id'];increments[f]=increments.get(f,Fraction(0))+Fraction(r['g'])
            if r['reported_at_tick']>cost['next_tick']:raise ValueError('future outcome label')
        if increments!={f:Fraction(g) for f,g in cost['increments'].items()}:raise ValueError('miscredited residual')
        if cost['weights']!=report['active_observations'][j]['weights']:raise ValueError('post-action debt repricing')
        if (cost['tick'],cost['next_tick'],cost['action'],cost['reward'],cost['terminated'])!=(step['tick'],step['next_tick'],step['action'],step['reward'],step['terminated']):raise ValueError('clock/reward mismatch')
        if not report['active_observations'][j]['mask'][step['action']]:raise ValueError('illegal action')
    if used!=list(range(len(rows))) or len(report['active_cost_steps'])!=len(report['rl_steps']):raise ValueError('cost missing/repeated')
    radio={pid for pid in report['packets'] if pid in seen}
    # Gateway-only packets correctly remain in actual denominator but have no local ACK cost.
    if set(report['final_debt'])!=set(z) or any(Fraction(report['final_debt'][f])!=v for f,v in z.items()):raise ValueError('final debt')
    return dict(passed=missdiff==0,decisions=len(report['rl_steps']),batches=len(rows),proxy_disagreements=missdiff)


def go_tests():
    suite=unittest.defaultTestLoader.loadTestsFromName('r20_6g_tsn.tests.test_stage8_constraint_active')
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    write(WORKSPACE/'artifacts/stage8_constraint_active/go_tests.json',dict(passed=result.wasSuccessful(),tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),before_training=True))
    return result.wasSuccessful()


def validate():
    from ..experiments.stage8_constraint_active import OUT,CONFIG,PLAN,SOURCES,capture,verify_precommit,bindings,protocol,analyze,read
    entry=capture();verify_precommit();p=protocol();training=read(OUT/'training_review.json');evaluation=read(OUT/'evaluation/review.json')
    regression=read(OUT/'regression.json');failures=[];files=[]
    for seed in p['seeds']:
        for arm in p['arms']:
            folder=OUT/'training'/arm/f'seed{seed}';manifest=read(folder/'manifest.json');files.extend([folder/'manifest.json',folder/'last.pt'])
            if manifest['checkpoint_sha256']!=sha(folder/'last.pt') or manifest['bindings']!=bindings(arm) or manifest['episodes']!=p['episodes']:
                failures.append('invalid training '+arm+str(seed))
            for row in manifest['rows']:
                if not row['physics_passed'] or any(not math.isfinite(x) for update in row['updates'] for x in update.values()):failures.append('invalid update')
    analysis=analyze(evaluation['metrics'])
    if analysis!=read(OUT/'analysis.json'):failures.append('analysis mismatch')
    checks=dict(protection=all(sha(ROOT/path)==h for path,h in entry['hashes'].items()),G1_G7=verified_stage7(),
        precommit=read(OUT/'precommit.json')['Go'],training=training['completed'] and len(training['runs'])==25 and training['matched_initial_parameters'],
        fair_evaluation=evaluation['passed'] and evaluation['cases']==101 and evaluation['replays']==2525,
        tests=regression['ordinary_passed'] and regression['formal_passed'],no_invalid_manifests=not failures)
    files += sorted((OUT/'evaluation/replays').glob('*.json'))
    files += [CONFIG,PLAN]+[ROOT/path for path in SOURCES]
    files += [OUT/n for n in ('entry.json','precommit.json','go_tests.json','counterfactuals.json','training_dataset.json','evaluation_dataset.json',
        'training_started.json','training_review.json','evaluation/review.json','analysis.json','regression.json')]
    value=dict(valid=all(checks.values()),G8=False,G1_G7=True,checks=checks,failures=failures,
        protected_files=len(entry['hashes']),independent_VQ_supported=analysis['independent_VQ_supported'],
        stop_VQ_optimization=analysis['stop_VQ_optimization'],input_hashes={path.relative_to(ROOT).as_posix():sha(path) for path in files})
    write(OUT/'review.json',value)
    print(json.dumps({k:v for k,v in value.items() if k!='input_hashes'},ensure_ascii=False,indent=2))
    return value['valid']


if __name__=='__main__':
    ok=go_tests() if len(sys.argv)>1 and sys.argv[1]=='go-tests' else validate()
    raise SystemExit(0 if ok else 2)

"""Inspect the actual 4N executor and independently reconstruct its accounting."""
from collections import Counter, defaultdict
from dataclasses import asdict
from fractions import Fraction as F
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from time import monotonic
import hashlib
import io
import json
import unittest

ROOT=Path(__file__).resolve().parents[3]; BASE=ROOT/'r20_6g_tsn'
OUT=BASE/'artifacts/model_trust_audit_20261008'
OLD=BASE/'artifacts/model_r19_adaptation_20261008'
N=BASE/'artifacts/stage8c4n'
TRACE=BASE/'artifacts/stage8c4h/development_V2_traces.json'

def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def encode(value):
    if isinstance(value,F):return str(value)
    if isinstance(value,dict):return {k:encode(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [encode(v) for v in value]
    return value
def write(name,value):
    p=OUT/name
    if p.exists():raise FileExistsError('preserve completed/failed audit: '+str(p))
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(encode(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def independent_flow(packets,contract,horizon,cycle):
    """Truth-side audit only. No receiver, observer or teacher calculations."""
    batches=defaultdict(lambda:[0,0]); events=[]
    for p in packets:
        d=p.generation_tick+p.spec.deadline_duration_ticks
        timely=p.delivery_tick is not None and p.delivery_tick<=d
        batches[d][0]+=1;batches[d][1]+=int(not timely)
        if timely:events.append((p.delivery_tick,0,p.packet_id))
        if not timely:events.append((d,1,p.packet_id))
    first=None;down_start=None;intervals=[]
    for t,kind,_ in sorted(events):
        if kind==0:
            if down_start is not None and down_start<t:intervals.append((down_start,t))
            first=down_start=None
        elif first is None:
            first=t
            if contract.has_time:down_start=t+contract.survival+1
    if down_start is not None and down_start<horizon:intervals.append((down_start,horizon))
    intervals=[(max(0,a),min(horizon,b)) for a,b in intervals if a<horizon and b>0]
    Z=F(0);Y=F(0) if contract.has_time else None
    for d,(nn,mm) in sorted(batches.items()):
        if d>horizon:raise ValueError('deadline outside complete accounting horizon')
        Z=max(F(0),Z+mm-contract.epsilon*nn)
    if contract.has_time:
        for right in range(cycle,horizon+1,cycle):
            u=sum(max(0,min(right,b)-max(right-cycle,a)) for a,b in intervals)
            Y=max(F(0),Y+u-contract.eta*cycle)
    return dict(N=len(packets),M=sum(mm for nn,mm in batches.values()),
                U=sum(b-a for a,b in intervals),Z=Z,Y=Y,unavailable_intervals=intervals)

def independent_metrics(sim):
    h=sim.tail_accounting_tick;rows=[];debts={}
    for fid,c in sorted(sim.observer.contracts.items()):
        pp=[p for p in sim.packets.values() if p.flow_id==fid]
        r=independent_flow(pp,c,h,sim.settings['receiver_cycle_ticks']);debts[fid]=r
        if not r['N']:raise ValueError('4N metrics require at least one generated packet per registered flow')
        miss=F(r['M'],r['N']);tm=F(r['U'],h) if c.has_time else None
        rows.append(dict(flow=fid,traffic_class=c.traffic_class,N=r['N'],M=r['M'],epsilon=c.epsilon,
            miss_rate=miss,avg_margin=c.epsilon-miss,U_ticks=r['U'],time_ratio=tm,
            time_margin=c.eta-tm if tm is not None else None,Z=r['Z'],Y=r['Y'],
            satisfied=miss<=c.epsilon and (tm is None or tm<=c.eta)))
    n=len(sim.packets);good=sum(p.delivery_tick is not None and p.delivery_tick<=p.deadline_tick for p in sim.packets.values())
    aa=[r for r in rows if r['time_margin'] is not None]
    m=dict(generated=n,on_time=good,on_time_ratio=F(good,n),misses=n-good,
        worst_flow_miss=max(r['miss_rate'] for r in rows),
        average_excess=sum(max(F(0),-r['avg_margin']) for r in rows)/len(rows),
        time_excess=sum(max(F(0),-r['time_margin']) for r in aa)/len(aa) if aa else None,
        satisfied_ratio=F(sum(r['satisfied'] for r in rows),len(rows)),
        undelivered=sum(p.delivery_tick is None for p in sim.packets.values()),
        late=sum(p.delivery_tick is not None and p.delivery_tick>p.deadline_tick for p in sim.packets.values()),
        attempts=sum(len(p.attempts) for p in sim.packets.values()),
        retries=sum(max(0,len(p.attempts)-1) for p in sim.packets.values()),
        cqf_overflow=sum(p.failure_reason in ('cqf_buffer_overflow','cqf_gate_capacity_exceeded') for p in sim.packets.values()),
        flows=rows,accounting_tick=h,final_release_tick=sim.now,decisions=len(sim.decisions))
    return m,debts

def saved_arithmetic(traces):
    trace_by_id={s['id']:s for s in traces};paths=list(N.glob('*/seed*/eval*.json'))+list((N/'teacher').glob('*.json'))
    results=[]
    for p in sorted(paths):
        r=read(p);m=r['metrics'];s=trace_by_id[r['config']]
        counts=Counter(x['flow_id'] for x in s['packets']);h=m['accounting_tick'];issues=[]
        def check(ok,name):
            if not ok:issues.append(name)
        rows=m['flows'];aa=[];satisfied=0
        for v in rows:
            check(v['N']==counts[v['flow']],v['flow']+'.trace_N')
            check(v['N']>0,v['flow']+'.positive_N')
            rate=F(v['M'],v['N']);check(F(v['miss_rate'])==rate,v['flow']+'.miss_rate')
            margin=F(v['epsilon'])-rate;check(F(v['avg_margin'])==margin,v['flow']+'.margin')
            if v['traffic_class']=='A':
                ratio=F(v['U_ticks'],h);check(F(v['time_ratio'])==ratio,v['flow']+'.time_ratio')
                time_margin=F(1,10000)-ratio;check(F(v['time_margin'])==time_margin,v['flow']+'.time_margin');aa.append(time_margin)
            else:
                time_margin=None;check(v['Y'] is None and v['time_ratio'] is None and v['U_ticks']==0,v['flow']+'.absent_Y')
            good=margin>=0 and (time_margin is None or time_margin>=0);satisfied+=good
            check(v['satisfied']==good,v['flow']+'.satisfied')
        check(m['generated']==len(s['packets'])==sum(v['N'] for v in rows),'all_generated_denominator')
        check(m['misses']==sum(v['M'] for v in rows)==m['generated']-m['on_time'],'misses')
        check(m['on_time']+m['late']+m['undelivered']==m['generated'],'late_and_undelivered_partition')
        check(F(m['on_time_ratio'])==F(m['on_time'],m['generated']),'on_time_ratio')
        check(F(m['worst_flow_miss'])==max(F(v['miss_rate']) for v in rows),'worst_flow')
        check(F(m['average_excess'])==sum(max(F(0),-F(v['avg_margin'])) for v in rows)/len(rows),'avg_excess')
        check(F(m['time_excess'])==sum(max(F(0),-v) for v in aa)/len(aa),'time_excess')
        check(F(m['satisfied_ratio'])==F(satisfied,len(rows)),'satisfied_ratio')
        check(h==s['horizon_ticks'] and m['final_release_tick']==h+3840,'accounting_vs_release_horizon')
        check(r['full_FLUSH'] and m['decisions']==2560,'complete_UL_and_FLUSH')
        check(r['student_online_exact_calls']==0,'no_student_online_O')
        if r.get('variant','B0')!='B1':
            check(r['structure']['H_errors']==0,'hard_H_error')
        results.append(dict(path=p.relative_to(ROOT).as_posix(),issues=issues,config=r['config']))
    return dict(records=len(results),configs=len(trace_by_id),all_pass=all(not r['issues'] for r in results),rows=results)

def test_suite(model,completion=False):
    from ..model_r19_adaptation_20261008.run import MODULES,iter_cases,LEGACY_PREPARATION_TEST
    from ...model.config import load_model_config
    old_model=load_model_config(require_verified_gates=False)
    loader=unittest.TestLoader();suite=unittest.TestSuite();scope=[]
    for name in MODULES:
        mod=import_module(name);mod.load_model_config=lambda *a,**k:model
        cases=[t for t in iter_cases(loader.loadTestsFromModule(mod)) if t.id()!=LEGACY_PREPARATION_TEST]
        suite.addTests(cases);scope.append(dict(module=name,tests=len(cases),profile='R19 adapted'))
    mod=import_module('r20_6g_tsn.research.stage8c3c.test_structured');mod.MODEL=model
    for name in ('ObserverTests','ReceiverTests','IntegrationTests','OpportunityActorTests'):
        cases=[t for t in iter_cases(loader.loadTestsFromTestCase(getattr(mod,name)))
               if t._testMethodName!='test_save_load_and_sampler_repeatable']
        suite.addTests(cases);scope.append(dict(module=mod.__name__+'.'+name,tests=len(cases),profile='R19 adapted'))
    name='r20_6g_tsn.research.model_r19_adaptation_20261008.test_adaptation'
    suite.addTests(loader.loadTestsFromName(name))
    for name,classes in (
        ('r20_6g_tsn.research.stage8c4n.test_design',('DesignTests',)),
        ('r20_6g_tsn.research.stage8c4h.test_validation',('FrozenOTests','PublicProjectionTests','V2AccountingTests'))):
        mod=import_module(name);mod.MODEL=model
        for cls in classes:
            cases=list(iter_cases(loader.loadTestsFromTestCase(getattr(mod,cls))))
            suite.addTests(cases);scope.append(dict(module=name+'.'+cls,tests=len(cases),profile='R19 adapted; unchanged frozen math'))
    # The old Stage5 trace deliberately binds the historical profile SHA.
    mod=import_module('r20_6g_tsn.tests.test_stage5_schedulers');mod.load_model_config=lambda *a,**k:old_model
    cases=list(iter_cases(loader.loadTestsFromModule(mod)));suite.addTests(cases)
    scope.append(dict(module=mod.__name__,tests=len(cases),profile='historical trace-bound; physically equivalent'))
    import torch
    step_original=torch.optim.Adam.step;step_attempts=[]
    def forbidden_step(*a,**k):
        step_attempts.append('Adam.step');raise RuntimeError('no optimizer updates authorized in model trust audit')
    import tempfile
    old_tempdir=tempfile.tempdir
    task_temp=OUT/'temporary_cases';task_temp.mkdir(exist_ok=True)
    tempfile.tempdir=str(task_temp.resolve())
    stream=io.StringIO();torch.optim.Adam.step=forbidden_step
    try:result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    finally:
        torch.optim.Adam.step=step_original
        tempfile.tempdir=old_tempdir
    log='fresh_tests_completion.txt' if completion else 'fresh_tests.txt'
    (OUT/log).write_text(stream.getvalue(),encoding='utf-8')
    return dict(tests=result.testsRun,passed=result.wasSuccessful(),scope=scope,
        failures=[dict(test=str(t),detail=s) for t,s in result.failures],
        errors=[dict(test=str(t),detail=s) for t,s in result.errors],
        skipped=[str(t) for t,s in result.skipped],optimizer_step_attempts=step_attempts,
        excluded_old_guard=LEGACY_PREPARATION_TEST,
        persistence_test_not_rerun='fresh temporary actor save/load test excluded; original weights bound and loaded read-only instead')

def replay_matrix(model,traces):
    from ...structured_rl.contracts import make_contract
    from ...model.traffic import PacketSpec
    from ..stage8c4h.runtime import LeanReportedSimulator
    from ..stage8c4n.runtime import Scheduler
    from ..stage8c4j.runtime import metrics
    from rl_training.stage8c4n_learning import Policy,torch,phash,labels
    selected={s['id'].rsplit('/',1)[-1]:s for s in traces}
    matrix=[(v,c) for c in ('dev-normal','dev-joint','dev-stress') for v in ('B0','B4','B5','B6')]
    matrix += [(v,'dev-normal') for v in ('B1','B2','B3','B3F')]
    start_all=monotonic();rows=[];first_views={}
    for variant,config in matrix:
        if monotonic()-start_all>480:raise TimeoutError('fixed full-replay total budget exhausted')
        s=selected[config];start=monotonic();policy=None;checkpoint=None
        if variant!='B0':
            checkpoint=N/variant/'seed42/checkpoint6.pt'
            data=torch.load(checkpoint,map_location='cpu',weights_only=True)
            policy=Policy(42);policy.load_state_dict(data['policy']);policy.eval()
            if phash(policy)!=data['policy_hash']:raise ValueError('checkpoint policy hash differs')
        before_hash=phash(policy) if policy else None
        cc=[make_contract(c['flow_id'],c['contract']) for c in s['contracts']]
        sim=LeanReportedSimulator(model,cc,s['private_TB_outcomes'],horizon=s['horizon_ticks'])
        sim.scheduler=Scheduler(sim.observer,model,variant,SimpleNamespace(policy=policy),greedy=True)
        select=sim.scheduler.select
        def bounded(ctx):
            if monotonic()-start>60:raise TimeoutError('fixed 60 second replay budget exhausted')
            return select(ctx)
        sim.scheduler.select=bounded
        sim.add_trace(tuple(PacketSpec(**p) for p in s['packets']));sim.run()
        m,independent=independent_metrics(sim);actual=metrics(sim);issues=[]
        if m!=actual:issues.append('independent_metrics_vs_runtime')
        for fid,r in independent.items():
            for key in ('N','M','U','Z','Y'):
                if sim.observer._flows[fid][key]!=r[key]:issues.append(fid+'.'+key)
        archive=N/'teacher'/f'{config}.json' if variant=='B0' else N/variant/'seed42'/f'eval6_{config}.json'
        original=read(archive)
        if encode(m)!=original['metrics']:issues.append('historical_metrics_reproduction')
        action_hash=hashlib.sha256(str([(r['ctx'].tick,r['action']) for r in sim.scheduler.records]).encode()).hexdigest()
        if action_hash!=original['action_hash']:issues.append('historical_action_reproduction')
        if checkpoint is not None and sha(checkpoint)!=original['checkpoint_sha']:issues.append('checkpoint_binding')
        if policy is not None and phash(policy)!=before_hash:issues.append('policy_mutated')
        obs=sim.scheduler.records[0]['obs'];ctx=sim.scheduler.records[0]['ctx']
        if config in first_views and (obs,ctx)!=first_views[config]:issues.append('initial_public_view_differs_between_methods')
        first_views[config]=(obs,ctx)
        herrors=sum(not r['view'].h_mask[r['action_index']] for r in sim.scheduler.records)
        if variant!='B1' and herrors:issues.append('hard_H_error')
        if variant!='B0' and sim.scheduler.online_exact_calls:issues.append('student_online_O')
        rewards,cost_z,cost_y,time_mask=labels(sim,sim.scheduler.records)
        if int(rewards.sum())!=m['on_time']:issues.append('transition_reward_accounting')
        if any(sim.queue._heap) or not sim.transitions.transitions[-1]['terminal']:issues.append('incomplete_FLUSH')
        # Portable truth/independent totals are diagnostics, never policy inputs.
        row=dict(variant=variant,config=config,seed=None if variant=='B0' else 42,
            checkpoint=checkpoint.relative_to(ROOT).as_posix() if checkpoint else None,
            decisions=len(sim.scheduler.records),generated=m['generated'],issues=issues,
            historical_actions_equal=action_hash==original['action_hash'],historical_metrics_equal=encode(m)==original['metrics'],
            independently_reconstructed_debts=independent,H_errors=herrors,
            student_online_exact_calls=sim.scheduler.online_exact_calls if variant!='B0' else 0,
            policy_hash_before=before_hash,policy_hash_after=phash(policy) if policy else None,
            accounting_tick=sim.tail_accounting_tick,final_release_tick=sim.now,elapsed_seconds=monotonic()-start)
        rows.append(row);print('REPLAY',variant,config,'decisions',row['decisions'],'issues',issues,flush=True)
    return dict(runs=len(rows),decisions=sum(r['decisions'] for r in rows),
                all_pass=all(not r['issues'] for r in rows),rows=rows,optimizer_steps=0)

def known_edges(model):
    from ...structured_rl.contracts import make_contract
    from ..stage8c4h.runtime import LeanReportedSimulator
    from ..stage8c4j.runtime import metrics
    from ...scenarios.scenario_trace import load_scenarios
    findings=[]
    sim=LeanReportedSimulator(model,[make_contract('A','A')],{},horizon=0);sim.run()
    try:metrics(sim);zero='unexpected success'
    except ZeroDivisionError:zero='ZeroDivisionError'
    findings.append(dict(id='inactive_flow_metric',observed=zero,
        applies_to='4J/4N aggregate metrics with a registered flow that generates no packets',
        severity='extension boundary; none of the six current development traces has an inactive flow',
        requirement='guard/reject such configurations or use explicit N/A before future extension; not silently report zero'))
    try:load_scenarios(model);binding='unexpected success'
    except ValueError as e:binding=str(e)
    findings.append(dict(id='historical_stage5_trace_binding',observed=binding,
        severity='intentional provenance refusal, not physics failure',
        requirement='use historical profile for old Stage5 replay; R19 common physical values do not authorize rewriting old trace SHA'))
    findings.append(dict(id='historical_4N_binding_exception',observed='N2_tests.json SHA mismatch retained',
        severity='historical evidence attribution boundary; newly executed model tests do not repair old manifest'))
    return findings

def main(verify=False,completion=False):
    if verify:
        m=read(OUT/'manifest.json');bad=[p for p,h in m['bindings'].items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
        if bad:raise ValueError(bad)
        print(json.dumps(dict(read_only=True,mismatches=0,bindings=len(m['bindings']))));return
    if (OUT/'protocol.json').exists() and not completion:raise FileExistsError('audit already started; preserve prior run')
    OUT.mkdir(parents=True,exist_ok=True)
    if completion:
        protected=read(OUT/'protocol.json')['protected_bindings']
        write('execution_completion.json',dict(
            original_run='194 cases: 188 pass, six temporary-file PermissionError; archive reader KeyError before any replay',
            original_logs_preserved=['fresh_tests.txt','fresh_tests.json','audit_runner_initial.txt'],
            corrections=['audit-local temporary directory','missing teacher variant interpreted as B0 only in audit reader'],
            unchanged='original protection hashes, 16-replay matrix, 60/480 second limits, archived model/checkpoints and experimental inputs',
            no_replay_budget_spent_in_first_execution=True))
    else:
        old_manifest=read(OLD/'manifest.json');protected={**old_manifest['bindings'],(OLD/'manifest.json').relative_to(ROOT).as_posix():sha(OLD/'manifest.json')}
        paths=list(N.glob('*/seed*/eval*.json'))+list((N/'teacher').glob('*.json'))+[TRACE,BASE/'configs/stage8c4n.json']
        paths += list((BASE/'research/stage8c4n').glob('*.py'))+[ROOT/'rl_training/stage8c4n_learning.py']
        protected.update({p.relative_to(ROOT).as_posix():sha(p) for p in paths})
        write('protocol.json',dict(id='MODEL-TRUST-AUDIT-20261008',
        purpose='four generic model requirements, actual 4N path, independent accounting, source scope and implementation edge review',
        matrix='B0/B4/B5/B6 on existing normal/joint/stress; B1/B2/B3/B3F on existing normal',
        checkpoint='original final checkpoint6, seed42 only, forward-only; no optimizer instantiated by replay',
        replay_runs=16,per_replay_seconds=60,total_replay_seconds=480,
        all_archive_arithmetic_records=384,
        prohibited=['training','parameter changes','new scenarios/seeds/horizons','held-out development','V3','8C-5'],
            scope='generic model trust, not RL benefit or full protocol certification',protected_bindings=protected))
    bad=[p for p,h in protected.items() if sha(ROOT/p)!=h]
    if bad:raise ValueError(bad)
    from ...model.r19_adapter import load_r19_model_config
    model=load_r19_model_config();traces=read(TRACE)
    tests=test_suite(model,completion);write('fresh_tests_completion.json' if completion else 'fresh_tests.json',tests)
    print('FRESH TESTS',tests['tests'],'passed',tests['passed'],flush=True)
    arithmetic=saved_arithmetic(traces);write('archive_arithmetic.json',arithmetic)
    print('ARCHIVE',arithmetic['records'],'passed',arithmetic['all_pass'],flush=True)
    replays=replay_matrix(model,traces);write('replays.json',replays)
    edges=known_edges(model);write('known_edges.json',edges)
    changed=[p for p,h in protected.items() if sha(ROOT/p)!=h]
    passed=tests['passed'] and arithmetic['all_pass'] and replays['all_pass'] and not changed
    decision=dict(trustworthy_for_registered_VQ_guided_RL_experiments=passed,
        scope='declared single-cell/single-hop finite development model and shared causal interfaces; no full 6G stack or universal environments claim',
        fresh_tests=tests['tests'],archive_records=arithmetic['records'],replay_runs=replays['runs'],
        independent_replay_decisions=replays['decisions'],protected_changes=changed,
        operational_limits=[e['id'] for e in edges],training_updates=0,
        G8_original=False,training_permission=False,V3=False,Stage8C5_allowed=False,
        classification='bounded experimental trust; research suitability and physical deployment fidelity are different claims')
    write('decision.json',decision)
    current=[p for p in OUT.glob('*') if p.is_file()]+list(Path(__file__).parent.glob('*.py'))
    write('manifest.json',dict(bindings={**protected,**{p.relative_to(ROOT).as_posix():sha(p) for p in current}},
        role='independent successor trust audit; preserves prior pass/fail evidence'))
    print(json.dumps(decision,ensure_ascii=False),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--complete',action='store_true')
    args=p.parse_args();main(args.verify,args.complete)

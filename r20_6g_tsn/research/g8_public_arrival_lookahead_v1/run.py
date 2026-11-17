from dataclasses import asdict
from fractions import Fraction as F
from pathlib import Path
from time import monotonic, perf_counter_ns
from unittest.mock import patch
import sys
import numpy as np
from .model import Lookahead, history_packets, choose_action
from ..g8_public_contract_rule_v1 import run as engine
from ..g8_time_control_audit_v1.run import OUT as ROOTS
from ..g8_time_control_audit_v1.review_v1_1 import load_intervention
from ..g8_continuation_attribution_v1.close import OUT as PARENT
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha, plain
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_legal_choice_review_v1.run import from_packets
from ..stage8c4n.structure import safety
from ...model.config import load_model_config
from ...baselines.base_scheduler import choose

PRE=BASE/'artifacts/g8_public_arrival_lookahead_preflight_v1'
PROBE=BASE/'artifacts/g8_public_arrival_lookahead_probe_v1'
OUT=BASE/'artifacts/g8_public_arrival_lookahead_continuous_v1'
PROTO=BASE/'docs/G8_PUBLIC_ARRIVAL_LOOKAHEAD_V1_PROTOCOL.md'
MODES={'C4':(4,False),'A4':(4,True),'C8':(8,False),'A8':(8,True)}


def bindings(parent):
    frozen=dict(read(parent/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (parent/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    return frozen


def past_metadata(trace,obs,model):
    cc={v.contract.flow_id:v.contract for v in obs.flows}
    return sorted([dict(packet_id=p['packet_id'],flow_id=p['flow'],generation=p['generation'],
        deadline=p['deadline'],ready=p['generation']+model.preparation_ticks,payload=cc[p['flow']].payload)
        for p in trace['packet_outcomes'] if p['generation']<=obs.tick],key=lambda p:(p['generation'],p['packet_id']))


def evaluate(model,obs,ctx,history,mode,keep_laws=False):
    begin=perf_counter_ns();depth,arrivals=MODES[mode]
    problem=Lookahead(model,obs,ctx,history,depth,arrivals)
    vectors=problem.calculate(keep_laws=keep_laws)
    action=None if keep_laws else choose_action(problem,vectors,ctx)
    return problem,vectors,action,perf_counter_ns()-begin


def exact_values(tr):return from_packets(tr['packet_outcomes'],tr['metrics'])


def summarize(a,b):
    result={}
    for key in engine.KEYS:
        delta=[y[key]-x[key] for x,y in zip(a,b)]
        result[key]=dict(baseline_mean=float(sum(x[key] for x in a)/len(a)),
            candidate_mean=float(sum(x[key] for x in b)/len(b)),delta_mean=float(sum(delta)/len(delta)),
            positive=sum(v>0 for v in delta),negative=sum(v<0 for v in delta),equal=sum(v==0 for v in delta))
    costs=('business_J','average_excess','worst_flow_miss');benefits=('on_time_ratio','satisfied_ratio')
    result['joint_mean']=result['time_excess']['delta_mean']<0 and all(result[k]['delta_mean']<=0 for k in costs) \
        and all(result[k]['delta_mean']>=0 for k in benefits)
    result['all_metrics_nonworse']=all(result[k]['delta_mean']<=0 for k in (*costs,'time_excess')) \
        and all(result[k]['delta_mean']>=0 for k in benefits)
    result['sample_path_joint']=sum(y['time_excess']<x['time_excess']
        and all(y[k]<=x[k] for k in costs) and all(y[k]>=x[k] for k in benefits) for x,y in zip(a,b))
    return result


def preflight():
    assert not PRE.exists();frozen=bindings(PARENT);write(PRE/'entry.json',dict(bindings=frozen,new_training=False,G8_original=False))
    start=monotonic()
    try:
        roots=read(ROOTS/'public_roots.json');model=load_model_config(require_verified_gates=False);inputs=[];results=[]
        for p,rr in roots.items():
            for i,r in enumerate(rr):
                if r is None:continue
                obs,ctx=restore(r['observation'],r['context'])
                old=read(engine.OUT/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json')
                history=past_metadata(old,obs,model)
                inputs.append(dict(world=p,tape=i,index=r['index'],observation=r['observation'],context=r['context'],history=history))
                for mode in MODES:
                    problem,laws,_,elapsed=evaluate(model,obs,ctx,history,mode,keep_laws=True)
                    assert all(sum(w for w,_,_ in law)==1 for law in laws)
                    if mode=='C4':
                        raw=old['actions'][r['index']]['distribution']
                        assert engine.rational(laws)==raw['leaves']
                        other,vectors,action,_=evaluate(model,obs,ctx,history,mode)
                        assert [str(v[0]+v[1]) for v in vectors]==old['actions'][r['index']]['expected_cohort_costs']
                        assert action==r['old_action']
                    results.append(dict(world=p,tape=i,mode=mode,end=problem.end,depth=problem.depth,
                        forecasts=problem.forecasts,forecast_sources=problem.forecast_sources,nodes=problem.calls,
                        terminal_laws=engine.rational(laws),elapsed_ns=elapsed))
        assert len(inputs)==24 and len(results)==96
        write(PRE/'public_inputs.json',inputs);write(PRE/'cases.json',results)
        write(PRE/'decision.json',dict(passed=True,causal_roots=24,complete_distributions=96,
            C4_all_actions_match_prior=True,no_future_outcomes_as_inputs=True,
            seconds=monotonic()-start,G8_original=False))
        print(read(PRE/'decision.json'),flush=True)
    except BaseException as exc:write(PRE/'failure.json',dict(error=repr(exc)));raise
    finally:seal(PRE,frozen)


def probe():
    assert not PROBE.exists() and read(PRE/'decision.json')['passed'];frozen=bindings(PRE)
    write(PROBE/'entry.json',dict(bindings=frozen,primary='A8',new_executions=0,new_training=False,G8_original=False))
    start=monotonic()
    try:
        model=load_model_config(require_verified_gates=False);inputs=read(PRE/'public_inputs.json');selections=[]
        for r in inputs:
            obs,ctx=restore(r['observation'],r['context'])
            for mode in MODES:
                problem,vectors,action,elapsed=evaluate(model,obs,ctx,r['history'],mode)
                selections.append(dict(world=r['world'],tape=r['tape'],mode=mode,action=action,
                    actions=problem.view.actions,legal=problem.view.h_mask,expected_vectors=engine.rational(vectors),
                    forecasts=problem.forecasts,forecast_sources=problem.forecast_sources,end=problem.end,
                    nodes=problem.calls,elapsed_ns=elapsed))
        write(PROBE/'selections.json',selections)
        write(PROBE/'selection_freeze.json',dict(sha256=sha(PROBE/'selections.json'),payoff_join_started=False,
            no_future_arrival_error_used_in_selection=True))
        # Join complete end-to-end outcomes only after all pure-model choices are frozen.
        roots=read(ROOTS/'public_roots.json');reports={};joined=[]
        for p in roots:
            baseline=[];candidates={mode:[] for mode in MODES}
            for i,root in enumerate(roots[p]):
                old=read(engine.OUT/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json');baseline.append(exact_values(old))
                for mode in MODES:
                    if root is None:new=old;action=None
                    else:
                        row=next(s for s in selections if (s['world'],s['tape'],s['mode'])==(p,i,mode));action=row['action']
                        assert action in (root['old_action'],root['target'])
                        new=old if action==root['old_action'] else load_intervention(p,i)
                    candidates[mode].append(exact_values(new));joined.append(dict(world=p,tape=i,mode=mode,
                        selected_action=action,metrics=engine.rational(candidates[mode][-1])))
            reports[p]={mode:dict(all=summarize(baseline,rows),first_half=summarize(baseline[:20],rows[:20]),
                second_half=summarize(baseline[20:],rows[20:])) for mode,rows in candidates.items()}
        write(PROBE/'joined_results.json',joined);write(PROBE/'analysis.json',reports)
        write(PROBE/'decision.json',dict(passed=True,primary='A8',choices_frozen_before_join=True,
            primary_joint_both_halves_p02=all(reports['1/5']['A8'][part]['joint_mean'] for part in ('all','first_half','second_half')),
            new_executions=0,only_first_action_changed=True,seconds=monotonic()-start,G8_original=False))
        print(read(PROBE/'decision.json'),flush=True)
        for p in reports:print(p,{m:reports[p][m]['all'] for m in MODES},flush=True)
    except BaseException as exc:write(PROBE/'failure.json',dict(error=repr(exc)));raise
    finally:seal(PROBE,frozen)


class Scheduler:
    name='causal arrival A8 fixed-EDF lookahead';complexity='exact eight-opportunity nominal distribution'
    def __init__(self,observer,nominal):self.observer,self.nominal=observer,nominal;self.rows=[]
    def select(self,ctx):
        begin=perf_counter_ns();obs=self.observer.refresh(ctx);observed=perf_counter_ns()-begin
        start=perf_counter_ns();view=safety(self.nominal,obs,ctx,use_dominance=False)
        legal=[a for a,ok in zip(view.actions,view.h_mask) if ok]
        problem=None;vectors=None;history=[]
        if len(legal)==1:action=legal[0]
        else:
            history=history_packets(self.observer.packets.values(),ctx.tick)
            problem,vectors,action,_=evaluate(self.nominal,obs,ctx,history,'A8')
        elapsed=perf_counter_ns()-start
        self.rows.append(dict(tick=ctx.tick,action=action,actions=view.actions,legal=view.h_mask,H=view.H,
            observation=engine.rational(asdict(obs)),context=engine.rational(asdict(ctx)),
            forecast_history=history,forecasts=problem.forecasts if problem else [],
            forecast_sources=problem.forecast_sources if problem else [],
            expected_vectors=engine.rational(vectors) if vectors else None,
            end=problem.end if problem else None,nodes=problem.calls if problem else 0,
            forecast_packet_count=len(problem.pp) if problem else 0,online_ns=elapsed,observation_ns=observed))
        return choose(ctx,next((p for p in ctx.candidates if p.packet_id==action),None),'causal A8')


def trial(tape,p):
    model=load_model_config(require_verified_gates=False);cc,pp=engine.public_scenario(tape)
    from dataclasses import replace
    sim=engine.LeanReportedSimulator(replace(model,tb_failure_probability=F(p)),cc,tape['private_TB_outcomes'],horizon=tape['horizon_ticks'])
    sim.observer.model=model;sim.scheduler=Scheduler(sim.observer,model);sim.add_trace(pp);start=monotonic()
    with (patch.object(engine.JointOpportunity,'calculate',side_effect=AssertionError('online reference access')),
          patch.object(engine.OptimizedJointOpportunity,'calculate',side_effect=AssertionError('online teacher access')),
          patch.object(engine.ExactOpportunity,'calculate',side_effect=AssertionError('online teacher access'))):sim.run()
    tr=dict(metrics=plain(engine.metrics(sim)),packet_outcomes=[dict(packet_id=q.packet_id,flow=q.flow_id,
        generation=q.generation_tick,deadline=q.deadline_tick,delivery=q.delivery_tick,on_time=q.on_time,
        delivered=q.delivered,failure_reason=q.failure_reason) for q in sim.packets.values()],
        actions=sim.scheduler.rows,full_FLUSH=True,decisions=len(sim.scheduler.rows),
        method='A8',nominal_probability='1/10',online_reference_calls=0,seconds=monotonic()-start)
    assert tr['decisions']==128 and sim.transitions.transitions[-1]['terminal'];exact_values(tr)
    return tr


def continuous():
    assert not OUT.exists() and read(PROBE/'decision.json')['passed'];frozen=bindings(PROBE)
    write(OUT/'entry.json',dict(bindings=frozen,primary='A8',tapes=40,probabilities=['1/10','1/5'],
        fixed_before_probe_results=True,new_training=False,G8_original=False))
    start=monotonic();executions=0
    try:
        bundles=read(engine.DRIFT/'private_tapes.json');reports={};times=[];querytimes=[];nodes=[]
        for p in ('1/10','1/5'):
            baseline=[];candidate=[]
            for i,bundle in enumerate(bundles):
                assert monotonic()-start<900,'registered abnormal wall protection'
                tr=trial(bundle['worlds'][p],p);executions+=1
                write(OUT/'runs'/p.replace('/','_')/f'tape{i}.json',tr)
                old=read(engine.OUT/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json')
                baseline.append(exact_values(old));candidate.append(exact_values(tr))
                times.extend(r['online_ns'] for r in tr['actions']);querytimes.extend(r['online_ns'] for r in tr['actions'] if r['nodes'])
                nodes.extend(r['nodes'] for r in tr['actions'] if r['nodes'])
                if (i+1)%5==0:print(dict(world=p,completed=i+1,executions=executions,seconds=monotonic()-start),flush=True)
            reports[p]=dict(all=summarize(baseline,candidate),first_half=summarize(baseline[:20],candidate[:20]),
                second_half=summarize(baseline[20:],candidate[20:]))
        write(OUT/'analysis.json',reports)
        stats=lambda v:dict(count=len(v),mean_ms=float(np.mean(v)/1e6),median_ms=float(np.median(v)/1e6),
            p95_ms=float(np.quantile(v,.95)/1e6),max_ms=max(v)/1e6)
        write(OUT/'online_cost.json',dict(all_decisions=stats(times),model_queries=stats(querytimes),
            model_nodes=dict(total=sum(nodes),maximum=max(nodes)),includes_history_and_forecast=True,
            excludes_observation_and_physical_execution=True,single_thread_CPU=True))
        passed=all(reports['1/5'][part]['joint_mean'] for part in ('all','first_half','second_half')) \
            and reports['1/10']['all']['all_metrics_nonworse']
        write(OUT/'decision.json',dict(execution_passed=True,complete_trajectories=executions,primary_joint_development_criterion=passed,
            independent_confirmation=False,new_training=False,seconds=monotonic()-start,G8_original=False))
        print(read(OUT/'decision.json'),flush=True);print(reports,flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc),complete_executions=executions));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':{'preflight':preflight,'probe':probe,'continuous':continuous}[sys.argv[1]]()

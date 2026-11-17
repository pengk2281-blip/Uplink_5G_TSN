"""Independent receiver replay of forecast laws and complete business audit."""
from collections import defaultdict, Counter
from fractions import Fraction as F
from pathlib import Path
from time import monotonic, perf_counter_ns
import numpy as np
from .model import Lookahead
from .run import PRE,PROBE,OUT as SOURCE,MODES,evaluate,past_metadata,exact_values,summarize,trial
from .run import ROOTS, load_intervention
from ..g8_public_contract_rule_v1 import run as engine
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha, plain
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_relation_table_v1_2.run import restore
from ..stage8c4n.structure import safety
from ...model.config import load_model_config
from ...structured_rl.receiver import ReceiverMonitor

OUT=BASE/'artifacts/g8_public_arrival_lookahead_review_v1'


def receiver_laws(problem):
    pp=problem.pp;model=problem.model;obs=problem.obs;ctx=problem.ctx;ops=problem.ops
    def admissible(k,state):
        ids=[];tiers=[]
        for j,p in enumerate(pp):
            attempt,ready,ok,_=state[j]
            available=[t for t,o in enumerate(ops) if o.start_tick>=ready and model.pdu_bits(p.payload)<=o.budget_bits
                and model.optimistic_delivery(o.end_tick)<=p.deadline]
            if ok or attempt>=model.max_attempts or k not in available:continue
            def opportunities(start):
                result=[]
                for t in available:
                    if t<start:continue
                    nextready=ops[t].end_tick+model.decode_ticks+model.feedback_ticks+model.preparation_ticks
                    result.append(2 if attempt+1<model.max_attempts and any(z>t and ops[z].start_tick>=nextready for z in available) else 1)
                return max(result,default=0)
            a,b=opportunities(k),opportunities(k+1)
            ids.append(j);tiers.append(0 if a>0 and b==0 else 1 if a==2 and b<2 else 2)
        best=min(tiers,default=2)
        return [j for j,t in zip(ids,tiers) if t==best] if best<2 else ids

    def terminal(state):
        rec=ReceiverMonitor([v.contract for v in obs.flows]);events=[]
        for v in obs.flows:rec.state[v.contract.flow_id].update(cursor=ctx.tick,first=v.first_missed_deadline)
        for j,p in enumerate(pp):
            rec.register(p);_,_,ok,d=state[j]
            if ok:
                if d<ctx.tick:rec.deliveries[p.packet_id]=d
                elif d<=problem.end:events.append((d,0,p.packet_id))
            if ctx.tick<=p.deadline<=problem.end:events.append((p.deadline,1,p.packet_id))
        for t,kind,pid in sorted(events):
            (rec.delivered if kind==0 else rec.deadline)(pid,t)
        x=[];u=[]
        for i,v in enumerate(obs.flows):
            fid=v.contract.flow_id;rec.advance(fid,problem.end)
            settled=rec.state[fid]['outcomes']
            assert len(settled)==problem.q[i]
            x.append(sum(1-o.miss for o in settled))
            u.append(rec.state[fid]['total_U'] if problem.view.time_masks[i] else 0)
        return tuple(x),tuple(u)

    laws=[];leaf_count=0
    for rootid in problem.view.actions:
        action=problem.ids.index(rootid) if rootid!='idle' else None
        stack=[(0,problem.initial,F(1),action)];merged=defaultdict(F)
        while stack:
            k,state,weight,first=stack.pop()
            if k==problem.depth:
                x,u=terminal(state);merged[x,u]+=weight;leaf_count+=1;continue
            if k==0:chosen=first
            else:
                aa=admissible(k,state)
                chosen=min(aa,key=lambda j:(pp[j].deadline,pp[j].packet_id)) if aa else None
            if chosen is None:stack.append((k+1,state,weight,None));continue
            for ok,prob in ((False,F(1,10)),(True,F(9,10))):
                nxt=list(state);nxt[chosen]=(state[chosen][0]+1,
                    ops[k].end_tick+model.decode_ticks+model.feedback_ticks+model.preparation_ticks,
                    ok,model.optimistic_delivery(ops[k].end_tick) if ok else -1)
                stack.append((k+1,tuple(nxt),weight*prob,None))
        law=tuple((w,x,u) for (x,u),w in sorted(merged.items()));assert sum(w for w,_,_ in law)==1;laws.append(law)
    return tuple(laws),leaf_count


def forecast_error(forecasts,tr,now,laststart,horizon):
    predicted={(p['flow_id'],p['generation']) for p in forecasts if p['generation']<horizon}
    beyond=sum(p['generation']>=horizon for p in forecasts)
    actual={(p['flow'],p['generation']) for p in tr['packet_outcomes'] if now<p['generation']<=laststart and p['generation']<horizon}
    return dict(predicted=len(predicted),actual=len(actual),matched=len(predicted&actual),
        false_positive=len(predicted-actual),missed=len(actual-predicted),unverified_beyond_session=beyond)


def timing_stats(values):
    return dict(count=len(values),mean_ms=float(np.mean(values)/1e6),median_ms=float(np.median(values)/1e6),
        p95_ms=float(np.quantile(values,.95)/1e6),maximum_ms=max(values)/1e6)


def main():
    assert not OUT.exists() and read(SOURCE/'decision.json')['execution_passed']
    frozen=dict(read(SOURCE/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (SOURCE/'delivery_manifest.json',Path(__file__)):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=frozen,fixed_replay_indices=[0,39],public_query_check_indices=[0,32,64,96],
        same_state_timing_repeats=5,offline_shadow_modes=['C8'],new_training=False,G8_original=False))
    start=monotonic();replays=0
    try:
        model=load_model_config(require_verified_gates=False);inputs=read(PRE/'public_inputs.json')
        cases=read(PRE/'cases.json');selections=read(PROBE/'selections.json');bundles=read(engine.DRIFT/'private_tapes.json')
        assert sha(PROBE/'selections.json')==read(PROBE/'selection_freeze.json')['sha256']
        roots=read(ROOTS/'public_roots.json');probe_answers=read(PROBE/'analysis.json')
        for p in roots:
            baseline=[];probes={m:[] for m in MODES}
            for i,root in enumerate(roots[p]):
                old=read(engine.OUT/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json');baseline.append(exact_values(old))
                for mode in MODES:
                    chosen=old
                    if root:
                        s=next(s for s in selections if (s['world'],s['tape'],s['mode'])==(p,i,mode))
                        cp={q['packet_id']:q for q in root['context']['candidates']};vv=[tuple(map(F,v)) for v in s['expected_vectors']]
                        selected=min((k for k,ok in enumerate(s['legal']) if ok),key=lambda k:(vv[k][0]+vv[k][1],
                            cp[s['actions'][k]]['deadline_tick'] if s['actions'][k]!='idle' else 10**30,s['actions'][k]))
                        assert s['actions'][selected]==s['action']
                        assert s['action'] in (root['old_action'],root['target'])
                        if s['action']==root['target']:chosen=load_intervention(p,i)
                    probes[mode].append(exact_values(chosen))
            for mode,rows in probes.items():
                for part,a,b in (('all',baseline,rows),('first_half',baseline[:20],rows[:20]),('second_half',baseline[20:],rows[20:])):
                    assert summarize(a,b)==probe_answers[p][mode][part]
        independent_laws=branches=0;root_errors=[];query_checks=0;causal_histories=0;all_errors=Counter();observation_times=[];shadow=[]
        registered={p:{min(r['tape'] for r in inputs if r['world']==p),max(r['tape'] for r in inputs if r['world']==p)} for p in ('1/10','1/5')}
        for r in inputs:
            obs,ctx=restore(r['observation'],r['context'])
            old=read(engine.OUT/'runs'/r['world'].replace('/','_')/'EC'/f"tape{r['tape']}.json")
            assert r['history']==past_metadata(old,obs,model)
            for mode,(depth,arrivals) in MODES.items():
                problem=Lookahead(model,obs,ctx,r['history'],depth,arrivals)
                case=next(c for c in cases if (c['world'],c['tape'],c['mode'])==(r['world'],r['tape'],mode))
                assert case['forecasts']==problem.forecasts
                if arrivals:
                    root_errors.append(dict(world=r['world'],tape=r['tape'],mode=mode,
                        **forecast_error(problem.forecasts,old,ctx.tick,problem.ops[depth-1].start_tick,bundles[r['tape']]['worlds'][r['world']]['horizon_ticks'])))
                if r['tape'] in registered[r['world']]:
                    laws,n=receiver_laws(problem);independent_laws+=1;branches+=n
                    assert engine.rational(laws)==case['terminal_laws']
        answers=read(SOURCE/'analysis.json')
        for p in ('1/10','1/5'):
            before=[];after=[]
            for i in range(40):
                tr=read(SOURCE/'runs'/p.replace('/','_')/f'tape{i}.json')
                old=read(engine.OUT/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json')
                before.append(exact_values(old));after.append(exact_values(tr))
                assert tr['full_FLUSH'] and tr['decisions']==128 and tr['nominal_probability']=='1/10' and tr['online_reference_calls']==0
                for j,row in enumerate(tr['actions']):
                    obs,ctx=restore(row['observation'],row['context']);view=safety(model,obs,ctx,use_dominance=False)
                    assert list(view.actions)==row['actions'] and list(view.h_mask)==row['legal'] and row['legal'][row['actions'].index(row['action'])]
                    assert all(f.tick<=ctx.tick for f in ctx.feedback_history);observation_times.append(row['observation_ns'])
                    if row['expected_vectors'] is None:
                        assert sum(row['legal'])==1 and not row['forecast_history'];continue
                    causal_histories+=1;assert row['forecast_history']==past_metadata(tr,obs,model)
                    cp={q.packet_id:q for q in ctx.candidates};vv=[tuple(map(F,v)) for v in row['expected_vectors']]
                    selected=min((k for k,ok in enumerate(row['legal']) if ok),key=lambda k:(vv[k][0]+vv[k][1],
                        cp[row['actions'][k]].deadline_tick if row['actions'][k]!='idle' else 10**30,row['actions'][k]))
                    assert row['actions'][selected]==row['action']
                    c8,cv,ca,_=evaluate(model,obs,ctx,[],'C8')
                    shadow.append(dict(world=p,tape=i,index=j,A8=row['action'],C8=ca,
                        changed=ca!=row['action'],C8_nodes=c8.calls))
                    if j in (0,32,64,96):
                        problem,vectors,action,_=evaluate(model,obs,ctx,row['forecast_history'],'A8')
                        assert engine.rational(vectors)==row['expected_vectors'] and action==row['action'];query_checks+=1
                    from ..stage8c4g.exact import calendar_after
                    laststart=list(calendar_after(model,ctx.tick,row['end']))[7].start_tick
                    err=forecast_error(row['forecasts'],tr,ctx.tick,laststart,bundles[i]['worlds'][p]['horizon_ticks'])
                    all_errors.update(err)
            for part,a,b in (('all',before,after),('first_half',before[:20],after[:20]),('second_half',before[20:],after[20:])):
                assert summarize(a,b)==answers[p][part]
        for p in ('1/10','1/5'):
            for i in (0,39):
                new=trial(bundles[i]['worlds'][p],p);old=read(SOURCE/'runs'/p.replace('/','_')/f'tape{i}.json')
                for key in ('metrics','packet_outcomes','full_FLUSH','decisions'):assert plain(new[key])==old[key]
                for a,b in zip(new['actions'],old['actions']):
                    a=plain(a)
                    assert {k:v for k,v in a.items() if k not in ('online_ns','observation_ns')}=={k:v for k,v in b.items() if k not in ('online_ns','observation_ns')}
                write(OUT/'replays'/p.replace('/','_')/f'tape{i}.json',new);replays+=1
        measurements={'EC':[],'C8':[],'A8':[]}
        for repetition in range(5):
            for r in inputs:
                obs,ctx=restore(r['observation'],r['context'])
                for method in (('EC','C8','A8') if repetition%2==0 else ('A8','C8','EC')):
                    begin=perf_counter_ns()
                    if method=='A8':evaluate(model,obs,ctx,r['history'],'A8')
                    elif method=='C8':evaluate(model,obs,ctx,[],'C8')
                    else:
                        d=engine.calculate(model,obs,ctx);values,_=engine.costs(obs,d);engine.select(obs,ctx,d,values)
                    measurements[method].append(perf_counter_ns()-begin)
        write(OUT/'timing.json',dict(raw_ns=measurements,summary={m:timing_stats(v) for m,v in measurements.items()},
            observation_refresh=timing_stats(observation_times),distinct_states=24,repeats=5,
            interpretation='finite prototype cost; not a universal impossibility proof'))
        write(OUT/'forecast_errors.json',dict(frozen_roots=root_errors,continuous_query_windows=dict(all_errors),
            overlapping_windows_not_independent_samples=True,post_session_predictions_unverified_separately=True))
        write(OUT/'C8_shadows.json',dict(cases=shadow,all_query_states=len(shadow),
            action_changes=sum(r['changed'] for r in shadow),
            continuous_policy_equivalent_on_observed_paths=not any(r['changed'] for r in shadow),
            posthoc_development_attribution=True))
        write(OUT/'decision.json',dict(review_passed=True,complete_new_trajectories=80,causal_query_histories=causal_histories,
            fixed_public_query_recomputations=query_checks,independent_receiver_cases=independent_laws,
            independent_receiver_terminal_branches=branches,registered_new_full_replays=replays,
            root_probe_all_modes_and_halves_independently_verified=True,
            independent_full_business_integrals=True,all_paired_halves_verified=True,
            same_state_timing_calls=sum(map(len,measurements.values())),new_training=False,
            seconds=monotonic()-start,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc),registered_new_full_replays=replays));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()

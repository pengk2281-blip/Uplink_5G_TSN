from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from time import monotonic,perf_counter_ns
import sys
from .runtime import scenario,metadata,capacity,trial,forecast,problem,METHODS,am,ec,calendar_after
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_public_arrival_lookahead_v1.run import summarize
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_within_run_drift_v1.run import window_values

PRE=BASE/'artifacts/g8_load_drift_preflight_v1'
OUT=BASE/'artifacts/g8_load_drift_v1'
PARENT=BASE/'artifacts/g8_action_sensitivity_delivery_v1'
PROTO=BASE/'docs/G8_LOAD_DRIFT_V1_PROTOCOL.md'


def bindings(parent):
    frozen=dict(read(parent/'delivery_manifest.json')['bindings']);verify(frozen)
    for p in (parent/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    # Relevant existing sources/old coordinates remain tied to the preceding
    # complete experiment manifest, rather than relying on mutable imports.
    inherited=read(BASE/'artifacts/g8_action_sensitivity_v1/delivery_manifest.json')['bindings']
    for name,h in inherited.items():
        if name.endswith('.py') or name.endswith('.json') and ('configs/' in name or name.endswith('private_tapes.json')):
            assert sha(ROOT/name)==h;frozen[name]=h
    return frozen


def trace(method,i):return read(OUT/'runs'/method/f'tape{i}.json')


def preflight():
    assert not PRE.exists();frozen=bindings(PARENT)
    write(PRE/'entry.json',dict(bindings=frozen,protocol_sha256=sha(PROTO),new_training=False,G8_original=False))
    start=monotonic()
    try:
        bundles=read(ec.DRIFT/'private_tapes.json');tapes=[scenario(b['worlds']['1/10']) for b in bundles]
        m=ec.load_model_config(require_verified_gates=False)
        assert all(t['packets']==tapes[0]['packets'] for t in tapes)
        counts=Counter('pre' if p['generation_tick']<32*m.ticks_per_ms else 'post' for p in tapes[0]['packets'])
        assert counts=={'pre':26,'post':52}
        for t,b in zip(tapes,bundles):
            for p in t['packets']:
                pid=p['packet_id'];assert p in b['worlds']['1/10']['packets']
                assert t['private_TB_outcomes'][pid]==b['worlds']['1/10']['private_TB_outcomes'][pid]
        write(PRE/'tapes.json',tapes)
        cap,assignment=capacity(tapes[0]);write(PRE/'capacity.json',dict(cap,assignment=assignment))
        assert cap['passed'],'fixed mechanism failed physical capacity precondition'
        witness=trial(tapes[0],'EC4',assignment=assignment,all_success=True);write(PRE/'capacity_witness.json',witness)
        vv=from_packets(witness['packet_outcomes'],witness['metrics'])
        assert vv['business_J']==vv['time_excess']==0 and vv['satisfied_ratio']==vv['on_time_ratio']==1
        assert witness['metrics']['attempts']==78
        static=scenario(bundles[0]['worlds']['1/10'],static=True);obs,_=restore(witness['actions'][0]['observation'],witness['actions'][0]['context'])
        checks=[]
        for op in calendar_after(m,0,static['horizon_ticks']-1):
            h=[dict(packet_id=p['packet_id'],flow_id=p['flow_id'],generation=p['generation_tick'],
                    deadline=p['generation_tick']+p['deadline_duration_ticks'],payload=p['payload_bytes'])
               for p in static['packets'] if p['generation_tick']<=op.start_tick]
            last=tuple(calendar_after(m,op.start_tick,op.start_tick+5*m.calendar_period_ticks))[7].start_tick
            a,_=forecast(h,obs.flows,op.start_tick,last,static['horizon_ticks'],'history')
            b,_=forecast(h,obs.flows,op.start_tick,last,static['horizon_ticks'],'recent')
            assert a==b;checks.append(dict(tick=op.start_tick,forecasts=len(a)))
        # Reject future metadata on a real immutable public observation.
        h=[dict(packet_id='future',flow_id='A0',generation=obs.tick+1)]
        try:forecast(h,obs.flows,obs.tick,obs.tick+10000,static['horizon_ticks'],'recent')
        except AssertionError:pass
        else:raise AssertionError('future history accepted')
        write(PRE/'static_predictor_equivalence.json',checks)
        write(PRE/'decision.json',dict(passed=True,physical_all_success_witness=True,packets=78,
             before_drift=26,after_drift=52,full_witness_executions=1,static_public_clock_checks=len(checks),
             old_outcome_coordinates_preserved=True,seconds=monotonic()-start,G8_original=False))
        print(read(PRE/'decision.json'),flush=True)
    except BaseException as exc:write(PRE/'failure.json',dict(error=repr(exc)));raise
    finally:seal(PRE,frozen)


def run():
    assert not OUT.exists() and read(PRE/'decision.json')['passed'];frozen=bindings(PRE)
    write(OUT/'entry.json',dict(bindings=frozen,methods=METHODS,coordinates=list(range(40)),new_training=False,G8_original=False))
    tapes=read(PRE/'tapes.json');start=monotonic();failures=[];executions=0
    try:
        for method in METHODS:
            for i,tape in enumerate(tapes):
                try:
                    tr=trial(tape,method);write(OUT/'runs'/method/f'tape{i}.json',tr);executions+=1
                except Exception as exc:
                    failure=dict(method=method,index=i,error=repr(exc));failures.append(failure)
                    write(OUT/'failures'/method/f'tape{i}.json',failure)
                if (i+1)%10==0:print(dict(method=method,done=i+1,complete=executions,failures=len(failures),seconds=monotonic()-start),flush=True)
        write(OUT/'execution_coverage.json',dict(complete=executions,planned=160,failures=failures))
        assert not failures,'some fixed coordinates incomplete; failures retained, no imputation'
        # Actual common-state diagnostic after all method executions. Future
        # information stays outside the history/recent scheduling instances.
        shadows=[];m=ec.load_model_config(require_verified_gates=False)
        for i,tape in enumerate(tapes):
            for j,row in enumerate(trace('history',i)['actions']):
                if row['vectors'] is None:continue
                obs,ctx=restore(row['observation'],row['context'])
                case=dict(index=i,decision=j,tick=ctx.tick,history_action=row['action'],alternatives={})
                for method in ('recent','oracle'):
                    t=perf_counter_ns();p=problem(m,obs,ctx,row['history'],tape['horizon_ticks'],method,
                                                metadata(tape['packets']) if method=='oracle' else None)
                    v=p.calculate();action=am.choose_action(p,v,ctx)
                    case['alternatives'][method]=dict(action=action,actions=p.view.actions,legal=p.view.h_mask,
                        vectors=ec.rational(v),forecasts=p.forecasts,nodes=p.calls,elapsed_ns=perf_counter_ns()-t)
                shadows.append(case)
        write(OUT/'common_state_shadows.json',shadows)
        reports={};vals={method:[from_packets(trace(method,i)['packet_outcomes'],trace(method,i)['metrics']) for i in range(40)] for method in METHODS}
        posts={method:[window_values(trace(method,i),32*m.ticks_per_ms) for i in range(40)] for method in METHODS}
        for anchor in ('history','EC4','oracle'):
            reports['vs_'+anchor]={}
            for method in METHODS:
                reports['vs_'+anchor][method]={part:summarize(vals[anchor][lo:hi],vals[method][lo:hi])
                    for part,lo,hi in (('all',0,40),('first_half',0,20),('second_half',20,40))}
                reports['vs_'+anchor][method]['post32ms']=summarize(posts[anchor],posts[method])
        write(OUT/'analysis.json',reports)
        write(OUT/'paired_values.json',ec.rational([dict(index=i,method=method,full=vals[method][i],post32ms=posts[method][i]) for method in METHODS for i in range(40)]))
        write(OUT/'decision.json',dict(execution_passed=True,complete_trajectories=executions,failures=0,
             primary_repeatable_joint=all(reports['vs_history']['recent'][p]['joint_mean'] for p in ('all','first_half','second_half')),
             recent_joint_vs_EC4=all(reports['vs_EC4']['recent'][p]['joint_mean'] for p in ('all','first_half','second_half')),
             offline_reference_joint=all(reports['vs_history']['oracle'][p]['joint_mean'] for p in ('all','first_half','second_half')),
             common_states=len(shadows),seconds=monotonic()-start,new_training=False,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc),complete_trajectories=executions));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':{'preflight':preflight,'run':run}[sys.argv[1]]()

from collections import defaultdict,Counter
from fractions import Fraction as F
from time import monotonic
from .run import OUT as SOURCE,PRE,LOAD_PRE,trace,bindings,baseline_trace
from .runtime import METHODS,trial,coin
from ..g8_planning_value_v1.model import Window
from ..g8_planning_value_v1.review import SavedGraph,audit_graph,audit_joint
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_load_drift_v1.review import independent_window,select
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_within_run_drift_v1.run import window_values
from ..g8_public_arrival_lookahead_v1.run import summarize
from ...model.config import load_model_config

OUT=BASE/'artifacts/g8_causal_planning_review_v1'


def forecast(plan,model):
    obs,ctx=restore(plan['observation'],plan['context']);bare=Window(model,obs,ctx,[],12,plan['public_session_end'])
    cc={v.contract.flow_id:v.contract for v in obs.flows};groups=defaultdict(list)
    for q in plan['history']:
        assert q['generation']<=ctx.tick
        groups[q['flow_id'],q['generation']%cc[q['flow_id']].period].append(q['generation'])
    vv=[]
    for (fid,_),stamps in groups.items():
        stamps.sort()
        if len(stamps)<2:continue
        gap=stamps[-1]-stamps[-2];g=stamps[-1]+gap
        while g<=bare.ops[11].start_tick and g<plan['public_session_end']:
            assert g>ctx.tick
            vv.append(dict(packet_id=f'forecast/{fid}/{g}',flow_id=fid,generation=g,deadline=g+cc[fid].deadline,payload=cc[fid].payload));g+=gap
    return sorted(vv,key=lambda q:(q['generation'],q['flow_id']))


def main():
    assert not OUT.exists() and read(SOURCE/'decision.json')['execution_passed'];frozen=bindings(SOURCE)
    write(OUT/'entry.json',dict(bindings=frozen,replay_indices=[0,39],training=False,G8_original=False));start=monotonic()
    decodes=histories=plans_checked=graphs=edges=replays=0;actualvalues={'recent':[]};posts={'recent':[]}
    try:
        tapes=read(LOAD_PRE/'tapes.json');m=load_model_config(require_verified_gates=False)
        for i in range(40):
            old=baseline_trace('recent',i);actualvalues['recent'].append(from_packets(old['packet_outcomes'],old['metrics']));posts['recent'].append(independent_window(old,32*30720))
        for method in METHODS:
            actualvalues[method]=[];posts[method]=[]
            for i,tape in enumerate(tapes):
                tr=trace(method,i);actualvalues[method].append(from_packets(tr['packet_outcomes'],tr['metrics']));post=independent_window(tr,32*30720)
                assert post==window_values(tr,32*30720);posts[method].append(post)
                assert not tr['planner_has_future_arrival_capability'];assert len(tr['planning_records'])==3
                byattempt={(r['packet_id'],r['number']):r for r in tr['radio_attempts']}
                for e in tr['actual_decodes']:
                    assert e['success']==tape['private_TB_outcomes'][e['packet_id']][e['attempt']-1]==byattempt[e['packet_id'],e['attempt']]['success'];decodes+=1
                cached={}
                for p in tr['planning_records']:
                    assert p['forecasts']==forecast(p,m);obs,ctx=restore(p['observation'],p['context'])
                    assert all(q['generation']<=ctx.tick for q in p['history']);plans_checked+=1
                    if 'graph_path' in p:
                        path=ROOT/p['graph_path'];assert sha(path)==p['graph_sha256'];problem=Window(m,obs,ctx,p['forecasts'],12,p['public_session_end'])
                        g=SavedGraph(path,problem);edges+=audit_graph(g);graphs+=1
                        if 'certificate' in p['joint']:assert audit_joint(g,tuple(map(F,p['reference'])),p['joint'])
                        else:assert p['status']=='joint_not_verified'
                        cached[p['plan_id']]=(p,g)
                        assert (p['status']=='joint_ready')==p['joint'].get('candidate_exact_joint',False)
                    elif p['status']=='EDF_ready':
                        problem=Window(m,obs,ctx,p['forecasts'],12,p['public_session_end'])
                        assert select(dict(p,actions=list(problem.view.actions),legal=list(problem.view.h_mask)))==p['action']
                for j,row in enumerate(tr['actions']):
                    obs,ctx=restore(row['observation'],row['context']);histories+=1
                    assert row['internal_policy_coin64']==coin(i,j)
                    assert row['action'] in [a for a,b in zip(row['actions'],row['legal']) if b]
                    assert all(q['generation']<=ctx.tick for q in row['history']) and all(f.tick<=ctx.tick for f in ctx.feedback_history)
                    for f in ctx.feedback_history:
                        a=byattempt[f.packet_id,f.attempt];assert f.tick==a['feedback_tick'] and f.success==a['success']
                    if not row['intervention']:assert row['action']==row['baseline_action']
                    if row['selection_reason']!='planned':continue
                    plan,g=cached[row['active_plan_id']];p=g.p;k=j-plan['decision'];state=[]
                    past={(q['flow_id'],q['generation']):q['packet_id'] for q in row['history']}
                    for q in p.pp:
                        pid=past.get((q.flow_id,q.generation));aa=[a for a in tr['radio_attempts'] if a['packet_id']==pid and a['tx_start_tick']<ctx.tick]
                        released=[a for a in aa if a['feedback_tick'] is not None and a['feedback_tick']<=ctx.tick]
                        assert len(aa)==len(released);last=released[-1] if released else None;ok=bool(last and last['success'])
                        ready=q.ready if last is None or ok else last['feedback_tick']+m.preparation_ticks
                        d=m.optimistic_delivery(last['tx_end_tick']) if ok else -1;state.append((len(aa),ready,ok,d))
                    n=g.index[k,p.canonical(k,tuple(state))];policy={int(n):[(a,F(w)) for a,w in aa] for n,aa in plan['joint']['candidate_policy'].items()}
                    aa=policy.get(n,[(g.policy[n],F(1))]);u=F(coin(i,j),1<<64);s=F(0);a=aa[-1][0]
                    for z,w in aa:
                        s+=w
                        if u<s:a=z;break
                    expected='idle' if a is None else past[p.pp[a].flow_id,p.pp[a].generation]
                    assert row['action']==expected
                if i in (0,39):
                    replay=trial(tape,method,i,OUT/'replay_plans'/method);write(OUT/'replays'/method/f'tape{i}.json',replay)
                    assert replay['metrics']==tr['metrics'] and replay['packet_outcomes']==tr['packet_outcomes']
                    assert [r['action'] for r in replay['actions']]==[r['action'] for r in tr['actions']];replays+=1
                if (i+1)%10==0:print('reviewed',method,i+1,'/40',flush=True)
        analysis=read(SOURCE/'analysis.json')
        for anchor in ('recent','causal_EDF12'):
            for method in METHODS:
                for part,lo,hi in (('all',0,40),('first_half',0,20),('second_half',20,40)):
                    assert analysis['vs_'+anchor][method][part]==summarize(actualvalues[anchor][lo:hi],actualvalues[method][lo:hi])
                assert analysis['vs_'+anchor][method]['post32ms']==summarize(posts[anchor],posts[method])
        write(OUT/'decision.json',dict(review_passed=True,complete_business_trajectories=80,actual_decodes_checked=decodes,
            causal_histories_checked=histories,forecast_plans_checked=plans_checked,graphs_checked=graphs,transition_edges_checked=edges,
            fixed_full_replays=replays,seconds=monotonic()-start,training=False,G8_original=False));print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc),graphs_checked=graphs));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()

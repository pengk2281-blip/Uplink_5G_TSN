from collections import defaultdict,Counter
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from .run import OUT as SOURCE,PRE,PROTO,bindings,trace
from .runtime import METHODS,metadata,trial,problem,am,ec
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_public_arrival_lookahead_v1.review import receiver_laws
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_within_run_drift_v1.run import window_values
from ..g8_within_run_drift_v1.review import independent_window
from ..g8_public_arrival_lookahead_v1.run import summarize
from ..stage8c4n.structure import safety

OUT=BASE/'artifacts/g8_load_drift_review_v1'


def independent_forecast(row,tape,method,model):
    now=row['tick'];h=row['history'];obs,ctx=restore(row['observation'],row['context'])
    p=am.Lookahead(model,obs,ctx,[],8,False);last=p.ops[7].start_tick
    if now<24*model.ticks_per_ms:method='history'
    cc={v.contract.flow_id:v.contract for v in obs.flows};vv=[]
    if method=='oracle':
        vv=metadata([q for q in tape['packets'] if now<q['generation_tick']<=last])
    else:
        groups=defaultdict(list)
        for q in h:groups[q['flow_id'],q['generation']%cc[q['flow_id']].period].append(q['generation'])
        for (fid,_),stamps in sorted(groups.items()):
            stamps.sort()
            if len(stamps)<2:continue
            intervals=[b-a for a,b in zip(stamps,stamps[1:])]
            if method=='history' and (len(set(intervals))!=1 or intervals[0]%cc[fid].period):continue
            gap=intervals[-1];g=stamps[-1]+gap
            while g<=last:
                assert g>now
                vv.append(dict(flow_id=fid,generation=g,deadline=g+cc[fid].deadline,payload=cc[fid].payload));g+=gap
    result=sorted([q for q in vv if q['generation']<tape['horizon_ticks']],key=lambda q:(q['generation'],q['flow_id']))
    return [dict(q,packet_id=f"forecast/{q['flow_id']}/{q['generation']}") for q in result],last


def select(row):
    cp={q['packet_id']:q['deadline_tick'] for q in row['context']['candidates']}
    v=row['vectors'];j=min((j for j,b in enumerate(row['legal']) if b),
        key=lambda j:(F(v[j][0])+F(v[j][1]),cp.get(row['actions'][j],10**30),row['actions'][j]))
    return row['actions'][j]


def integrate(p,law):
    result=[F(0)]*5;nt=sum(v.contract.has_time for v in p.obs.flows)
    for weight,x,u in law:
        rates=[];avg=time=F(0);sat=0;missed=0
        for i,v in enumerate(p.obs.flows):
            n=v.N+p.q[i];m=v.M+p.q[i]-x[i];r=F(m,n) if n else F(0)
            rates.append(r);missed+=m;avg+=max(F(0),r-v.contract.epsilon)/len(p.obs.flows);ok=r<=v.contract.epsilon
            if v.contract.has_time:
                prior=v.U
                if v.first_missed_deadline is not None:
                    prior+=max(0,p.ctx.tick-max(v.watermark,v.first_missed_deadline+v.contract.survival_ticks+1))
                amount=prior+u[i] if p.view.time_masks[i] else v.U+p.ctx.tick-v.watermark
                ratio=F(amount,p.end);time+=max(F(0),ratio-v.contract.eta)/nt;ok=ok and ratio<=v.contract.eta
            sat+=ok
        for k,value in enumerate((avg,time,max(rates),F(missed),1-F(sat,len(p.obs.flows)))):result[k]+=weight*value
    return tuple(result)


def main():
    assert not OUT.exists() and read(SOURCE/'decision.json')['execution_passed'];frozen=bindings(SOURCE)
    write(OUT/'entry.json',dict(bindings=frozen,replay_indices=[0,39],training=False,G8_original=False))
    start=monotonic();decodes=histories=forecasts=branches=distributions=0;replays=0
    try:
        tapes=read(PRE/'tapes.json');bundles=read(ec.DRIFT/'private_tapes.json');m=ec.load_model_config(require_verified_gates=False)
        errors={};runs=[];values={method:[] for method in METHODS};post={method:[] for method in METHODS}
        for method in METHODS:
            totals=Counter()
            for i,tape in enumerate(tapes):
                tr=trace(method,i);v=from_packets(tr['packet_outcomes'],tr['metrics']);values[method].append(v)
                post[method].append(independent_window(tr,32*m.ticks_per_ms));assert post[method][-1]==window_values(tr,32*m.ticks_per_ms)
                assert len(tr['packet_outcomes'])==78
                assert tr['offline_future_metadata']==(method=='oracle')
                attempts={(a['packet_id'],a['number']):a for a in tr['radio_attempts']}
                assert len(attempts)==len(tr['actual_decodes'])==tr['metrics']['attempts']
                for e in tr['actual_decodes']:
                    pid,n=e['packet_id'],e['attempt'];u=bundles[i]['private_uniform64'][pid][n-1]
                    assert e['success']==attempts[pid,n]['success']==(u>=(1<<64)//10)==tape['private_TB_outcomes'][pid][n-1]
                    decodes+=1
                checked_distribution=False
                for row in tr['actions']:
                    obs,ctx=restore(row['observation'],row['context']);view=safety(m,obs,ctx,use_dominance=False)
                    assert row['action'] in [a for a,b in zip(view.actions,view.h_mask) if b]
                    assert row['actions']==list(view.actions) and row['legal']==list(view.h_mask)
                    expected_past=sorted([dict(packet_id=q['packet_id'],flow_id=q['flow_id'],generation=q['generation_tick'],
                        deadline=q['generation_tick']+q['deadline_duration_ticks'],ready=q['generation_tick']+m.preparation_ticks,payload=q['payload_bytes'])
                        for q in tape['packets'] if q['generation_tick']<=ctx.tick],key=lambda q:(q['generation'],q['packet_id']))
                    assert row['history']==expected_past
                    assert all(f.tick<=ctx.tick for f in ctx.feedback_history)
                    for f in ctx.feedback_history:
                        actual=attempts[f.packet_id,f.attempt];assert f.tick==actual['feedback_tick'] and f.success==actual['success']
                    histories+=1
                    if row['vectors'] is None:continue
                    expected,last=independent_forecast(row,tape,method,m);assert expected==row['forecasts'];forecasts+=1
                    assert select(row)==row['action']
                    predicted={(q['flow_id'],q['generation']) for q in row['forecasts']}
                    actual={(q['flow_id'],q['generation_tick']) for q in tape['packets'] if ctx.tick<q['generation_tick']<=last}
                    part='post32' if ctx.tick>=32*m.ticks_per_ms else 'pre32'
                    for k,n in dict(queries=1,predicted=len(predicted),actual=len(actual),matched=len(predicted&actual),
                                    false_positive=len(predicted-actual),missed=len(actual-predicted)).items():totals[part+'/'+k]+=n
                    if i in (0,39) and not checked_distribution and ctx.tick>=32*m.ticks_per_ms:
                        p=problem(m,obs,ctx,row['history'],tape['horizon_ticks'],method,metadata(tape['packets']) if method=='oracle' else None)
                        laws=p.calculate(keep_laws=True);reference,n=receiver_laws(p);assert laws==reference
                        assert ec.rational(tuple(integrate(p,law) for law in reference))==row['vectors']
                        distributions+=1;branches+=n;checked_distribution=True
                risks={}
                for fid in ('A0','A1','B0','B1'):
                    run=maximum=0;missed=[]
                    for q in sorted((q for q in tr['packet_outcomes'] if q['flow']==fid),key=lambda q:(q['deadline'],q['packet_id'])):
                        run=0 if q['on_time'] else run+1;maximum=max(maximum,run)
                        if not q['on_time']:missed.append(q['packet_id'])
                    risks[fid]=dict(max_consecutive_missed_packets=maximum,missed_packets=missed)
                runs.append(dict(method=method,index=i,risks=risks,flows=tr['metrics']['flows']))
                if i in (0,39):
                    replay=trial(tape,method);write(OUT/'replays'/method/f'tape{i}.json',replay)
                    assert replay['metrics']==tr['metrics'] and replay['packet_outcomes']==tr['packet_outcomes']
                    assert [(q['tick'],q['action']) for q in replay['actions']]==[(q['tick'],q['action']) for q in tr['actions']]
                    assert replay['actual_decodes']==tr['actual_decodes'];replays+=1
            errors[method]=dict(totals)
        analysis=read(SOURCE/'analysis.json')
        for anchor in ('history','EC4','oracle'):
            for method in METHODS:
                for part,lo,hi in (('all',0,40),('first_half',0,20),('second_half',20,40)):
                    assert analysis['vs_'+anchor][method][part]==summarize(values[anchor][lo:hi],values[method][lo:hi])
                assert analysis['vs_'+anchor][method]['post32ms']==summarize(post[anchor],post[method])
        common=read(SOURCE/'common_state_shadows.json');shadow_summary={method:Counter() for method in ('recent','oracle')}
        for case in common:
            i=case['index'];row=trace('history',i)['actions'][case['decision']]
            assert case['history_action']==row['action']
            for method,s in case['alternatives'].items():
                expected,_=independent_forecast(row,tapes[i],method,m);assert expected==s['forecasts']
                assert select(dict(s,context=row['context']))==s['action']
                ss=shadow_summary[method];ss['states']+=1;ss['choice_changes']+=s['action']!=row['action']
                costs={a:F(v[0])+F(v[1]) for a,v in zip(s['actions'],s['vectors'])}
                ss['strict_changes']+=costs[s['action']]<costs[row['action']]
        write(OUT/'forecast_errors.json',errors);write(OUT/'flow_and_missed_runs.json',runs)
        write(OUT/'common_state_summary.json',{k:dict(v) for k,v in shadow_summary.items()})
        write(OUT/'decision.json',dict(review_passed=True,full_business_trajectories=160,actual_decodes_checked=decodes,
             causal_decision_histories=histories,forecast_lists_checked=forecasts,independent_distributions=distributions,
             independent_receiver_branches=branches,fixed_full_replays=replays,common_states=len(common),
             seconds=monotonic()-start,G8_original=False))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc),completed_replays=replays));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()

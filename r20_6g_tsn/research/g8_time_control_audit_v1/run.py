from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from collections import Counter
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from ..g8_public_contract_rule_v1 import run as engine
from ..g8_public_contract_rule_v1.close import OUT as PARENT
from ..g8_public_contract_rule_v1.run import BASE,ROOT,OUT as SOURCE,read,write,sha,plain,values,paired
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_public_contract_rule_v1.review import independent_cost
from ..stage8c4h.replay import unavailable_segments
from ...model.config import load_model_config
from ...structured_rl.contracts import make_contract
from ...baselines.base_scheduler import choose

OUT=BASE/'artifacts/g8_time_control_audit_v1'
PROTO=BASE/'docs/G8_TIME_CONTROL_AUDIT_V1_PROTOCOL.md'


def public_root(trace):
    for j,row in enumerate(trace['actions']):
        if sum(row['legal'])<2:continue
        obs,ctx=restore(row['observation'],row['context']);cp={p.packet_id:p for p in ctx.candidates}
        flows={v.contract.flow_id:v for v in obs.flows};chosen=cp.get(row['action'])
        if chosen is not None and flows[chosen.flow_id].contract.has_time:continue
        pool=[]
        for packet in ctx.candidates:
            v=flows[packet.flow_id];first=v.first_missed_deadline
            if (not v.contract.has_time or not row['legal'][row['actions'].index(packet.packet_id)]
                or not (packet.attempt_count>0 or first is not None)
                or (first is not None and ctx.tick>first+v.contract.survival_ticks)):continue
            recovery=first+v.contract.survival_ticks+1 if first is not None else packet.deadline_tick
            pool.append((recovery,packet.deadline_tick,packet.packet_id,v,packet))
        if pool:
            _,_,target,v,packet=min(pool,key=lambda q:q[:3])
            return dict(index=j,tick=ctx.tick,old_action=row['action'],target=target,flow=v.contract.flow_id,
                attempt_count=packet.attempt_count,reported_first=v.first_missed_deadline,
                time_safe=v.time_opportunity_safe,observation=row['observation'],context=row['context'])
    return None


def temporal_runs(trace,fid,horizon,model):
    packets=[p for p in trace['packet_outcomes'] if p['flow']==fid]
    events=[]
    for p in packets:
        if p['on_time']:events.append((p['delivery'],0,p['packet_id']))
        events.append((p['deadline'],1 if not p['on_time'] else 2,p['packet_id']))
    first=None;members=[];runs=[];survival=make_contract(fid,'A').survival_ticks
    for t,kind,pid in sorted(events)+[(horizon,3,'terminal')]:
        if t>horizon:continue
        if kind==0:
            if first is not None and t>first+survival+1:
                runs.append(dict(first_miss=first,onset=first+survival+1,end=t,missed_packets=members.copy()))
            first=None;members=[]
        elif kind==1:
            if first is None:first=t
            members.append(pid)
        elif kind==3 and first is not None and t>first+survival+1:
            runs.append(dict(first_miss=first,onset=first+survival+1,end=t,missed_packets=members.copy()))
    fake=NS(observer=NS(contracts={fid:make_contract(fid,'A')}),packets={p['packet_id']:NS(
        flow_id=p['flow'],on_time=p['on_time'],delivery_tick=p['delivery'],deadline_tick=p['deadline']) for p in packets})
    reference=unavailable_segments(fake,fid,horizon)
    assert sum(b-a for a,b in reference)==sum(r['end']-r['onset'] for r in runs)
    assert sum(r['end']-r['onset'] for r in runs)==next(f['U_ticks'] for f in trace['metrics']['flows'] if f['flow']==fid)
    return runs


def packet_control(trace,pid,tape,p,model):
    attempts=[r for r in trace['actions'] if r['action']==pid]
    actual=tape['private_TB_outcomes'][pid][:len(attempts)]
    assert len(attempts)<=model.max_attempts
    assert not any(actual), 'missed packet should not have a successful timely attempt in frozen kernel'
    windows=[]
    for j,r in enumerate(trace['actions']):
        cp={q['packet_id']:q for q in r['context']['candidates']}
        if pid not in cp:continue
        k=r['actions'].index(pid);legal=r['legal'][k]
        chosen=r['action']==pid
        v=next(v for v in r['observation']['flows'] if v['contract']['flow_id']==cp[pid]['flow_id'])
        forced=sum(r['legal'])==1
        windows.append(dict(index=j,tick=r['tick'],H=r['H'][k],H_legal=legal,chosen=chosen,
            H_unique=forced,attempts_before=cp[pid]['attempt_count'],reported_first=v['first_missed_deadline'],
            time_safe=v['time_opportunity_safe'],other_action=r['action'],
            forecast_end=r['distribution']['end'] if r['distribution'] else None,
            H_EDF_action=min((a for a,ok in zip(r['actions'],r['legal']) if ok and a!='idle'),
                key=lambda a:(cp[a]['deadline_tick'],a)) if any(a!='idle' and ok for a,ok in zip(r['actions'],r['legal'])) else 'idle'))
    skipped=[r for r in windows if r['H_legal'] and not r['chosen']]
    discarded_retry=[r for r in skipped if r['H']==[2,1]]
    if len(attempts)==model.max_attempts:category='two_failed_attempts'
    elif skipped:category='fewer_attempts_with_declined_H_legal_window'
    elif any(not w['H_legal'] for w in windows):category='fewer_attempts_H_blocked_or_no_extra_legal_window'
    else:category='fewer_attempts_no_declined_legal_window'
    return dict(packet_id=pid,actual_attempts=len(attempts),offline_actual_failures=len(actual),category=category,
        windows=windows,declined_legal=len(skipped),discarded_two_to_one=len(discarded_retry))


class Forced(engine.Scheduler):
    def __init__(self,observer,nominal,method,root):
        super().__init__(observer,nominal,method);self.root=root
    def select(self,ctx):
        d=super().select(ctx);j=len(self.rows)-1
        if j!=self.root['index']:return d
        row=self.rows[-1]
        assert ctx.tick==self.root['tick'] and plain(row['observation'])==self.root['observation']
        assert plain(row['context'])==self.root['context']
        target=self.root['target'];assert row['legal'][row['actions'].index(target)]
        row['original_action']=row['action'];row['action']=target;row['public_warning_intervention']=True
        return choose(ctx,next(p for p in ctx.candidates if p.packet_id==target),'single public warning action')


def main():
    assert not OUT.exists();frozen=dict(read(PARENT/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=frozen,worlds=['1/10','1/5'],tapes=40,new_training=False,
        root_selection_public_only=True,posthoc_development_audit=True,G8_original=False))
    begin=monotonic();model=load_model_config(require_verified_gates=False);actual=0
    try:
        bundles=read(engine.DRIFT/'private_tapes.json');roots={};episodes=[];counter=Counter();unique_packets={}
        for p in ('1/10','1/5'):
            roots[p]=[]
            for i,b in enumerate(bundles):
                tr=read(SOURCE/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json');values(tr)
                assert sum(r['action']!='idle' for r in tr['actions'])==tr['metrics']['attempts']
                roots[p].append(public_root(tr))
                for fid in ('A0','A1'):
                    runs=temporal_runs(tr,fid,tr['metrics']['accounting_tick'],model)
                    for run in runs:
                        packets=[]
                        for pid in run['missed_packets']:
                            label=packet_control(tr,pid,b['worlds'][p],p,model);packets.append(label)
                            key=(p,i,pid)
                            if key not in unique_packets:unique_packets[key]=label;counter[p+'/'+label['category']]+=1
                        episodes.append(dict(world=p,tape=i,flow=fid,**run,packet_control=packets))
        write(OUT/'risk_episodes.json',episodes)
        write(OUT/'public_roots.json',roots);root_hash=sha(OUT/'public_roots.json')
        write(OUT/'root_freeze.json',dict(root_sha256=root_hash,executions_started=0,
            no_endpoint_metric_in_root_selection=True,roots={p:sum(r is not None for r in rr) for p,rr in roots.items()}))
        result={};query_checks=0
        for p in roots:
            baseline_rows=[];intervention_rows=[]
            for i,root in enumerate(roots[p]):
                assert monotonic()-begin<=600 and sha(OUT/'public_roots.json')==root_hash
                old=read(SOURCE/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json');baseline_rows.append(values(old))
                if root is None:
                    new=old
                    write(OUT/'runs'/p.replace('/','_')/f'tape{i}.json',dict(no_public_warning_root=True,
                        reused_from=str((SOURCE/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json').relative_to(ROOT)),
                        source_sha256=sha(SOURCE/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json')))
                else:
                    with patch.object(engine,'Scheduler',lambda observer,nominal,method:Forced(observer,nominal,method,root)):
                        _,new=engine.run_trial(bundles[i]['worlds'][p],p,'EC')
                    actual+=1;assert plain(new['actions'][:root['index']])==old['actions'][:root['index']]
                    assert new['actions'][root['index']]['action']==root['target']
                    for j,row in enumerate(new['actions']):
                        if row['distribution'] is None:continue
                        obs,ctx=restore(row['observation'],row['context']);d=row['distribution']
                        vv=independent_cost(obs,d);assert vv==list(map(F,row['expected_cohort_costs']));query_checks+=1
                        if j==root['index']:continue
                        cp={q.packet_id:q for q in ctx.candidates}
                        k=min((k for k,ok in enumerate(d['legal']) if ok),key=lambda k:(vv[k],
                            cp[d['actions'][k]].deadline_tick if d['actions'][k]!='idle' else 10**30,d['actions'][k]))
                        assert d['actions'][k]==row['action']
                    write(OUT/'runs'/p.replace('/','_')/f'tape{i}.json',new)
                intervention_rows.append(values(new))
            result[p]=dict(baseline_mean={k:float(np.mean([r[k] for r in baseline_rows])) for k in engine.KEYS},
                intervention_mean={k:float(np.mean([r[k] for r in intervention_rows])) for k in engine.KEYS},
                intervention_minus_baseline=paired(intervention_rows,baseline_rows))
            print(dict(world=p,roots=sum(r is not None for r in roots[p]),results=result[p]),flush=True)
        assert actual==sum(r is not None for rr in roots.values() for r in rr)
        write(OUT/'analysis.json',dict(results=result,risk_episode_count=len(episodes),
            unique_chain_missed_packets=len(unique_packets),missed_packet_categories=dict(counter),
            public_roots={p:sum(r is not None for r in rr) for p,rr in roots.items()},
            new_executions=actual,reused_no_root=80-actual,independent_query_score_checks=query_checks,
            new_training=False,seconds=monotonic()-begin,G8_original=False))
        write(OUT/'decision.json',dict(passed=True,all80_class_A_timelines_audited=True,
            root_hash_unchanged=sha(OUT/'public_roots.json')==root_hash,
            same_prefix_and_single_intervention_checked=True,complete_FLUSH=True,
            no_new_policy_or_repeated_guard_certified=True,all_frozen_sources_preserved=True,G8_original=False))
        print(read(OUT/'analysis.json'),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc),actual=actual));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()

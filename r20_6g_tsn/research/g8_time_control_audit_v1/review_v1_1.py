"""Independent public-root reconstruction, accounting, and fixed replay review."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
from unittest.mock import patch
from .run import OUT as SOURCE, Forced
from ..g8_public_contract_rule_v1 import run as engine
from ..g8_public_contract_rule_v1.review import independent_cost
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha, plain
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_relation_table_v1_2.run import restore
from ...structured_rl.contracts import make_contract

OUT=BASE/'artifacts/g8_time_control_review_v1_1'


def reconstruct_root(trace):
    # Work directly from serialized public fields, independently of public_root.
    for j,row in enumerate(trace['actions']):
        allowed={a for a,ok in zip(row['actions'],row['legal']) if ok}
        if len(allowed)<2:continue
        cp={p['packet_id']:p for p in row['context']['candidates']}
        fs={v['contract']['flow_id']:v for v in row['observation']['flows']}
        selected=cp.get(row['action'])
        if selected and fs[selected['flow_id']]['contract']['traffic_class']=='A':continue
        candidates=[]
        for pid in allowed-{'idle'}:
            packet=cp[pid];v=fs[packet['flow_id']];c=v['contract'];first=v['first_missed_deadline']
            if c['traffic_class']!='A' or (packet['attempt_count']==0 and first is None):continue
            if first is not None and row['tick']>first+c['survival']:continue
            stop=first+c['survival']+1 if first is not None else packet['deadline_tick']
            candidates.append((stop,packet['deadline_tick'],pid))
        if candidates:
            pid=min(candidates)[2];packet=cp[pid];v=fs[packet['flow_id']]
            return dict(index=j,tick=row['tick'],old_action=row['action'],target=pid,flow=packet['flow_id'],
                attempt_count=packet['attempt_count'],reported_first=v['first_missed_deadline'],
                time_safe=v['time_opportunity_safe'],observation=row['observation'],context=row['context'])
    return None


def first_at(trace,fid,tick):
    events=[]
    for p in trace['packet_outcomes']:
        if p['flow']!=fid:continue
        if p['on_time']:events.append((p['delivery'],0))
        if not p['on_time']:events.append((p['deadline'],1))
    first=None
    for t,kind in sorted(events):
        if t>tick:break
        if kind==0:first=None
        elif first is None:first=t
    return first


def expected_time(obs,raw):
    result=[];nt=sum(v.contract.has_time for v in obs.flows)
    for leaves in raw['leaves']:
        value=F(0)
        for weight,_,u in leaves:
            for i,v in enumerate(obs.flows):
                if not v.contract.has_time:continue
                if raw['time_masks'][i]:
                    prior=v.U
                    if v.first_missed_deadline is not None:
                        prior+=max(0,obs.tick-max(v.watermark,v.first_missed_deadline+v.contract.survival_ticks+1))
                    total=prior+u[i]
                else:total=v.U+obs.tick-v.watermark
                value+=F(weight)*max(F(0),F(total,raw['end'])-v.contract.eta)/nt
        result.append(value)
    return result


def load_intervention(p,i):
    result=read(SOURCE/'runs'/p.replace('/','_')/f'tape{i}.json')
    if 'reused_from' not in result:return result
    path=ROOT/result['reused_from']
    assert path.resolve().is_relative_to(engine.OUT.resolve()) and sha(path)==result['source_sha256']
    return read(path)


def main():
    assert not OUT.exists();frozen=dict(read(SOURCE/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (SOURCE/'delivery_manifest.json',BASE/'artifacts/g8_time_control_review_v1/delivery_manifest.json',Path(__file__)):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=frozen,replay_indices=[0,39],new_training=False,G8_original=False))
    start=monotonic();replays=0
    try:
        answer=read(SOURCE/'analysis.json');roots=read(SOURCE/'public_roots.json')
        assert sha(SOURCE/'public_roots.json')==read(SOURCE/'root_freeze.json')['root_sha256']
        bundles=read(engine.DRIFT/'private_tapes.json');episodes=read(SOURCE/'risk_episodes.json')
        summaries={};root_details=[];nqueries=0;all_rows={};intervals=0;packets=0
        for p in roots:
            baseline=[];interventions=[];counts=Counter();seen=set()
            for i,root in enumerate(roots[p]):
                old=read(engine.OUT/'runs'/p.replace('/','_')/'EC'/f'tape{i}.json')
                new=load_intervention(p,i)
                assert reconstruct_root(old)==root
                for trace in (old,new):
                    assert trace['full_FLUSH'] and trace['nominal_probability']=='1/10'
                    assert trace['online_reference_calls']==0 and trace['decisions']==128
                    assert sum(r['action']!='idle' for r in trace['actions'])==trace['metrics']['attempts']
                baseline.append(from_packets(old['packet_outcomes'],old['metrics']))
                interventions.append(from_packets(new['packet_outcomes'],new['metrics']))
                if root is not None:
                    j=root['index'];assert old['actions'][:j]==new['actions'][:j]
                    assert [k for k,r in enumerate(new['actions']) if r.get('public_warning_intervention')]==[j]
                    assert new['actions'][j]['original_action']==root['old_action']
                    assert new['actions'][j]['action']==root['target']
                    row=old['actions'][j];obs,_=restore(row['observation'],row['context']);d=row['distribution']
                    scores=independent_cost(obs,d);time=expected_time(obs,d)
                    a=d['actions'].index(root['old_action']);b=d['actions'].index(root['target'])
                    v=next(v for v in obs.flows if v.contract.flow_id==root['flow'])
                    onset=root['reported_first']+v.contract.survival_ticks+1 if root['reported_first'] is not None else None
                    root_details.append(dict(world=p,tape=i,index=j,time_safe=root['time_safe'],
                        attempt_count=root['attempt_count'],target_H=row['H'][b],forecast_end=d['end'],risk_onset=onset,
                        chosen_minus_target=dict(local_J=str(scores[a]-scores[b]),
                            time_excess=str(time[a]-time[b]),average_excess=str(scores[a]-scores[b]-time[a]+time[b]))))
                    for k,r in enumerate(new['actions']):
                        assert r['legal'][r['actions'].index(r['action'])]
                        assert all(f['tick']<=r['tick'] for f in r['context']['feedback_history'])
                        if r['distribution'] is None:assert sum(r['legal'])==1;continue
                        oo,cc=restore(r['observation'],r['context']);cost=independent_cost(oo,r['distribution']);nqueries+=1
                        assert cost==list(map(F,r['expected_cohort_costs']))
                        if k==j:continue
                        cp={q.packet_id:q for q in cc.candidates}
                        expected=min((z for z,ok in enumerate(r['legal']) if ok),key=lambda z:(cost[z],
                            cp[r['actions'][z]].deadline_tick if r['actions'][z]!='idle' else 10**30,r['actions'][z]))
                        assert r['action']==r['actions'][expected]
                for fid in ('A0','A1'):
                    ee=[e for e in episodes if e['world']==p and e['tape']==i and e['flow']==fid]
                    assert sum(e['end']-e['onset'] for e in ee)==next(f['U_ticks'] for f in old['metrics']['flows'] if f['flow']==fid)
                    byid={q['packet_id']:q for q in old['packet_outcomes'] if q['flow']==fid}
                    survival=make_contract(fid,'A').survival_ticks
                    for e in ee:
                        intervals+=1;assert e['onset']==e['first_miss']+survival+1
                        assert first_at(old,fid,e['onset'])==e['first_miss']
                        assert not any(q['on_time'] and e['first_miss']<=q['delivery']<e['end'] for q in byid.values())
                        assert e['end']==old['metrics']['accounting_tick'] or any(q['on_time'] and q['delivery']==e['end'] for q in byid.values())
                        members=sorted((q['deadline'],pid) for pid,q in byid.items() if not q['on_time'] and e['first_miss']<=q['deadline']<=e['end'])
                        assert e['missed_packets']==[pid for _,pid in members]
                        for label in e['packet_control']:
                            pid=label['packet_id'];assert (i,pid) not in seen;seen.add((i,pid));packets+=1
                            attempts=sum(r['action']==pid for r in old['actions'])
                            assert attempts==label['actual_attempts']<=2
                            assert not any(bundles[i]['worlds'][p]['private_TB_outcomes'][pid][:attempts])
                            offered=[(j,r) for j,r in enumerate(old['actions']) if pid in r['actions']]
                            assert len(offered)==len(label['windows'])
                            skipped=0
                            for (j,r),w in zip(offered,label['windows']):
                                z=r['actions'].index(pid);chosen=r['action']==pid;legal=r['legal'][z]
                                assert (w['index'],w['tick'],w['H'],w['chosen'],w['H_legal'])==(j,r['tick'],r['H'][z],chosen,legal)
                                assert w['attempts_before']==sum(rr['action']==pid for rr in old['actions'][:j])
                                if legal and not chosen:
                                    skipped+=1;counts['declined_legal_windows']+=1
                                    counts['declined_H_'+str(w['H'])]+=1
                                    counts['declined_time_safe' if w['time_safe'] else 'declined_time_unsafe']+=1
                                    counts['declined_reported_first' if w['reported_first'] is not None else 'declined_no_reported_first']+=1
                                    real_first=first_at(old,fid,r['tick'])
                                    counts['declined_report_matches_actual' if real_first==w['reported_first'] else 'declined_report_differs_actual']+=1
                                    if w['H_EDF_action']==pid:counts['declined_EDF_would_choose']+=1
                            category=('two_failed_attempts' if attempts==2 else 'fewer_attempts_with_declined_H_legal_window' if skipped
                                else 'fewer_attempts_H_blocked_or_no_extra_legal_window' if any(not w['H_legal'] for w in label['windows'])
                                else 'fewer_attempts_no_declined_legal_window')
                            assert category==label['category'];counts[category]+=1
            all_rows[p]=(baseline,interventions)
            for side,rows in (('baseline_mean',baseline),('intervention_mean',interventions)):
                for key in engine.KEYS:
                    assert abs(float(sum(v[key] for v in rows)/40)-answer['results'][p][side][key])<1e-14
            for key in engine.KEYS:
                delta=[b[key]-a[key] for a,b in zip(baseline,interventions)]
                expected=dict(mean=float(sum(delta)/40),min=float(min(delta)),max=float(max(delta)),
                    positive=sum(v>0 for v in delta),negative=sum(v<0 for v in delta),equal=sum(v==0 for v in delta))
                report=answer['results'][p]['intervention_minus_baseline'][key]
                assert all(abs(v-report[k])<1e-14 for k,v in expected.items())
            summaries[p]=dict(counts)
        assert intervals==answer['risk_episode_count'] and packets==answer['unique_chain_missed_packets']
        assert nqueries==answer['independent_query_score_checks']
        for p in roots:
            for i in (0,39):
                root=roots[p][i]
                if root is None:continue
                with patch.object(engine,'Scheduler',lambda observer,nominal,method:Forced(observer,nominal,method,root)):
                    _,tr=engine.run_trial(bundles[i]['worlds'][p],p,'EC')
                old=load_intervention(p,i)
                for key in ('actions','metrics','packet_outcomes','distribution_queries','online_reference_calls'):
                    assert plain(tr[key])==old[key],f'replay {p}/{i}/{key}'
                write(OUT/'replays'/p.replace('/','_')/f'tape{i}.json',tr);replays+=1
        write(OUT/'mechanism.json',dict(window_summary=summaries,root_details=root_details,
            roots_all_safe=all(r['time_safe'] for r in root_details),
            roots_all_forecasts_cover_onset=all(r['risk_onset'] is not None and r['forecast_end']>=r['risk_onset'] for r in root_details),
            roots_time_cost_higher_for_original=sum(F(r['chosen_minus_target']['time_excess'])>0 for r in root_details),
            roots_local_J_lower_for_original=sum(F(r['chosen_minus_target']['local_J'])<0 for r in root_details)))
        write(OUT/'decision.json',dict(review_passed=True,baseline_traces=80,logical_intervention_traces=80,
            independent_public_root_reconstruction=80,independent_full_business_integrals=True,
            risk_intervals=intervals,chain_packets=packets,independent_query_score_checks=nqueries,
            registered_new_replays=replays,no_root_aliases_in_replay_set=4-replays,
            exact_fraction_pair_arithmetic=True,new_training=False,seconds=monotonic()-start,
            continuous_safety_passed=False,RL_independent_gain_verified=False,G8_original=False))
        print(read(OUT/'decision.json'),flush=True);print(read(OUT/'mechanism.json')['window_summary'],flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc),registered_new_replays=replays));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()

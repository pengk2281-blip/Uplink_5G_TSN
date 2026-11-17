from pathlib import Path
from fractions import Fraction as F
from dataclasses import replace
from types import SimpleNamespace as NS
from time import monotonic
import numpy as np
from .run import OUT as SOURCE,BASE,ROOT,KEYS,read,write,sha,plain,run_trial,baseline
from .leaves import Distribution
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_drift_sensitivity_v1.core import OUT as DRIFT
from ..g8_legal_choice_review_v1.run import from_packets
from ..stage8c4j.runtime import margin_action

OUT=BASE/'artifacts/g8_public_contract_rule_review_v1'


def independent_cost(obs,raw):
    nf=len(obs.flows);nt=sum(v.contract.has_time for v in obs.flows);result=[]
    for leaves in raw['leaves']:
        assert sum(F(t[0]) for t in leaves)==1
        expected=F(0)
        for weight,x,u in leaves:
            avg=F(0);time=F(0)
            for i,v in enumerate(obs.flows):
                denominator=v.N+raw['q'][i]
                miss=v.M+raw['q'][i]-x[i]
                assert miss>=0 and 0<=x[i]<=raw['q'][i]
                if denominator:avg+=max(F(0),F(miss,denominator)-v.contract.epsilon)/nf
                if v.contract.has_time:
                    if raw['time_masks'][i]:
                        first=v.first_missed_deadline
                        previous=v.U+(max(0,obs.tick-max(v.watermark,first+v.contract.survival_ticks+1)) if first is not None else 0)
                        amount=previous+u[i]
                    else:amount=v.U+obs.tick-v.watermark
                    time+=max(F(0),F(amount,raw['end'])-v.contract.eta)/nt
            expected+=F(weight)*(avg+time)
        result.append(expected)
    return result


def main():
    assert not OUT.exists();frozen=dict(read(SOURCE/'delivery_manifest.json')['bindings']);verify(frozen)
    for p in (SOURCE/'delivery_manifest.json',Path(__file__)):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=frozen,replay_indices=[0,39],new_training=False,new_labels=0,G8_original=False))
    begin=monotonic()
    try:
        answer=read(SOURCE/'analysis.json');bundles=read(DRIFT/'private_tapes.json')
        rows={p:{} for p in ('1/10','1/5')};count=queries=leaves=margin_checks=0
        action_diffs={p:0 for p in rows}
        for p in rows:
            for method in ('stale','Z_H','C42','C43','C44','EC','margin'):
                rows[p][method]=[]
                for i in range(40):
                    tr=read(SOURCE/'runs'/p.replace('/','_')/method/f'tape{i}.json') if method in ('EC','margin') else baseline(p,method,i)
                    values={k:float(v) for k,v in from_packets(tr['packet_outcomes'],tr['metrics']).items()}
                    rows[p][method].append(values)
                    if method not in ('EC','margin'):continue
                    count+=1;assert tr['full_FLUSH'] and tr['online_reference_calls']==0
                    assert tr['nominal_probability']=='1/10' and len(tr['actions'])==128
                    old=baseline(p,'stale',i)
                    for j,r in enumerate(tr['actions']):
                        obs,ctx=restore(r['observation'],r['context'])
                        assert obs.tick==ctx.tick==r['tick']
                        assert not any(f.tick>ctx.tick for f in ctx.feedback_history)
                        assert r['legal'][r['actions'].index(r['action'])]
                        if method=='EC':action_diffs[p]+=r['action']!=old['actions'][j]['action']
                        if r['distribution'] is not None:
                            queries+=1;raw=r['distribution'];calculated=independent_cost(obs,raw)
                            assert calculated==list(map(F,r['expected_cohort_costs']))
                            assert raw['flow_ids']==[v.contract.flow_id for v in obs.flows]
                            cp={q.packet_id:q for q in ctx.candidates}
                            selected=min((k for k,ok in enumerate(raw['legal']) if ok),key=lambda k:(calculated[k],
                                cp[raw['actions'][k]].deadline_tick if raw['actions'][k]!='idle' else 10**30,raw['actions'][k]))
                            assert raw['actions'][selected]==r['action']
                            leaves+=sum(len(rr) for rr in raw['leaves'])
                        elif sum(r['legal'])>1:
                            assert method=='margin'
                            assert margin_action(obs,NS(action_ids=tuple(r['actions']),legal_mask=tuple(r['legal'])),ctx)==r['action']
                            margin_checks+=1
                        else:assert sum(r['legal'])==1
                for key in KEYS:
                    assert abs(sum(v[key] for v in rows[p][method])/40-answer['means'][p][method][key])<1e-14
        for p in rows:
            for name,report in answer['paired'][p].items():
                a,b=name.split('_minus_')
                for key in KEYS:
                    delta=[v[key]-w[key] for v,w in zip(rows[p][a],rows[p][b])]
                    calculated=dict(mean=sum(delta)/40,min=min(delta),max=max(delta),positive=sum(x>1e-14 for x in delta),
                        negative=sum(x < -1e-14 for x in delta),equal=sum(abs(x)<=1e-14 for x in delta))
                    assert all(abs(value-report[key][field])<1e-14 for field,value in calculated.items())
        assert count==160 and queries==answer['distribution_queries']==answer['post_trajectory_reference_calls']
        replays=0
        for p in rows:
            for method in ('EC','margin'):
                for i in (0,39):
                    _,tr=run_trial(bundles[i]['worlds'][p],p,method)
                    old=read(SOURCE/'runs'/p.replace('/','_')/method/f'tape{i}.json')
                    for key in ('actions','metrics','packet_outcomes','distribution_queries','online_reference_calls'):
                        assert plain(tr[key])==old[key],f'replay {p}/{method}/{i}/{key}'
                    write(OUT/'replays'/p.replace('/','_')/method/f'tape{i}.json',tr);replays+=1
        write(OUT/'decision.json',dict(review_passed=True,checked_new_traces=count,reused_traces=400,
            exact_public_cohort_query_scores=queries,weighted_terminal_outcomes_checked=leaves,
            inherited_margin_semantics_checks=margin_checks,EC_vs_teacher_same_tick_differences=action_diffs,
            independent_business_integrals=True,independent_paired_arithmetic=True,registered_replays=replays,
            new_training=False,new_labels=0,seconds=monotonic()-begin,G8_original=False))
        table='\n'.join(f"|{m}|{answer['means']['1/10'][m]['business_J']*100:.6f}%|"
            f"{answer['means']['1/5'][m]['business_J']*100:.6f}%|"
            f"{answer['means']['1/5'][m]['time_excess']*100:.6f}%|"
            f"{answer['means']['1/5'][m]['worst_flow_miss']*100:.4f}%|" for m in ('stale','Z_H','margin','EC','C42','C43','C44'))
        text=f'''# 公开合同期望规则完整对照

旧40组开发坐标，两概率世界；EC与margin新增160次完整执行，其余400条既有轨迹复用。名义p固定0.1，未训练、未增加标签、未访问认证。EC是公开cohort局部期望目标，不是全未来J最优。

|方法|p=0.1的J↓|p=0.2的J↓|p=0.2时间超额↓|p=0.2最差流↓|
|---|---:|---:|---:|---:|
{table}

全部新轨迹的报文失期与可用性积分、{queries}次联合分布目标、{leaves}个带权终端结果及完整配对算术核对。margin与既有B5语义一致，{margin_checks}个多动作状态通过；固定0/39索引8次完整重放一致。EC按tick动作差仅是不同政策各自状态上的序列差，不是共同根因果归因。

全部方向和指标保留在analysis.json；若J改善伴随时间或最差流恶化，不作全面优势。原G8保持false。
'''
        with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write(text)
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()

from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace as NS
from ..g8_load_drift_v1.run import OUT as SOURCE,trace
from ..g8_load_drift_v1.equivalence import OUT as PARENT
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import seal,verify
from ..stage8c4h.replay import unavailable_segments,between
from ...structured_rl.contracts import make_contract

OUT=BASE/'artifacts/g8_gap_attribution_audit_v1'
REPORT=BASE/'docs/G8_REMAINING_GAP_ANALYSIS_20261015.md'


def main():
    assert not OUT.exists();frozen=dict(read(PARENT/'delivery_manifest.json')['bindings']);verify(frozen)
    for p in (PARENT/'delivery_manifest.json',Path(__file__),BASE/'research/g8_public_arrival_lookahead_v1/model.py',
              BASE/'research/g8_continuation_attribution_v1/public_dp.py',BASE/'research/stage8c4h/replay.py'):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    source_bound=read(SOURCE/'delivery_manifest.json')['bindings']
    for method in ('history','recent','oracle','EC4'):
        for i in range(40):
            p=SOURCE/'runs'/method/f'tape{i}.json';k=p.relative_to(ROOT).as_posix()
            assert sha(p)==source_bound[k];frozen[k]=source_bound[k]
    write(OUT/'entry.json',dict(bindings=frozen,posthoc_descriptive_audit=True,new_rollouts=0,training=False,G8_original=False))
    try:
        facts={};per_coordinate=[];alltraces={}
        for method in ('history','recent','oracle','EC4'):
            totals=Counter();edf=Counter();horizons=Counter();alltraces[method]=[]
            for i in range(40):
                tr=trace(method,i);alltraces[method].append(tr);h=tr['metrics']['accounting_tick'];local=Counter()
                cc={fid:make_contract(fid,fid[0]) for fid in ('A0','A1','B0','B1')}
                fake=NS(observer=NS(contracts=cc),packets={p['packet_id']:NS(flow_id=p['flow'],on_time=p['on_time'],
                    delivery_tick=p['delivery'],deadline_tick=p['deadline']) for p in tr['packet_outcomes']})
                for fid in ('A0','A1'):
                    seg=unavailable_segments(fake,fid,h)
                    for name,a,b in (('before24',0,24*30720),('24to32',24*30720,32*30720),('after32',32*30720,h)):
                        local[name]+=between(seg,a,b)
                    assert between(seg,0,h)==next(f['U_ticks'] for f in tr['metrics']['flows'] if f['flow']==fid)
                totals.update(local)
                for row in tr['actions']:
                    cp={p['packet_id']:p['deadline_tick'] for p in row['context']['candidates']}
                    aa=[a for a,b in zip(row['actions'],row['legal']) if b]
                    chosen=min(aa,key=lambda a:(cp.get(a,10**30),a));phase='after32' if row['tick']>=32*30720 else 'before32'
                    edf[phase+'/decisions']+=1;edf[phase+'/action_differences']+=chosen!=row['action']
                    if row['vectors'] is not None:
                        horizons['queries']+=1;horizons['beyond_actual_FLUSH']+=row['end']>h
                        horizons['beyond_public_session']+=row['end']>64*30720
                per_coordinate.append(dict(method=method,index=i,U_ticks=dict(local)))
            facts[method]=dict(U_ticks=dict(totals),fraction_of_U_before32=str(F(totals['before24']+totals['24to32'],sum(totals.values()))),
                EDF_differences_on_actual_states=dict(edf),prediction_endpoints=dict(horizons))
        prefix=0;first=[]
        for a,b in zip(alltraces['history'],alltraces['recent']):
            dd=[x['tick'] for x,y in zip(a['actions'],b['actions']) if x['action']!=y['action']]
            prefix+=not any(t<32*30720 for t in dd)
            if dd:first.append(min(dd))
        facts['common_prefix']=dict(coordinates_equal_before32=prefix,earliest_first_difference_ms=min(first)/30720,
                                     latest_first_difference_ms=max(first)/30720)
        local=read(BASE/'artifacts/g8_load_drift_delivery_v1/matched_state_diagnostics.json')['model_tradeoffs']
        facts['local_model_tradeoffs']=local
        write(OUT/'facts.json',facts);write(OUT/'time_partition_by_coordinate.json',per_coordinate)
        report=f'''# 剩余差距归因与下一步研究决定

2026-10-15。**目前证据最强的是“当前目标与决策产生指标交换”，其次是待检验的时域/终端与EDF后续限制；尚不能证明交换不可避免，更不能因此宣称RL必要。** 本轮只复核已封存数据与代码，无新场景、轨迹、训练或认证访问。

## 已验证事实与尚未成立的归因

|解释|已有证据|证据边界|
|---|---|---|
|到达预测不准|近期规则与真实未来参照40/40轨迹、5120次动作完全一致|到达信息已足以复现当前八机会规则；不等于全策略最优|
|当前目标作指标交换|119个共同状态的严格J改进全部提高预测时间项，五项同时不劣为0|证明当前候选比较在取舍，不能证明不存在另一条联合改进政策|
|EDF后续限制|recent漂移后267/2560个实际动作不同于当时H保护EDF|只是实际政策不同的线索；未作共同根替换，不能认定它造成了业务退化|
|预测时域/终端限制|当前只展开八机会；recent有54/927个查询终点越过实际会话FLUSH终点|是目标终点不对齐的代码事实，不证明其导致全部差距；先统一评价终点再作深度比较|

J仅包含平均合同正超额与时间正超额之和。最差流、按时率、合同满足率不在这个标量中；即使准确优化全程J，也不能保证六项联合不劣。当前还在局部终点用N、M和U/终点计算目标，而最终报告在完整会话结算；局部每份报文的合同边际权重与最终分母可能不同。故“J下降但联合未过”有明确的目标解释，不必先归咎于学习能力。

短时域与EDF不是互斥解释。八机会模型预测后续按EDF，实际每窗口重算；局部终点还改变统计分母与风险积分。直接把8改成16，或把EDF换成RL，将同时改变多个因素，无法可靠归因。历史四机会/已知cohort的DP证书不能迁移成当前含未来到达、八机会及新根的无解证明。

## 时间指标还包含一个重要的共同前缀

history的原始不可用时长U中，漂移前占**{float(F(facts['history']['fraction_of_U_before32']))*100:.4f}%**；recent/oracle为**{float(F(facts['recent']['fraction_of_U_before32']))*100:.4f}%**。三者漂移前动作在全部40坐标相同，最早首个差异为{min(first)/30720:.6f}ms，已经晚于32ms。漂移后不能追回已经发生的U，不能把完整会话的全部时间损失归因于漂移适应。

这一点不推翻本轮负面结果：后32ms时间超额仍由0.063350%升为0.126701%，J由1.782100%升为1.806388%。因此不是单纯被共同前缀掩盖了一个明确正号。上述占比按原始U积分计算，不冒称非线性正超额指标可逐段相加。

## 建议只保留一次同场景的收尾诊断

研究问题限定为：在原负载漂移机制、原40开发坐标和相同信息限制下，是否存在当前规则遗漏的联合收益空间。根按公开条件固定为每坐标32ms后首个多H合法竞争状态，不按终点、失期或正号挑选。先核对可服务日历、FLUSH终点和指标结算；所有候选最终在同一终点、同一报文集合评价。离线未来生成参照不得进入可部署控制器，也不得读取未来解码。

1. **先隔离EDF限制。** 在完全相同八机会模型中，对比固定EDF后续与允许反馈条件分支的精确动态规划（DP）。分别报告标量J差距和联合可达性；联合问题可用有限MDP的状态—动作占用概率线性规划，约束平均合同、最差流、未按时数、合同不满足率不劣，再最小化时间。仅J变小不是通过。
2. **再隔离短时域与终端影响。** 仅固定一个延长幅度，例如8→12机会，额外覆盖一个2ms生存时间窗口；不扫描更多深度。所有短/长方案都在统一较长终点结算，短方案到其控制终点后接同一固定尾策略。这样识别的是规划/控制时域的影响；局部归一化变化也应单列，不能把全部增益写成“多看见未来信息”。近会话末端必须封顶实际结算终点。
3. **只在局部存在联合空间时复核整段。** 局部DP不是64ms上界。先让一个非学习的滚动改进规则利用该空间，再跑同40坐标完整会话和固定半批。若局部也没有联合空间，或整段仍只有交换，则停止本分支；若计算保护触发，记为未知，不能以超时冒充不可达或RL必要。预先限制这次诊断资源，不追加深度/场景/种子追正号。

这是一项候选收尾实验，**本轮未执行DP、线性规划或延长时域，也没有确认联合空间存在**。若时间有限，可直接接受现有边界结论，不必为保RL标题而完成它。

## RL是否还值得验证

目前仍可保留的假设是：RL的终端反馈/价值函数可能近似跨窗口长期代价，并用摊销计算替代昂贵的逐状态规划。此假设须先有可实现联合收益和规划成本证据。它既不是“规则不能适应”，也不是“预测有误所以RL能赢”。价值函数同样受信息、目标和样本误差限制。

即使该假设成立，也必须比较低成本滚动规则、DP教师蒸馏的行为克隆、监督终端价值回归，以及同初始化冻结RL；若同样的信息与预算下BC/价值回归已复现增益，只能支持学习型近似规划，不能声称RL独立优势。旧实验BC已优于普通RL，旧小规则还更快，不能将它们排除。

**当前决定：不启动RL，不换场景；最多完成上述一次同机制、可停止的归因实验。** 只有联合收益空间明确、廉价强规则/监督学习仍有实测差距，才值得检验RL能否通过奖励闭环产生额外策略改进。没有这些条件，就收敛为建模、公开状态、规则机制与适用边界。原G8仍未通过。
'''
        assert not REPORT.exists();REPORT.write_text(report,encoding='utf-8');frozen[REPORT.relative_to(ROOT).as_posix()]=sha(REPORT)
        write(OUT/'decision.json',dict(audit_completed=True,new_rollouts=0,training=False,DP_or_horizon_experiment_executed=False,
             EDF_causal_attribution_established=False,unavoidable_tradeoff_proved=False,RL_independent_gain_established=False,G8_original=False))
    finally:seal(OUT,frozen)
    verify(read(OUT/'delivery_manifest.json')['bindings']);print(REPORT,flush=True)


if __name__=='__main__':main()

"""Final aggregation uses only exact witnesses, with baseline for other roots."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from statistics import mean
import platform,numpy,scipy
from .run import OUT as SOURCE,PRE,PROTO
from .review import OUT as REVIEW
from .repair import OUT as REPAIR
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import seal,verify

OUT=BASE/'artifacts/g8_planning_value_delivery_v1'
REPORT=BASE/'docs/G8_PLANNING_VALUE_FINDINGS_20261015.md'


def main():
    assert not OUT.exists() and read(REPAIR/'decision.json')['completed']
    frozen={p.relative_to(ROOT).as_posix():sha(p) for p in (PRE/'delivery_manifest.json',SOURCE/'delivery_manifest.json',REVIEW/'delivery_manifest.json',REPAIR/'delivery_manifest.json',PROTO,Path(__file__))}
    for source in (PRE,SOURCE,REVIEW,REPAIR):
        for k,v in read(source/'delivery_manifest.json')['bindings'].items():
            if k.startswith(source.relative_to(ROOT).as_posix()+'/'):assert sha(ROOT/k)==v
    write(OUT/'entry.json',dict(bindings=frozen,ancestry_transitively_bound=True,
        aggregation='exact joint policy if verified, otherwise F8 baseline; no numerical candidate treated as feasible',G8_original=False))
    try:
        rr=read(SOURCE/'all_results.json');decision=read(SOURCE/'decision.json');review=read(REVIEW/'decision.json');repair=read(REPAIR/'decision.json')
        patches={(r['index'],r['target']):r for r in read(REPAIR/'recovered_witnesses.json')}
        native8=Counter();native12=Counter();common_counts=Counter();accepted=[];meanvectors={p:[] for p in ('F8','F12','D8','D12','verified_or_F8')}
        gains=[];small8=[];mat=Counter();cost8=[];cost12=[];positive_by_half=Counter()
        for r in rr:
            i=r['index'];a=r['depths']['8'];b=r['depths']['12']
            native8[a['joint']['status']]+=1
            if a['joint']['status']=='certified_gain_at_most_1e-8':small8.append(F(a['joint']['certificate']['time_gain_upper_bound']))
            bp=patches.get((i,'native12'));native12[bp['status'] if bp else b['joint']['status']]+=1
            cost8.append(a['seconds']);cost12.append(b['seconds'])
            c=r['common12'];old=c['joint_vs_F8'];patch=patches.get((i,'common12'))
            status=patch['status'] if patch else old['status'];common_counts[status]+=1
            for p in ('F8','F12','D8','D12'):meanvectors[p].append(tuple(map(F,c['vectors'][p])))
            baseline=meanvectors['F8'][-1]
            candidate=tuple(map(F,patch['candidate'] if patch else old['candidate']))
            good=status=='exact_joint_witness'
            if good:
                assert all(candidate[k]<=baseline[k] for k in (0,2,3,4)) and candidate[1]<baseline[1]
                gains.append(baseline[1]-candidate[1]);positive_by_half['first20' if i<20 else 'second20']+=1
            chosen=candidate if good else baseline;meanvectors['verified_or_F8'].append(chosen)
            accepted.append(dict(index=i,status=status,uses_verified_candidate=good,F8=baseline,chosen=chosen,
                repair_reference=(i,'common12') if patch else None))
            mat['D8_joint']+=c['D8_joint_vs_F8'];mat['D12_joint']+=c['D12_joint_vs_F8']
            for p in ('F12','D8','D12'):
                v=meanvectors[p][-1];mat[p+'_J_improves']+=v[0]+v[1]<baseline[0]+baseline[1]
        averages={p:tuple(sum(v[k] for v in vv)/len(vv) for k in range(5)) for p,vv in meanvectors.items()}
        totalgain=averages['F8'][1]-averages['verified_or_F8'][1]
        summary=dict(native8_statuses=dict(native8),native12_statuses_after_exact_recovery=dict(native12),
            common12_statuses_after_exact_recovery=dict(common_counts),positive_witnesses=len(gains),positive_by_half=dict(positive_by_half),
            common12_unconstrained_DP= dict(mat),common12_mean_vectors={p:list(map(str,v)) for p,v in averages.items()},
            verified_gain_per_positive_root=dict(minimum=str(min(gains)),mean=str(sum(gains)/len(gains)),maximum=str(max(gains))) if gains else None,
            all40_model_gain_with_baseline_fallback=str(totalgain),maximum_gain_bound_on_23_tiny8_cases=str(max(small8)) if small8 else None,
            mean_native_graph_and_LP_seconds=dict(depth8=mean(cost8),depth12=mean(cost12)),
            scope='conditional finite-model expectations with offline future arrivals, not full64ms business gain',
            python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__)
        write(OUT/'research_summary.json',summary)
        from ..g8_public_contract_rule_v1.run import rational
        write(OUT/'verified_common12_policies.json',rational(dict(posthoc_explanatory_aggregation=True,rows=accepted)))
        table='|同一12机会终点|J↓|平均合同超额↓|时间超额↓|最差流失期率↓|未按时数↓|合同满足率↑|\n|---|---:|---:|---:|---:|---:|---:|\n'
        for p,v in averages.items():
            table+=f'|{p}|{float(v[0]+v[1])*100:.8f}%|{float(v[0])*100:.8f}%|{float(v[1])*100:.8f}%|{float(v[2])*100:.6f}%|{float(v[3]):.6f}|{(1-float(v[4]))*100:.6f}%|\n'
        report=f'''# 继续检验RL研究价值：同场景的长期约束规划证据

2026-10-15。**本轮找到原八机会代理遗漏的条件期望联合收益空间，因而“长期价值近似”仍有值得验证的研究支点；尚未证明因果部署收益，更未证明RL独立优势。** 没有更换负载、概率、业务合同或随机坐标，没有训练或认证集访问。原G8=false。

## 本轮到底检验了什么

复用既有负载漂移：四流、前32ms半负载后恢复旧强度、p=0.1。全部40旧开发坐标各取32ms后第一个公开多H合法根，先冻结输入再计算。只比较8与12个UL机会；增加的4机会对应2ms生存时间窗口。保留H约束，不知道未来解码，可根据已经发生的反馈选择后续动作。

F8/F12分别在自己的终点最小化J选择首动作，其后固定EDF。D8/D12是对应终点最小化期望J的完整反馈DP。统一评价时，D8前8步用其DP政策，之后接EDF，其他政策也在共同12机会终点结算，相同报文集合、公开会话终点封顶。这样比较控制时域与终端目标；不能把两者混称为纯未来信息增益。

**所有规划仍使用离线真实未来生成元数据。** 它是乐观模型诊断，不是可部署控制器。原pending/接收报告/名义物理模型也保持不变，未计算真实64ms全局上界。40个根来自同一到达机制，不是40种独立业务场景。

## 主要发现一：短时域中，多数根确实缺少联合空间

8机会结果：{dict(native8)}。其中1根已有严格联合见证，16根得到精确的无严格改善证书；其余23根的最大有理上界为{max(small8) if small8 else '未知'}，约{float(max(small8)) if small8 else 0:.6g}绝对比例。**后23根只可称收益上界极小，不能改写成严格无解。** 不能一概说八机会完全没有联合空间。

该联合问题并非只优化J：要求平均合同超额、期望最差流失期率、未按时数与合同不满足比例均不增，再降低时间。每个根的总报文数固定，未按时数不增即按时率不降；平均合同与时间不增也保证J不增。允许随机反馈政策，因此精确不可能证书也覆盖这类随机化。

## 主要发现二：长时域与联合约束共同释放了空间

12机会相对自己的EDF12参考，经过精确恢复后的状态为{dict(native12)}。但EDF12可能本身比短政策更差，所以主解释采用共同12终点、相对F8的比较：**{len(gains)}/40根有严格联合改善，13/40根有精确不能严格改善时间的证书**，其余状态见{dict(common_counts)}。不能将相对较弱EDF12的改善冒称全部优于短时域。

每个正例时间超额改进为{float(min(gains))*100 if gains else 0:.8f}至{float(max(gains))*100 if gains else 0:.8f}个百分点，均值{float(sum(gains)/len(gains))*100 if gains else 0:.8f}个百分点。固定前/后20根分别有{positive_by_half['first20']}/{positive_by_half['second20']}个精确见证；这只是条件模型两半均有见证，不是完整业务或独立确认通过。

{table}

verified_or_F8仅在候选通过精确联合检查时采用，否则回退F8；其40根模型均值时间改善{float(totalgain)*100:.8f}个百分点。该行是解释性的可行聚合，**不是新增完整轨迹试验**，也不是按真实解码得分挑种子。根、物理随机性及对照均未改变。

这批指标是原公开状态之后、累计至共同模型终点的条件期望。未按时数包含已结算前缀；窗口以外的报文与风险仍存在。局部改进可能向终点之后转移代价，绝不能外推成64ms收益。绝对增益目前很小，不能仅凭正号就宣布论文主线获救。

## 主要发现三：普通标量奖励不会自动得到联合收益

8/12机会DP-J分别在27/40、40/40根降低各自终点J，直接联合改善分别为0/40、1/40。统一终点下D8、D12相对F8直接满足联合标准均为0/40。**所以不是“把PPO训久一点”或“单纯把规划拉长”就能兑现这批联合空间。** 选择联合可行政策，而非只追求更小J，是结果成立的关键。

同一12机会下，联合政策能改进EDF12，支持EDF固定后续在模型内有局限；共同终点相对F8也存在正例，支持时域/终端及多指标选择的共同作用。尚未完成真实滚动政策的共同根干预，因此仍不能宣布已因果定位完整系统退化来自EDF。

## 为什么数值解没有被直接当作证据

最初2根的LP浮点候选存在约束正偏差，未予通过。随后仅在已有两个混合状态的活跃动作支持内，枚举4个确定性政策及基准的有理凸组合顶点；所有成本和约束精确重算，恢复了{repair['exact_joint_recoveries']}个“根×参考”见证。没有增加模型、数据、时域或训练，也没有放宽约束。

其余见证同样用有理概率独立前/后向计算。无改善证书使用非负有理对偶权重与全图Bellman最小值，数值求解器的成功或超时本身不作证明。原数值未知记录保留，精确恢复在后继交付中另存。

## 对RL研究价值的更新

此前只有“预测更准却仍交换指标”，现在新增了**同机制、较长控制时域与联合约束下可改进的条件期望见证**。这足以支持进一步检验长期价值，但不足以支持启动大规模RL或宣称不可替代。尤其是奖励仍若仅为J，精确DP都可能偏离联合目标，RL不能自动解决目标定义问题。

下一步应先跨过两个门槛：

1. **因果可实现性。** 用同一近期预测与公开TX/ACK/接收报告构建滚动约束规则，禁止读取真实未来到达。未建模到达必须显式处理；若收益依赖离线未来信息，就不能要求RL凭奖励恢复不可知未来。
2. **完整业务收益。** 在原40坐标完整64ms执行，总体及固定两半批保持J/合同/最差流/按时率不劣并降低时间，记录CPU成本和约束回退。若局部正号消失或只交换指标，就停止该分支。当前没有执行这些新轨迹。

只有上述通过，才比较BC蒸馏、监督终端价值回归与同预算RL/冻结RL。此时可检验的RL贡献是“用真实终端反馈改进跨窗口价值或政策”，不是规则不会适应。若监督学习已经复现收益，应归为学习型约束规划；若廉价规则已足够，则规则贡献成立。单一固定漂移时刻也不能证明一般在线适应，后续确认须避免记住时间表。

## 完整性、成本与复核

全部40根×2时域=80图完成，无截断、保护上限触发或图失败。正式275.938秒（含0/39预检复用，未重复），8/12原生图与LP处理均值{mean(cost8):.3f}/{mean(cost12):.3f}秒；这是精确有理原型成本，不能据此证明所有规则在线不可能。CPU时间未扣入物理时钟。

独立检查80图、{review['transition_edges_checked']}条转移边、120个候选/有理界；固定0/39×8/12的EDF和DP政策8组，经独立接收器{review['independent_receiver_terminal_branches']}终端分支复核。精确恢复另核查{repair['independent_component_policies']}个确定性组件、{repair['receiver_terminal_branches']}终端分支。原始源与凭证保留，独立复核{review['seconds']:.3f}秒、数值候选有理恢复{repair['seconds']:.3f}秒。没有新增环境轨迹、训练、新确认集或G8认证访问。

**当前结论：值得继续的是因果、完整结算下的长期约束规划验证；RL独立优势仍是待检验假设。** 原G8与连续安全未通过保持。证据：冻结协议G8_PLANNING_VALUE_V1_PROTOCOL.md；artifacts/g8_planning_value_v1（原图/政策/LP）；g8_planning_value_review_v1（独立核查）；g8_planning_value_rational_repair_v1（精确恢复）；本交付research_summary.json及verified_common12_policies.json。close.py为未执行汇总草稿，以本finalize.py为准。
'''
        assert not REPORT.exists();REPORT.write_text(report,encoding='utf-8');frozen[REPORT.relative_to(ROOT).as_posix()]=sha(REPORT)
        write(OUT/'decision.json',dict(completed=True,finite_model_joint_witnesses=len(gains),causal_deployment_gain_established=False,
             RL_independent_gain_established=False,new_rollouts=0,training=False,G8_original=False))
    finally:seal(OUT,frozen)
    verify(read(OUT/'delivery_manifest.json')['bindings']);print(REPORT,flush=True)


if __name__=='__main__':main()

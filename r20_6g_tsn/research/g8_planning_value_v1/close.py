from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from statistics import mean
import platform,scipy,numpy
from .run import OUT as SOURCE,PRE,PROTO
from .review import OUT as REVIEW
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import seal,verify

OUT=BASE/'artifacts/g8_planning_value_delivery_v1'
REPORT=BASE/'docs/G8_PLANNING_VALUE_FINDINGS_20261015.md'


def main():
    assert not OUT.exists() and read(REVIEW/'decision.json')['review_passed']
    frozen={p.relative_to(ROOT).as_posix():sha(p) for p in (PRE/'delivery_manifest.json',SOURCE/'delivery_manifest.json',REVIEW/'delivery_manifest.json',PROTO,Path(__file__))}
    for source in (PRE,SOURCE,REVIEW):
        for k,v in read(source/'delivery_manifest.json')['bindings'].items():
            if k.startswith(source.relative_to(ROOT).as_posix()+'/'):assert sha(ROOT/k)==v
    write(OUT/'entry.json',dict(bindings=frozen,ancestry_transitively_bound=True,training=False,G8_original=False))
    try:
        results=read(SOURCE/'all_results.json');summary=read(SOURCE/'summary.json');decision=read(SOURCE/'decision.json');review=read(REVIEW/'decision.json')
        common=[r for r in results if r['common12']['status']=='complete'];gains=[];lpcounts=Counter();matrix=Counter();mixtures=[]
        for r in common:
            c=r['common12'];lp=c['joint_vs_F8'];lpcounts[lp['status']]+=1
            if lp.get('candidate_exact_joint'):gains.append(F(lp['candidate_time_gain']))
            for key in ('D8_joint_vs_F8','D12_joint_vs_F8'):matrix[key]+=c[key]
            for policy in ('F12','D8','D12'):
                a=list(map(F,c['vectors']['F8']));b=list(map(F,c['vectors'][policy]))
                matrix[policy+'_J_improves']+=b[0]+b[1]<a[0]+a[1]
            mixtures.append(sum(len(v)>1 for v in lp.get('candidate_policy',{}).values()))
        bounds8=[F(r['depths']['8']['joint']['certificate']['time_gain_upper_bound']) for r in results
                 if r['depths']['8']['status']=='complete' and 'certificate' in r['depths']['8']['joint']]
        write(OUT/'research_summary.json',dict(native=summary,common12_cases=len(common),common12_joint_statuses=dict(lpcounts),
            common12_policy_comparisons=dict(matrix),exact_joint_time_gain=dict(count=len(gains),minimum=str(min(gains)) if gains else None,
                mean=str(sum(gains,F(0))/len(gains)) if gains else None,maximum=str(max(gains)) if gains else None),
            maximum_depth8_joint_gain_upper_bound=str(max(bounds8)) if bounds8 else None,
            candidate_policy_randomized_nodes=mixtures,python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__))
        if common:
            table='|共同12机会终点，模型内累计指标|平均合同超额↓|时间超额↓|最差流失期率↓|未按时数↓|合同满足率↑|\n|---|---:|---:|---:|---:|---:|\n'
            for policy in ('F8','F12','D8','D12','LP12_joint'):
                vv=[tuple(map(F,r['common12']['joint_vs_F8']['candidate'] if policy=='LP12_joint' else r['common12']['vectors'][policy])) for r in common]
                vals=[sum(v[k] for v in vv)/len(vv) for k in range(5)]
                table+=f'|{policy}|{float(vals[0])*100:.8f}%|{float(vals[1])*100:.8f}%|{float(vals[2])*100:.6f}%|{float(vals[3]):.6f}|{(1-float(vals[4]))*100:.6f}%|\n'
        else:table='没有完整的共同终点评价，不能进行时域归因。'
        positive=bool(gains)
        conclusion=('找到此前规则遗漏的有限模型联合收益空间；长期规划值得进一步核查，但RL独立收益仍未证明。' if positive else
                    '本轮没有得到经精确复核的联合改善见证；不能据此启动RL，未知项亦不得当作不可达。')
        report=f'''# 同场景规划价值检验：EDF、时域、指标权衡与RL准入

2026-10-15。**{conclusion}** 原负载机制、40旧开发坐标、合同、资源和p=0.1全部保持；没有新场景、训练、真实未来解码输入或认证集访问。

## 研究问题与本轮边界

前轮已证明近期到达预测可以复现旧八机会规则的未来参照动作，但没有联合业务收益。本轮检验：失败是否仅因当前规则/时域遗漏了政策空间，而非所有策略都只能交换指标。40根均按公开条件取history轨迹32ms后首个多H合法状态，先冻结pure_inputs.json再计算；没有按终点挑根。

8/12机会分别增加一个固定2ms生存时间窗口，不扫描更多深度。F8/F12分别按自身终点J选择首动作，之后固定H保护EDF；D8/D12为相应终点最小化期望J的完整反馈动态规划。共同终点评价时，D8前8步按其政策、之后接EDF；F8/F12接同一EDF后续，全部在12机会终点、同一报文集合结算并封顶公开会话终点。该差异包括控制时域与终端归一化，不能只归因为多看见未来信息。

**未来生成元数据仅用于离线乐观诊断。** DP/LP不知道未来解码，只能按已发生反馈分支；但它知道实际未来到达，因此不等于同信息可部署收益。原接收报告、pending报文处理及H约束沿用既有有限模型，也不是完整真实系统上界。

## 完整覆盖与联合可达性

共尝试40根×2时域=80个图，状态为：8机会{summary['8']['statuses']}；12机会{summary['12']['statuses']}。未知/失败原样保留。8机会联合求解状态{summary['8']['joint_statuses']}；12机会相对F12为{summary['12']['joint_statuses']}；共同12终点相对F8为{dict(lpcounts)}。

8机会精确DP-J改进{summary['8']['DP_J_strict_improvements']}根，直接同时改善时间及其他四项{summary['8']['DP_J_exact_joint']}根。12机会相应为{summary['12']['DP_J_strict_improvements']}/{summary['12']['DP_J_exact_joint']}根。**单纯最小化J仍不能保证联合目标；增加时域不自动解决目标选择。**

联合LP允许随机反馈政策，在平均合同超额、期望最差流失期率、未按时数、合同不满足比例不增时最小化时间。候选策略的所有概率转为有理数，完整前向/后向重算后才判为精确见证。另将对偶乘子转为非负有理数，通过全图精确Bellman最小值给出可改善上界；数值求解器报告成功本身不当作证明。

8机会的最大联合时间改善有理上界为{str(max(bounds8)) if bounds8 else '未知'}，约{float(max(bounds8)) if bounds8 else float('nan'):.6g}（绝对比例）。上界正但微小时只说明最大收益极小，**不能改写成已严格证明无解**。

## 同终点评价

{table}

上述为原公开状态之后的条件期望、结算至共同模型终点的累计代理指标，**不是新增40条完整64ms业务轨迹**。原始历史U不会被追回。期望最差流与合同满足的定义也只针对该有限模型终端集合，不能当作端到端认证。

共同终点中，D8/D12相对F8直接满足联合标准为{matrix['D8_joint_vs_F8']}/{matrix['D12_joint_vs_F8']}根；联合LP的精确见证{len(gains)}根。见证时间超额改进范围{float(min(gains))*100 if gains else 0:.8f}至{float(max(gains))*100 if gains else 0:.8f}个百分点，均值{float(sum(gains,F(0))/len(gains))*100 if gains else 0:.8f}个百分点。**绝对增益与模型范围必须同时报告，不能仅凭有正号就扩大研究主张。**

## 结果如何修正此前判断

1. 指标交换不是在所有有限政策空间中都不可避免。若12机会联合见证通过，而8机会改善上界近零，则支持“较长控制时域+联合约束”存在旧代理未利用的空间；不推翻旧四机会/不同cohort的证书。
2. EDF是否限制可见于同一12机会下LP相对F12的结果；这仍是预测模型内政策比较，不能直接证明实际滚动规则的EDF失配造成了完整退化。
3. 无约束DP-J与联合LP应分开。如果前者有更低J却仍损害时间，直接训练同一个标量奖励的普通PPO没有理由自动走向联合可行政策。要研究的是长期价值与多指标约束，而不是继续增加训练轮数。
4. 局部终点之后仍有报文/风险，收益可能受窗口边界影响。只有因果预测、真实逐窗口执行与完整64ms结算重复通过，才可升级成业务收益。单一固定漂移时刻也不能证明一般在线适应。

## 下一步与RL的具体位置

**不立刻启动RL。** 若本轮存在联合见证，下一步先用相同近期因果预测重建参考政策，检查其是否依赖尚不可得的未来到达；再将有限政策滚动执行或作低成本约束规则，复核原40坐标完整会话与固定半批。随机策略必须保留概率，贪心化可能破坏联合约束。若局部正号在因果信息或完整结算中消失，就停止该分支。

只有完整联合收益成立且直接规划代价过高，才比较BC蒸馏、监督终端价值回归与同预算RL/冻结RL。此时可检验的RL假设是“利用真实终端反馈改进跨窗口价值或政策”，不是“规则不会适应”或“神经网络天然更快”。若BC/监督价值已复现收益，应归为学习型规划，不宣称RL独立优势。CPU原型预算触发也不能证明所有规则在线不可能。

## 计算与独立复核

正式批用时{decision['seconds']:.3f}秒（固定0/39预检复用，未重复求解），复核{review['seconds']:.3f}秒。独立检查{review['graphs_checked']}个完整图、{review['transition_edges_checked']}条转移边、{review['joint_candidates_and_bounds_checked']}个候选/有理界；固定0/39×8/12的EDF及DP政策共{review['independent_receiver_policies']}组，独立接收器重放{review['independent_receiver_terminal_branches']}个终端分支，期望五项成本完全一致。所有图和有理政策保存，旧输入/源绑定保持。没有新增环境轨迹、RL或新确认集。原G8及连续安全未通过状态不变。

证据入口：G8_PLANNING_VALUE_V1_PROTOCOL.md；artifacts/g8_planning_value_preflight_v1（纯根与冻结）；g8_planning_value_v1（图、政策、LP与共同评价）；g8_planning_value_review_v1（独立核查）；本交付research_summary.json。复现顺序为本包run preflight/run，再review/close，输出排他创建。
'''
        assert not REPORT.exists();REPORT.write_text(report,encoding='utf-8');frozen[REPORT.relative_to(ROOT).as_posix()]=sha(REPORT)
        write(OUT/'decision.json',dict(completed=True,finite_model_joint_space_found=positive,exact_joint_witnesses=len(gains),
            deployment_gain_established=False,RL_independent_gain_established=False,new_rollouts=0,training=False,G8_original=False))
    finally:seal(OUT,frozen)
    verify(read(OUT/'delivery_manifest.json')['bindings']);print(REPORT,flush=True)


if __name__=='__main__':main()

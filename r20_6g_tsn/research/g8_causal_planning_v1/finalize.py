from collections import Counter
from pathlib import Path
from statistics import mean
from .run import OUT as SOURCE,PRE,PROTO,trace,baseline_trace
from .review import OUT as REVIEW
from .runtime import METHODS
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import seal,verify

OUT=BASE/'artifacts/g8_causal_planning_delivery_v1'
REPORT=BASE/'docs/G8_CAUSAL_PLANNING_FINDINGS_20261015.md'


def main():
    assert not OUT.exists() and read(REVIEW/'decision.json')['review_passed']
    frozen={p.relative_to(ROOT).as_posix():sha(p) for p in (PRE/'delivery_manifest.json',SOURCE/'delivery_manifest.json',REVIEW/'delivery_manifest.json',PROTO,Path(__file__))}
    for source in (PRE,SOURCE,REVIEW):
        for k,v in read(source/'delivery_manifest.json')['bindings'].items():
            if k.startswith(source.relative_to(ROOT).as_posix()+'/'):assert sha(ROOT/k)==v
    write(OUT/'entry.json',dict(bindings=frozen,ancestry_transitively_bound=True,training=False,G8_original=False))
    try:
        a=read(SOURCE/'analysis.json');d=read(SOURCE/'decision.json');rv=read(REVIEW/'decision.json');stats=read(SOURCE/'planning_and_fallbacks.json')
        behavior={};costs={}
        for method in METHODS:
            changes=changed=0;reason=Counter();ns=[];pn=[]
            for i in range(40):
                tr=trace(method,i);old=baseline_trace('recent',i)
                diff=sum(x['action']!=y['action'] for x,y in zip(tr['actions'],old['actions']));changes+=diff;changed+=bool(diff)
                reason.update(r['selection_reason'] for r in tr['actions'] if r['intervention'])
                ns.extend(r['online_ns']/1e6 for r in tr['actions']);pn.extend(r['planning_ns']/1e6 for r in tr['planning_records'])
            behavior[method]=dict(changed_coordinates=changed,action_sequence_differences=changes,reasons=dict(reason))
            costs[method]=dict(mean_complete_decision_ms=mean(ns),mean_refresh_ms=mean(pn),maximum_refresh_ms=max(pn),refreshes=len(pn))
        write(OUT/'behavior_and_costs.json',dict(behavior=behavior,costs=costs,CPU_time_not_deducted_from_simulated_clock=True))
        keys=('business_J','average_excess','time_excess','worst_flow_miss','on_time_ratio','satisfied_ratio')
        def table(part):
            s='|方法|J↓|平均合同超额↓|时间超额↓|最差流失期率↓|按时率↑|合同满足率↑|\n|---|---:|---:|---:|---:|---:|---:|\n'
            base=a['vs_recent']['causal_joint12'][part]
            s+='|recent8|'+'|'.join(f"{base[k]['baseline_mean']*100:.6f}%" for k in keys)+'|\n'
            for method in METHODS:s+='|'+method+'|'+'|'.join(f"{a['vs_recent'][method][part][k]['candidate_mean']*100:.6f}%" for k in keys)+'|\n'
            return s
        verdict=('本次因果规划实现通过预定完整会话联合判据，收益先归为强规则贡献，仍不证明RL必要。' if d['joint_repeatable_vs_recent'] else
                 '本次因果规划实现未通过预定完整会话联合判据，局部模型正号尚未兑现，不启动RL训练。')
        doc=f'''# 因果规划执行：局部联合空间是否转化为完整业务收益

2026-10-15。**{verdict}** 原G8仍未通过。所有物理机制、40旧开发报文/解码坐标及p=0.1不变，无训练、认证或新确认集访问。

## 为什么继续这一步

上一阶段在同一机制、共同12机会终点，相对F8找到27/40根的精确联合政策，其余13根有有限模型证书；但政策使用离线未来生成信息，绝对改进只有约0.002个百分点。它不是RL增益，也不是完整64ms收益。本轮检验近期因果预测和真实ACK约束下，一个明确、有限的滚动实现能否保留该空间。

## 冻结实现与公平性

复用recent8完整轨迹作基准。两个新方法均在32ms后首个多H合法决策启动，仅干预12个UL机会，并在第0/4/8机会刷新。32ms是共同公开的开发审计起点，**不声称控制器不知道变化时刻的一般在线适应**，也不把新负载参数或未来到达传入控制器。窗口外回到同一recent8规则，未改变合同、资源或评价权重。

causal_EDF12在刷新点用近期同相位间隔预测12机会，按J选首动作；间隔内使用当时实际H保护EDF。causal_joint12使用相同因果预测，以当前recent首动作+EDF尾策略为同终点参考，求联合LP，仅在有理概率核对后满足所有约束且时间严格改善时启用。间隔内以已经发生TX/ACK恢复计划状态；计划不匹配、未建模报文或实际H冲突，明确回退recent8。没有假装执行离线理想反馈分支。

内部政策coin使用预先定义的独立SHA256流，未替换原外生解码随机坐标；实际64位有理比较与每次选择均记录。规划图和成本约束属于名义有限模型，不是实际SLA安全保证，完整结果仍须独立评价。

## 完整会话结果

{table('all')}

联合判据要求时间严格下降，J/平均合同超额/最差流不升、按时率/合同满足率不降，总体及固定前/后20均通过。causal_joint12相对recent8：总体{a['vs_recent']['causal_joint12']['all']['joint_mean']}、前半{a['vs_recent']['causal_joint12']['first_half']['joint_mean']}、后半{a['vs_recent']['causal_joint12']['second_half']['joint_mean']}；相对causal_EDF12全部三组通过为{d['joint_repeatable_vs_EDF12']}。不挑坐标，不替换主结果。

### 后32ms诊断

{table('post32ms')}

后段积分保留此前已开始的连续失期，不能把前期U当成漂移后可追回损失。全程与后段分母不同，后段不替代主判据。

## 计划是否真正执行

规划状态与回退统计：{stats}。相对原recent完整动作序列变化：{behavior}。所有计划元数据只含当时已发生生成历史，规划后的未建模到达不被偷偷补入旧图。若启用少或回退多，说明这个固定刷新/预测实现存在限制；若启用且仍无收益，则不能将名义模型约束直接当作真实业务安全。两者均不等于所有因果长期规划无解。

本轮只检验12机会干预窗口及固定2ms刷新，未优化整个64ms控制，也未比较所有预测器或策略。若40样本未实现稀有路径收益，不能据此严格否定所有小期望增益；但绝不能凭离线微小正号继续无预算训练。随机政策也不可在未核查约束时直接贪心化。

## RL研究决定

**{verdict}** 如果本实现不通过，后续不以加训练轮数、扩大负载、挑种子或扫更多深度追正号；将本轮纳入“乐观模型可达空间与因果执行差距”的边界证据。它不否定RL所有可能性，但当前没有可归于RL的新增收益。

只有完整因果联合收益成立且低成本规则仍有实测缺口，才继续比较BC蒸馏、监督终端价值与同预算RL/冻结RL。规划本身能改善，只能先支持约束长期规划；RL需证明真实终端反馈在同信息、同预算下带来额外政策改善。普通J奖励未表达所有约束，不能预设PPO自动选中联合可行政策。

## 完整性与成本

新增80条完整轨迹、2条禁用包装器基准核对、4条固定重放，共86次完整执行；原recent40条复用。正式用时{d['seconds']:.3f}秒，独立复核{rv['seconds']:.3f}秒。核查{rv['actual_decodes_checked']}次实际解码、{rv['causal_histories_checked']}份因果历史、{rv['forecast_plans_checked']}份计划；{rv['graphs_checked']}个完整图与{rv['transition_edges_checked']}条转移边及有理约束。所有完整/后段业务指标独立重算；固定0/39×两方法动作、交付和指标重放一致。

CPU成本见behavior_and_costs.json，包含原recent基准计算、计划验证及研究记录开销；未扣入物理时钟，不能宣称满足在线毫秒要求。保护触发按回退原因记录，不是截断求解或证明不可达。原输入与凭证封存，原G8与连续安全未通过状态保持。

证据：G8_CAUSAL_PLANNING_V1_PROTOCOL.md；artifacts/g8_causal_planning_v1（轨迹、因果计划与图、配对、回退）；g8_causal_planning_review_v1（独立核查）；本交付behavior_and_costs.json。复现顺序：本包run preflight/run、review、finalize，排他输出不覆盖旧证据。
'''
        assert not REPORT.exists();REPORT.write_text(doc,encoding='utf-8');frozen[REPORT.relative_to(ROOT).as_posix()]=sha(REPORT)
        write(OUT/'decision.json',dict(completed=True,causal_joint_primary_passed=d['joint_repeatable_vs_recent'],
            RL_independent_gain_established=False,training=False,G8_original=False))
    finally:seal(OUT,frozen)
    verify(read(OUT/'delivery_manifest.json')['bindings']);print(REPORT,flush=True)


if __name__=='__main__':main()

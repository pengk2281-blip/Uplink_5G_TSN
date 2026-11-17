from collections import Counter
from pathlib import Path
from statistics import mean,median
from .run import OUT as SOURCE,PRE,PROTO,trace
from .review import OUT as REVIEW
from .runtime import METHODS
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import seal,verify

OUT=BASE/'artifacts/g8_load_drift_delivery_v1'
FINDINGS=BASE/'docs/G8_LOAD_DRIFT_FINDINGS_20261015.md'


def main():
    assert not OUT.exists() and read(REVIEW/'decision.json')['review_passed']
    frozen={p.relative_to(ROOT).as_posix():sha(p) for p in (REVIEW/'delivery_manifest.json',SOURCE/'delivery_manifest.json',PRE/'delivery_manifest.json',PROTO,Path(__file__))}
    for source in (PRE,SOURCE,REVIEW):
        for p,h in read(source/'delivery_manifest.json')['bindings'].items():
            if p.startswith(source.relative_to(ROOT).as_posix()+'/'):assert sha(ROOT/p)==h
    write(OUT/'entry.json',dict(bindings=frozen,transitive_manifest_ancestry=True,G8_original=False))
    try:
        a=read(SOURCE/'analysis.json');d=read(SOURCE/'decision.json');r=read(REVIEW/'decision.json')
        ss=read(REVIEW/'common_state_summary.json');costs={};risk={}
        for method in METHODS:
            rows=[q for i in range(40) for q in trace(method,i)['actions']]
            vv=[q['online_ns']/1e6 for q in rows];queries=[q['online_ns']/1e6 for q in rows if q['vectors'] is not None]
            costs[method]=dict(decisions=len(rows),model_queries=len(queries),mean_decision_ms=mean(vv),
                               median_decision_ms=median(vv),mean_query_ms=mean(queries) if queries else None,
                               maximum_decision_ms=max(vv))
            risk[method]={f:dict(trajectories_with_U=sum(next(v for v in trace(method,i)['metrics']['flows'] if v['flow']==f)['U_ticks']>0 for i in range(40)),
                                total_U_ticks=sum(next(v for v in trace(method,i)['metrics']['flows'] if v['flow']==f)['U_ticks'] for i in range(40))) for f in ('A0','A1')}
        write(OUT/'costs_and_risks.json',dict(costs=costs,risks=risk,CPU_cost_not_deducted_from_simulated_clock=True))
        keys=('business_J','average_excess','time_excess','worst_flow_miss','on_time_ratio','satisfied_ratio')
        def table(part):
            s='|方法|J↓|平均合同超额↓|时间超额↓|最差流失期率↓|按时率↑|合同满足率↑|\n|---|---:|---:|---:|---:|---:|---:|\n'
            for method in METHODS:s+='|'+method+'|'+'|'.join(f"{a['vs_history'][method][part][k]['candidate_mean']*100:.6f}%" for k in keys)+'|\n'
            return s
        decision=('近期因果规则满足预定开发批联合判据。收益应归为规则自适应贡献，尚不能证明RL必要。' if d['primary_repeatable_joint'] else
                  '近期因果规则未满足预定开发批联合判据，不启动本机制的在线RL训练。负面结果不能外推为所有漂移均无研究价值。')
        doc=f'''# 负载上升：资源可达性、因果预测与完整联合收益检验

2026-10-15。**{decision}** 原G8仍未通过，无训练或认证集访问。

## 机制及可达性

本轮先冻结一个负载机制：四已注册流、合同、报文大小、截止期、64ms会话、UL资源不变；32ms前到达强度为旧场景一半，之后恢复旧强度，26→52份/32ms，共78份。仅删除旧报文，留下报文使用原40开发uniform64坐标、原两次解码结果，p=0.1不变。不是把已饱和场景再翻倍，不是设备增减，也不是经现场验证的流量模型。

78份报文在128个UL窗口中全部完成二部服务匹配。完整事件引擎的全成功分支见证全部78份按时，J=0、时间超额0、合同满足100%。**该见证排除无故障下的硬容量冲突；不能保证随机失败下全部SLA。** 两次都失败有非零概率，平均可用资源也不能替代逐窗口可靠性约束。

## 四臂与公平性

history沿用原全历史同相位等间隔外推，不禁用公开反馈；recent采用最近两次同相位到达间隔，遇到强度增减均同样更新；oracle仅离线获得未来生成时间/流/截止期/载荷，不知道解码结果，且不是全策略上界。三臂均为八机会H保护EDF后续、相同指标与概率，前24ms统一history预热。EC4保留原四机会当前cohort规则作为强规则锚点。公开64ms会话终点对全部预测同样裁剪。

调度器history/recent只持有已发生生成元数据、公开合同和TX/ACK/接收报告。漂移时刻不给它们，报文ID不用于识别来源。静态半负载日程128个公开决策时刻，两预测列表完全一致，排除了静态先验不匹配这一混杂。这里是纯规则诊断，不能写成在线RL试验。

## 完整会话主结果

{table('all')}

主要判据要求时间严格下降，同时J、平均合同超额、最差流失期率不升，按时率和合同满足率不降；总体和固定前/后20坐标均成立。近期规则：总体{a['vs_history']['recent']['all']['joint_mean']}、前半{a['vs_history']['recent']['first_half']['joint_mean']}、后半{a['vs_history']['recent']['second_half']['joint_mean']}。相对EC4三组联合判据：{d['recent_joint_vs_EC4']}；oracle相对history三组联合判据：{d['offline_reference_joint']}。不挑坐标，不用后段替代完整会话主判据。

### 后32ms诊断

{table('post32ms')}

后段按截止期计报文，并用完整生成/交付历史积分与后段求交，保留漂移前已开始的连续失期状态。完整会话含既有FLUSH尾部；后段与全程分母不同，不能直接比较为难度下降或上升。

## 预测失配与作用范围

在history真实经过的{d['common_states']}个多合法动作状态上配对复算，recent改变{ss['recent']['choice_changes']}个首选，oracle改变{ss['oracle']['choice_changes']}个。它们严格模型代价改善次数分别为{ss['recent']['strict_changes']}、{ss['oracle']['strict_changes']}，仍不能替代完整轨迹指标。预测误报/漏报逐法、漂移前后分开保存；重叠预测窗口不视为独立样本。

近期预测只是一种预先固定、对称的低复杂度更新，不是对所有自适应规则求过最优。若其不优于旧规则，只能排除这组接口/策略/负载上的收益；若oracle也不联合改善，应优先考虑局部目标、未来策略和可实现业务权衡，不能预设RL的value函数能补出联合增量。若某项时间指标已为零，则应解释为主判据的改善空间不足，不能将零提升写成全部方法失效。

精确规划仍有计算成本，详见costs_and_risks.json；统计更新便宜不等于完整八机会规划便宜。CPU耗时没有扣入物理仿真时钟，不能据此声称满足在线毫秒预算。真实无信令空口的生成/接收报告可得性也尚未证明。

## 复核与研究决定

160条完整方法轨迹，加1条物理见证、8条固定重放，共169次完整执行。正式用时{d['seconds']:.3f}秒，复核{r['seconds']:.3f}秒。独立核查{r['actual_decodes_checked']}次解码、{r['causal_decision_histories']}份因果决策历史、{r['forecast_lists_checked']}份预测列表、全部完整/后段业务积分与配对汇总；{r['independent_distributions']}组完整预测分布经独立接收器{r['independent_receiver_branches']}终端分支核验。旧源与输入绑定保持，固定0/39×四臂重放一致，无截断或失败。

**{decision}** 不因本轮负号追加p、突变时刻、负载幅度、预测深度或训练轮数寻找正号。只有出现新的现实需求或更强机制证据，才另立后继协议；当前优先收敛已验证的“信息×时域×合同权衡”边界。独立新确认集未进入，原G8与连续安全状态不变。

证据：冻结协议G8_LOAD_DRIFT_V1_PROTOCOL.md；artifacts/g8_load_drift_preflight_v1包含输入及可达见证；g8_load_drift_v1包含160条轨迹、配对指标与共同状态；g8_load_drift_review_v1包含预测误差、逐流连续失期与独立核查；本交付包含成本和风险汇总。复现命令为依次运行本包run模块的preflight/run，再运行review和close模块；排他输出禁止覆盖旧证据。
'''
        assert not FINDINGS.exists();FINDINGS.write_text(doc,encoding='utf-8');frozen[FINDINGS.relative_to(ROOT).as_posix()]=sha(FINDINGS)
        write(OUT/'decision.json',dict(completed=True,primary_repeatable_joint=d['primary_repeatable_joint'],new_training=False,G8_original=False))
    finally:seal(OUT,frozen)
    verify(read(OUT/'delivery_manifest.json')['bindings']);print(FINDINGS,flush=True)


if __name__=='__main__':main()

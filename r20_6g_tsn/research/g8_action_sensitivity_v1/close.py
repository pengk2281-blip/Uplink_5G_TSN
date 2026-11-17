"""Explain the finite scan without promoting sensitivity to efficacy."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from .run import OUT, FINDINGS, PROTO, MODES, causal_counts, key
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_relation_table_v1_2.run import restore
from ...model.config import load_model_config

DELIVERY=BASE/'artifacts/g8_action_sensitivity_delivery_v1'
LABELS=dict(baseline='因果基准',rate_half='到达强度减半',rate_double='到达强度加倍',
            A_share_25='A类占比25%',A_share_50='A类占比50%',A_share_75='A类占比75%',
            cluster='同数目集中到达',spread='同数目均匀展开',active_0='仅A0/B0后续活跃',
            active_1='仅A1/B1后续活跃',hindsight_arrivals='旧轨迹真实未来到达参照')


def main():
    assert not DELIVERY.exists() and read(OUT/'decision.json')['completed']
    # The source run verified its full inherited bindings before and after the
    # experiment. Bind its immutable manifest as a transitive ancestry reference.
    frozen={p.relative_to(ROOT).as_posix():sha(p) for p in (OUT/'delivery_manifest.json',Path(__file__),PROTO)}
    for p,h in read(OUT/'delivery_manifest.json')['bindings'].items():
        if p.startswith(OUT.relative_to(ROOT).as_posix()+'/'):assert sha(ROOT/p)==h
    write(DELIVERY/'entry.json',dict(bindings=frozen,parent_manifest_transitively_bound=True,
          parent_full_bindings_verified_by_source_run=True,new_training=False,G8_original=False))
    try:
        a=read(OUT/'analysis.json');d=read(OUT/'decision.json');inputs=read(OUT/'inputs.json');rows=read(OUT/'rows.json')
        lookup={(tuple(x['key']),x['mode']):x for x in rows};model=load_model_config(require_verified_gates=False)
        supplementary={}
        for group in ('warning','broad'):
            supplementary[group]={}
            for mode in MODES:
                c=Counter()
                for r in inputs:
                    if r['group']!=group:continue
                    b=lookup[key(r),'baseline'];n=lookup[key(r),mode]
                    if n['status']!='complete' or n['action']==b['action']:continue
                    before=tuple(map(F,n['vectors'][n['actions'].index(b['action'])]))
                    after=tuple(map(F,n['vectors'][n['actions'].index(n['action'])]))
                    c['changed']+=1;c['time_better']+=after[1]<before[1];c['time_worse']+=after[1]>before[1]
                    c['all_five_model_costs_nonworse']+=all(y<=x for x,y in zip(before,after))
                supplementary[group][mode]=dict(c)
        # Cost only for the public statistic, not the complete planning policy.
        samples=[]
        for r in inputs:
            obs,ctx=restore(r['observation'],r['context'])
            for _ in range(10):
                t=perf_counter_ns();causal_counts(r['history'],ctx.tick,obs.flows,8*model.ticks_per_ms)
                samples.append(perf_counter_ns()-t)
        stats=dict(count_statistic_queries=len(samples),count_statistic_median_ms=median(samples)/1e6,
                   exact_projection_queries=len(rows),exact_projection_median_ms=median(r['elapsed_ns'] for r in rows)/1e6,
                   exact_projection_max_ms=max(r['elapsed_ns'] for r in rows)/1e6,
                   exact_projection_total_seconds=sum(r['elapsed_ns'] for r in rows)/1e9,
                   max_nodes=max(r['nodes'] for r in rows),max_packets=max(r['packets'] for r in rows))
        audit=[
          dict(quantity='TB失败概率',implemented='ACK估计器：过去最多64次尝试，2/20先验',
               evidence='research/g8_drift_sensitivity_v1/core.py:48; research/g8_within_run_drift_v1/runtime.py:66',
               limitation='仅已调度尝试；异质信道下可能受策略选择影响，不能用ACK数代替外生到达量'),
          dict(quantity='近期负载/每流到达强度',implemented='本轮纯因果8ms生成记录统计；未接入调度执行',
               evidence='structured_rl/observer.py:98; research/g8_action_sensitivity_v1/run.py:34',
               limitation='研究接口保存已发生生成元数据；过去窗口统计不等于下一窗口真实强度'),
          dict(quantity='A/B合同类别比例',implemented='从公开flow_id对应合同has_time和生成计数计算',
               evidence='structured_rl/contracts.py:15; structured_rl/observer.py:8',
               limitation='不是周期/事件来源比例；公开报文DTO没有该来源标签'),
          dict(quantity='周期/事件混合比例',implemented='未实现且不可由现有公开来源标签直接识别',
               evidence='structured_rl/observer.py:8; baselines/base_scheduler.py:7',
               limitation='可估计相位、间隔与额外突发；没有先验时不同生成机制可能产生相同有限历史，不解析包ID补标签'),
          dict(quantity='未来到达预测',implemented='已有全历史同相位等间隔外推',
               evidence='research/g8_public_arrival_lookahead_v1/model.py:19',
               limitation='间隔冲突即不预测该相位；尚非抗漂移估计器，可实现近期窗口替代但未证明收益'),
          dict(quantity='已注册流最近活跃数',implemented='过去窗口不同flow_id数，可直接计算',
               evidence='structured_rl/observer.py:86; research/g8_action_sensitivity_v1/run.py:34',
               limitation='沉默不等于退出；流不等于设备'),
          dict(quantity='设备数与加入/退出',implemented='仅当前候选有ue_id；观察器合同映射在构造时固定',
               evidence='baselines/base_scheduler.py:7; structured_rl/observer.py:83',
               limitation='当前候选UE数是局部下界；无动态合同注册/退出状态协议；旧编码最多8流且只在4流训练'),
          dict(quantity='合同/截止期/资源变更',implemented='当前DTO/公开模型直接给出相应当前信息',
               evidence='structured_rl/observer.py:8; baselines/base_scheduler.py:29; model/config.py',
               limitation='会改变当前状态/可行集合；运行期变更的通知、切换与债务继承协议未定义，本轮未模拟'),
          dict(quantity='原四机会EC负载参数',implemented='无该输入；计算当前已知cohort而非未来到达',
               evidence='research/g8_public_contract_rule_v1/leaves.py:24',
               limitation='不能给它喂不存在的旧/新负载参数然后把不变当作不敏感；本轮使用八机会到达预测规则')]
        write(DELIVERY/'observability_audit.json',audit)
        write(DELIVERY/'supplementary_model_tradeoffs.json',dict(posthoc_explanatory_only=True,results=supplementary))
        write(DELIVERY/'timing.json',stats)
        table='|未来到达假设|原预警根：改变/24|补充竞争状态：改变/80|\n|---|---:|---:|\n'
        for m in MODES[1:]:table+=f"|{LABELS[m]}|{a['warning'][m].get('choice_changes',0)}|{a['broad'][m].get('choice_changes',0)}|\n"
        doc=f'''# 非平稳机制：可观测性核查与首动作排序扫描

2026-10-15。**建议先做便宜的规则筛查是合理的；“PER已全面否定”“动态设备数可直接传给EC”“排序变化即RL机会”则不成立。** 本轮完成因果接口核查和预先固定的有限模型扫描，没有训练、新环境轨迹或认证集访问。原G8=false。

## 核心结果

**到达机制确实可以改变当前首选，统一PER的负面结果不能推广到全部漂移。** 104个样本记录、93个不同公开状态，11种固定投影，共1144次精确复算全部完成；无超限、截断或运行失败。原24根加全部40旧开发坐标各两个公开竞争状态，未按终点或扫描结果选样。补充状态实际均落在8ms/32ms两相位，因此不能称为全时域或全参数覆盖。

{table}

所有改变均为**严格代价改进伴随合法动作次序反转**，不是平局时包ID换序。表中的减半/加倍是改变已识别相位的生成间隔；有限预测窗口内报文总数受相位边界影响，不恰好等于0.5或2倍。所有假设先冻结，再计算目标。当前业务权重、合同、概率0.1、日历、首动作集合、八机会终点均保持不变。

**原有静态到达轨迹没有显现预测缺口。** 离线给出真实未来生成元数据，104状态首选均与因果预测一致。预警根预测未来102份、真实102份；补充状态预测360份、真实400份，存在漏报但未改变首选。它是旧世界预测诊断，不是新漂移世界的oracle，更不是最优策略上界。

负载增加不一定意味着“优先抢救时间流”。例如第一个预警根，加倍假设将首选由A0转为B1；这是固定标量目标下的未来竞争重分配。**排序敏感不等于时间与合同联合改善。** 后验解释性检查另存每个改变在新模型下的五项分量变化，不能用模型内目标收益替代完整会话收益。

## 规则到底能在线知道什么

现有ACK估计器只统计已调度尝试的成败，并不估计负载、混合比例或设备数。研究接口还保存已发生报文的生成时间、流标识、截止期和载荷，因此**规则并不缺少所有到达反馈**。ACK样本不能当作外生到达数，否则会混入调度选择影响。

本轮实现纯因果的过去8ms每流计数、A类占比与近期活跃流数；104份旧历史均可复算，并通过104次未来记录拒绝检查。旧静态样本的8ms计数全部为13，故这里只证明统计通路可用，没有实测新的负载漂移或追踪精度。统计可以用新增/过期事件增量维护，不必依赖离线重新标定。

已有预测器并非完全静态：它从历史估计相位和间隔。但它要求同相位全部历史等间隔，出现冲突便不预测该组。改成近期窗口、变化检测或在线到达统计，是合法的强规则扩展；**这些扩展尚未实现连续调度，也没有获益证据**。

A/B表示有/无连续时间合同，不是周期/事件来源。公开DTO不提供后者标签；不能解析报文ID中的main/peer来冒充可部署信号。可以估计生成过程特征，但有限历史不能唯一辨识所有潜在来源机制。本轮A占比扫描应读作合同业务组成敏感性。

设备数目前不具备同样的实验接口。候选包含UE标识，但仅代表当前可调度设备；观察器按构造时固定合同映射工作，拒绝未知流。沉默设备不能据此判定退出，流也不等于设备。本轮两个活跃子集只是已注册流后续是否到达，**没有模拟设备真正加入/退出**。编码器还有最多8流的接口边界，现有权重只在4流上测试。

合同、截止期或资源改变通常直接改变公开状态与可行集合，不能混入“同状态模型失配”归因。运行期变更的通知、生效和债务继承协议尚未定义；本轮列为未检验，没有以无效输入生成负面结果。真实无信令空口是否具备本研究生成/接收报告接口仍未知，规则与学习器应一视同仁。

## 计算与核查

扫描及复核用时{d['seconds']:.3f}秒，精确模型查询合计{stats['exact_projection_total_seconds']:.3f}秒；查询中位{stats['exact_projection_median_ms']:.3f}ms，最大{stats['exact_projection_max_ms']:.3f}ms，最大{stats['max_nodes']}节点、{stats['max_packets']}报文。过去窗口计数单独中位{stats['count_statistic_median_ms']:.6f}ms（104状态×10次）。后者只衡量统计，不能冒充完整自适应规划成本；前者是精确有理原型，不能证明所有非学习规则都无法在线运行。

固定每组首末状态×11投影，共44组完整终端分布，用独立接收器遍历12540个终端分支复核；分布、正超额期望及质量1一致。全部保存结果以有理数重新选动作与计算排序；原24根A8动作及完整向量与旧封存结果一致。冻结输入哈希保持，旧父交付绑定在执行前后验证，全部输出封存。

## 研究决定与下一步

**暂不启动在线PPO。** 本轮将“到达强度/合同类别组成/突发时序可能影响决策”从猜测推进为有限模型内证据；并未得到“规则无法自修”或“RL有独立收益”的证据。强度变化比统一PER值得继续核查，但不能因表中有正号便选择它作为救RL场景。

若项目确有业务依据支持负载漂移，下一轮只验证一个预先定义的到达机制：先检查资源可达性，再在同一动态公开状态比较旧历史预测、近期因果估计和离线真实未来参照。真实未来只用于诊断；先测预测缺口是否改变合理动作及时间—合同联合空间，然后才做固定规则与近期自适应规则的完整连续对照，并计入追踪滞后和规划成本。若低成本规则能恢复收益，就接受规则足够；若因果信息不足，也不能预设value函数能补出未知未来。

在线RL的准入条件保持：现实需求明确；所测机制具有可重复联合收益空间；同信息强自适应规则仍有可测缺口。此前不增加训练轮数，不挑正号负载、种子或检查点。若缺少实际漂移依据，本轮已经足以收敛为信息—时域—资源竞争的适用边界，不必继续扩大扫描。

证据入口：`artifacts/g8_action_sensitivity_v1/{{input_freeze,inputs,rows,analysis,review,decision}}.json`；可观测性逐项源码位置见本交付`observability_audit.json`。复现：在项目根运行Python模块`r20_6g_tsn.research.g8_action_sensitivity_v1.run`（输出目录排他创建；原始结果不得覆盖）。
'''
        assert not FINDINGS.exists();FINDINGS.write_text(doc,encoding='utf-8')
        frozen[FINDINGS.relative_to(ROOT).as_posix()]=sha(FINDINGS)
        write(DELIVERY/'decision.json',dict(completed=True,diagnostic_only=True,new_environment_executions=0,
            training=False,G8_original=False,source_manifest_sha256=sha(OUT/'delivery_manifest.json')))
    finally:seal(DELIVERY,frozen)
    verify(read(DELIVERY/'delivery_manifest.json')['bindings'])
    print('Delivery verified:',FINDINGS,flush=True)


if __name__=='__main__':main()

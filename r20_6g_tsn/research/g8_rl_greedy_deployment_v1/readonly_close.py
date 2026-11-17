"""Post-hoc diagnosis only, charged to the original clock and remaining pass budget."""
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import math
import torch
from .common import *
from ..g8_relation_table_v1_2.run import restore
from ..g8_planning_value_v1.model import Window
from ...model.config import load_model_config

DEST=BASE/'artifacts/g8_rl_greedy_deployment_v1_readonly'
TEXT=BASE/'docs/G8_RL_GREEDY_DEPLOYMENT_INTERPRETATION_20261015.md'
ADD=BASE/'docs/G8_RL_GREEDY_DEPLOYMENT_READONLY_ADDENDUM.md'


def main():
    assert not DEST.exists() and not TEXT.exists();torch.set_num_threads(1)
    budget=Budget();budget.started=read(OUT/'clock.json')['started_monotonic']
    original=read(OUT/'delivery_manifest.json');bindings=dict(original['bindings'])
    bindings[(OUT/'delivery_manifest.json').relative_to(ROOT).as_posix()]=sha(OUT/'delivery_manifest.json')
    for p in (ADD,Path(__file__)):bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    for n,h in bindings.items():assert sha(ROOT/n)==h
    budget.passes=original['graph_passes'];budget.paths=original['sampled_paths'];budget.updates=original['optimizer_updates']
    budget.check();write(DEST/'entry.json',dict(bindings=bindings,max_additional_graph_passes=4,
        original_started_monotonic=budget.started,no_new_paths_or_updates=True,post_hoc=True))
    gate=read(BASE/'artifacts/g8_rl_certified_diagnostic_v1/graph2_gate.json')
    source=read(BASE/'artifacts/g8_causal_planning_v1/runs/causal_joint12/tape0.json')['planning_records'][2]
    obs,ctx=restore(source['observation'],source['context'])
    window=Window(load_model_config(require_verified_gates=False),obs,ctx,source['forecasts'],12,source['public_session_end'])
    settled=sum(v.N+window.q[j] for j,v in enumerate(obs.flows)) or 1
    g=ModelGraph(2,ROOT/gate['graph_path'],gate['reference'],gate['reference_policy'],settled)
    tensors={};diagnostics={}
    for label in ('initial','final16'):
        ck=torch.load(OUT/'weights'/f'graph2_full_seed42_{label}.pt',map_location='cpu',weights_only=False)
        theta=ck['theta'].clone().requires_grad_(True);p=g.probabilities(theta)
        mean,values,qs=g.value(p,budget,f'readonly/positive/{label}/gradient')
        grad,=torch.autograd.grad(mean[0]/g.depth,theta)
        tensors[label]=(theta.detach(),p.detach(),grad.detach())
        diagnostics[label]=dict(cost_delta_pp=mean.detach().tolist(),time_gradient_norm=float(grad.norm()))
    final=read(OUT/'evaluations'/'graph2_full_seed42_final16.json')['results']
    greedy={int(n):[(a,F(w)) for a,w in aa] for n,aa in final['greedy']['policy'].items()}
    cert={int(n):[(a,F(w)) for a,w in aa] for n,aa in gate['deterministic_certificate'].items()}
    relevant=read(OUT/'coverage_graph2.json')['certificate_support_relevant_nodes']
    budget.graph('readonly/positive/greedy_all_state_exact_costs');values={};qvalues={}
    for n in g.g['order']:
        node=g.nodes[n]
        if node['k']==g.depth:values[n]=node['cost'];continue
        qvalues[n]={a:tuple(sum(probability*values[z][j] for probability,z in ee) for j in range(5)) for a,ee in node['actions']}
        values[n]=qvalues[n][greedy[n][0][0]]
    assert values[g.root]==tuple(map(F,final['greedy']['raw_costs']))
    budget.graph('readonly/positive/greedy_reachable_state_set');reachable={g.root}
    for n in reversed(g.g['order']):
        if n not in reachable or n not in greedy:continue
        for probability,z in dict(g.nodes[n]['actions'])[greedy[n][0][0]]:
            if probability:reachable.add(z)
    rows=[]
    for n in relevant:
        a=cert[n][0][0];b=greedy[n][0][0];r=g.row[n]
        if a==b:continue
        gap=tuple(qvalues[n][a][j]-qvalues[n][b][j] for j in range(5))
        rows.append(dict(node=n,depth=g.nodes[n]['k'],reachable_under_final_greedy=n in reachable,certificate_action=a,greedy_action=b,
            exact_time_difference_under_greedy_continuation=gap[1],exact_side_differences_under_greedy_continuation=[gap[j] for j in exact.SIDE],
            local_time_tie=gap[1]==0,local_side_weak_dominance=all(gap[j]<=0 for j in exact.SIDE) and any(gap[j]<0 for j in exact.SIDE),
            initial_gradient_max=float(tensors['initial'][2][r].abs().max()),final_gradient_max=float(tensors['final16'][2][r].abs().max()),
            final_logits=tensors['final16'][0][r].tolist()))
    repeated=[r for r in rows if r['reachable_under_final_greedy'] and r['local_time_tie'] and r['local_side_weak_dominance']]
    result=dict(post_hoc=True,diagnostics=diagnostics,certificate_different_unmatched_nodes=len(rows),
        reachable_time_tie_side_improvement_nodes=len(repeated),
        reachable_time_tie_side_improvement_zero_initial_and_final_gradient=sum(r['initial_gradient_max']<1e-14 and r['final_gradient_max']<1e-14 for r in repeated),
        rows=rows,all_node_policy_changes=[n for n in g.nt if greedy[n]!=g.ref_policy[n]],
        interpretation='one-step comparisons keep final greedy continuation; no repaired policy executed or selected')
    write(DEST/'projection_mechanism.json',rational(result))
    batches=[];paths=[read(p) for p in sorted((OUT/'paths').glob('*.json'))]
    for k in (1,2):
        for seed in SEEDS:
            rr=[]
            for u in range(1,17):
                update=read(OUT/'updates'/f'graph{k}_sampled_seed{seed}_update{u:02d}.json')
                group=[p for p in paths if p['plan']==k and p['seed']==seed and p['update']==u]
                assert len(group)==8
                time=[F(p['cost_delta_pp'][0]) for p in group]
                rr.append(dict(update=u,restoration=update['restoration'],time_label_range_pp=max(time)-min(time),
                    all_time_labels_equal=len(set(time))==1,accepted=update['accepted']))
            batches.append(dict(plan=k,seed=seed,batches=rr,time_mode_batches=sum(not r['restoration'] for r in rr),
                constant_time_labels_in_time_mode=sum(not r['restoration'] and r['all_time_labels_equal'] for r in rr),
                nonconstant_time_label_batches=sum(r['time_label_range_pp']>0 for r in rr)))
    write(DEST/'batch_feedback.json',rational(batches))
    all_results=read(OUT/'model_results.json');m=next(r for r in all_results if r['plan']==2 and r['mode']=='full' and r['seed']==42)
    random_gain=float(F(m['deployment']['randomized']['time_gain_pp']));h=float(F(m['deployment']['randomized']['headroom_pp']))
    capture=random_gain/h
    full_side=[float(F(x)) for x in m['deployment']['greedy']['cost_delta_pp'][1:]]
    report=f'''# 两图验证的只读机制解释与研究结论

本文件补充已封存的G8_RL_GREEDY_DEPLOYMENT_FINDINGS_20261015.md，不改原结果。最多4次分析已预先登记，沿用原启动时钟与总预算；无新采样、优化、真实任务或策略修复。

## 决定性结果：探索可行性和部署投影需要分开

两图、三种子、全反馈/采样12模型均完成16次候选更新。前2更新机制门、梯度方向、合法H、随机数重放及24份末态精确前后向核对通过。主运行768路径、192候选、404次全图传播、28.266秒。全反馈三种子逐位一致，为确定性重复而非独立随机证据。

正图全反馈16次全部处于时间模式且被接受。随机末态严格可行，时间收益{random_gain:.12g}pp，捕获认证空间{capture:.3%}，仍未达到90%标准。其贪心时间收益恰为0.00177676047154pp，但四旁差值（平均合同、最差流、未按时、合同未满足）为{full_side}pp；最大违约1.77795pp，**不是舍入残差，不能宣布可行近最优**。

这给出具体部署投影反例：同一组参数，随机期望约束全部通过，转为最大分数动作后约束明显失败。训练准入允许探索代价已经修正；现有随机期望代理仍不保证最终贪心部署可行。该事实不要求随机政策本身近界，也不证明投影是唯一瓶颈。

只读比较发现：全反馈贪心只在{result['all_node_policy_changes']}节点偏离参考。证书支撑内尚未匹配的动作有{len(rows)}个，其中在最终贪心下可达、在保持原贪心续策时更换该动作不改变时间且旁指标弱改善的节点有{len(repeated)}个；其中初始与末态时间梯度均小于1e-14的有{result['reachable_time_tie_side_improvement_zero_initial_and_final_gradient']}个。完整精确Q差、节点及logit见projection_mechanism.json。

这些是条件于固定续策的一步比较，不是已执行的修复政策。它们支持检查一个具体机制：时间目标对部分可改善约束的等时间动作缺乏梯度，随机期望留有余量时又不激活约束修复；贪心tie/reference偏好使这些动作没有被协调选择。不能据此断言所有失败都由先验、单一约束或学习率造成。

## 采样反馈：不是没有探索，但有限样本缺少时间回报区分

正图三种子均128路径，访问证书不同状态192/176/175次、匹配证书动作90/69/67次；初始命中这些状态概率为1。因而“完全未触及相关状态”不能解释当前结果。但该统计不能保证覆盖决定性联合动作或稀有转移。

采样最终贪心三种子正图均严格可行，时间收益为0、-0.000699988953、0pp；无近界种子。零图全反馈均保持原可行最优，采样仅42保持可行，43/44退化并违约。完整逐种子表见原报告。

这里的终端标签是路径结果减期望参照，**没有同一外生实现的配对反事实**。负标签767/768不能当成767次因果收益，更不能推翻零图空间为0的证书。正图初始终端时间标准差约0.0836714pp，远大于0.00177676pp目标空间；这是初始分布量纲比较，不是最终信噪比估计或样本复杂度定理。

逐批差异见下表。批内所有时间标签相同时，采样分数函数梯度仍可能非零，但没有该批动作之间的时间回报差异；根期望常数基线不能消掉这类有限样本项。不能把参数更新或代理接受当作有效时间信用已学到。

|图/种子|时间模式批数|其中批内时间标签完全相同|时间标签有差异的全部批数|
|---|---|---|---|
'''
    for r in batches:report+=f'|{r["plan"]}/{r["seed"]}|{r["time_mode_batches"]}|{r["constant_time_labels_in_time_mode"]}|{r["nonconstant_time_label_batches"]}|\n'
    report+='''
约束模式同样受反馈影响：正图全反馈16次均为时间模式，采样分别有7/8/6次修复，包含期望政策不变的未按时成本的采样波动；“修复模式”不等于真实期望约束一定越界。全反馈与采样差异包含模式估计、梯度与代理验收三层，当前不能宣称单独隔离了采样方差。

## 三类原因和下一步边界

|判断|现有证据|不能外推的部分|
|---|---|---|
|收益空间有限|零图精确为0；正图可行空间约0.00177676pp|不代表真实64ms任务或全场景无RL空间|
|优化与部署目标不一致|全反馈随机仅捕获约9.16%空间；贪心虽达时间下界却违反约束|未达到可行上限，不能断言RL本质无效或主要只是训练次数不够|
|采样反馈限制|已访问相关状态，但时间模式各批缺乏回报区分；约束模式频繁切换|未证明唯一主因，不能由这些条件统计推导泛化能力|

本轮按16更新、768路径停止，未达到正图可行近界标准，**不准入扩大真实任务训练**。没有留出确认场景、VQ消融或公平强规则比较，因此RL/VQ独立增量、跨实例泛化及接近真实优化上限均未证明。此前真实任务停止及累计578次保持。

若另行授权下一轮，首要问题是“能否在同一正图得到最终贪心严格可行的近界解”，而非再加真实回合。先在全反馈控制臂研究与贪心部署一致的约束选择/等时间动作处理，并保留原参照及证书作可达性检查。不得直接用证书动作灌入学习器。

若引入精确图模型检验贪心候选，这属于有模型安全筛选，须单列信息与计算成本；给采样臂加同一精确筛选后，也不能继续称为纯采样反馈。控制臂达到可行近界以后，才有依据固定共同部署处理并比较反馈方法；之后再谈公开状态表示、VQ独立消融与强规则同信息对照。本轮未执行这些建议。
'''
    budget.check();assert budget.passes==408 and budget.paths==768 and budget.updates==192
    report+=f'\n收尾累计408/540次全图分析、768/768路径、192/192候选；新增4次只读分析、0次更新/真实任务。写补充报告前沿原时钟{budget.elapsed():.3f}秒；最终闭合计时见清单。\n'
    TEXT.write_text(report,encoding='utf-8')
    for n,hsh in bindings.items():assert sha(ROOT/n)==hsh
    for p in (TEXT,*DEST.rglob('*'),*OUT.joinpath('graph_counter').glob('*.json')):
        if p.is_file():bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    charged=budget.elapsed();assert charged<600
    write(DEST/'delivery_manifest.json',dict(bindings=bindings,post_hoc=True,total_graph_passes=budget.passes,
        total_sampled_paths=budget.paths,total_optimizer_updates=budget.updates,charged_seconds_at_delivery=charged,
        budget_respected=True,new_real_task_executions=0,old_branch_remains_stopped=True,G8_original=False))
    print(dict(graph_passes=budget.passes,seconds=charged,matched_time_tie_nodes=len(repeated),report=str(TEXT)),flush=True)


if __name__=='__main__':
    import os
    import threading
    import traceback
    from time import monotonic
    started=read(OUT/'clock.json')['started_monotonic']
    def stop():
        write(DEST/'watchdog_stop.json',dict(charged_seconds=monotonic()-started,hard_stop=True))
        os._exit(124)
    timer=threading.Timer(max(.001,600-(monotonic()-started)),stop);timer.daemon=True;timer.start()
    try:main()
    except BaseException as exc:
        write(DEST/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),automatic_retry=False))
        raise
    finally:timer.cancel()

from pathlib import Path
from copy import deepcopy
from math import log
from time import monotonic
from fractions import Fraction as F
from ..g8_rl_real_interface_v1.common import BASE,ROOT,read,write,sha,load
from ..g8_public_contract_rule_v1.run import rational

SOURCE=BASE/'artifacts/g8_rl_exploratory_learning_v2'
OUT=BASE/'artifacts/g8_rl_exploratory_learning_v2_closure'
REPORT=BASE/'docs/G8_RL_EXPLORATORY_LEARNING_V2_CLOSURE_20261015.md'


def main():
    assert not OUT.exists() and not REPORT.exists()
    parent=SOURCE/'delivery_manifest.json';bindings=dict(read(parent)['bindings'])
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    decision=read(SOURCE/'decision.json');failure=read(SOURCE/'failure.json')
    assert decision['stopped_at']==failure['stage']=='fixed_replays'
    assert decision['counts']['cumulative_started']==578 and decision['counts']['new_final_evaluations']==144
    a=load(SOURCE/'replays/noVQ/seed42/tape0.json.gz')
    b=load(SOURCE/'runs/final/noVQ/seed42/validation/tape0.json.gz')
    semantic=lambda rows:[{k:v for k,v in r.items() if k!='online_ns'} for r in rows]
    checks={k:a[k]==b[k] for k in ('metrics','packet_outcomes','actual_decodes','radio_attempts','learning')}
    checks['canonical_actions_equal']=semantic(a['actions'])==semantic(b['actions'])
    assert all(checks.values())
    # Restore the documented in-memory scheduler containers without running it.
    raw=deepcopy(a['actions'])
    for r in raw:
        r['actions']=tuple(r['actions']);r['legal']=tuple(r['legal']);r['H']=tuple(tuple(v) for v in r['H'])
    import json
    reproduced=semantic(raw)!=semantic(b['actions'])
    normalized_equal=semantic(json.loads(json.dumps(raw)))==semantic(b['actions'])
    assert reproduced and normalized_equal
    models=read(SOURCE/'model_results.json');records=read(SOURCE/'records.json')
    stats=[];base_cache={};total_decisions=total_changed=0
    for m in models:
        counts={};margins=[];vq_nonzero=0
        for split in ('train','validation'):
            rr=[r for r in records if r['metadata']['kind']=='final' and r['metadata']['split']==split
                and r['metadata']['seed']==m['seed'] and r['metadata']['arm']==m['arm']]
            changed=metric_changed=0
            for rec in rr:
                i=rec['metadata']['index'];key=(split,i)
                if key not in base_cache:
                    p=SOURCE/'runs/baseline/validation'/f'tape{i}.json.gz' if split=='validation' else BASE/'artifacts/g8_rl_exploratory_learning_v1/runs/baseline/train'/f'tape{i}.json.gz'
                    base_cache[key]=load(p)
                tr=load(ROOT/rec['path']);ref=base_cache[key]
                changed+=sum(x['action']!=y['action'] for x,y in zip(tr['actions'],ref['actions']))
                metric_changed+=tr['metrics']!=ref['metrics']
                for r in tr['learning']:
                    row=tr['actions'][r['decision']];prob=r['behavior_probabilities'];legal=[j for j,v in enumerate(r['mask']) if v]
                    q=row['actions'].index(row['baseline_action']);other=[j for j in legal if j!=q]
                    if other:margins.append(log(prob[q])-max(log(prob[j]) for j in other))
                    vq_nonzero+=any(abs(v)>0 for x in r['x'] for j,v in enumerate(x) if j in (*range(25,33),48,49))
            counts[split]=dict(trajectories=len(rr),decisions=len(rr)*128,action_differences=changed,metric_different_trajectories=metric_changed)
            total_decisions+=len(rr)*128;total_changed+=changed
        logs=m['logs'];time_updates=sum(v['coefficients'][0]>0 for v in logs)
        stats.append(dict(seed=m['seed'],arm=m['arm'],final_behavior=counts,
            multi_H_greedy_margin_min=min(margins),multi_H_greedy_margin_max=max(margins),
            multi_H_decisions=len(margins),callbacks_with_nonzero_VQ_input=vq_nonzero,
            actor_initial_hash=logs[0]['actor_before'],actor_final_hash=logs[-1]['actor_after'],
            actor_changed=logs[0]['actor_before']!=logs[-1]['actor_after'],candidate_updates=len(logs),
            accepted_updates=m['accepted_updates'],constraint_restoration_updates=m['restoration_updates'],
            time_objective_updates=time_updates,accepted_time_updates=sum(v['accepted'] and v['coefficients'][0]>0 for v in logs)))
    paired=[]
    for seed in (42,43,44):
        actiondiff=trajectories=0
        for episode in range(1,65):
            x=load(SOURCE/f'runs/training/noVQ/seed{seed}/episode{episode}.json.gz')
            y=load(SOURCE/f'runs/training/VQ/seed{seed}/episode{episode}.json.gz')
            n=sum(a['action']!=b['action'] for a,b in zip(x['actions'],y['actions']))
            actiondiff+=n;trajectories+=bool(n)
        paired.append(dict(seed=seed,paired_episodes=64,episodes_with_arm_action_difference=trajectories,action_differences=actiondiff))
    clocks=read(SOURCE/'clock.json')
    elapsed=clocks['prior_seconds']+monotonic()-clocks['started_monotonic']
    result=dict(read_only=True,new_environment_executions=0,new_optimizer_updates=0,
        original_stop_unchanged=True,remaining_fixed_replays_not_started=2,cumulative_started=578,
        original_run_seconds=decision['cumulative_elapsed_seconds'],cumulative_through_readonly_seconds=elapsed,
        cumulative_30min_respected=elapsed<1800,replay_checks=checks,
        replay_failure_is_container_comparison=True,raw_container_failure_reproduced=reproduced,
        normalization_passed_without_engine=normalized_equal,models=stats,training_arm_pairs=paired,
        final_decisions_compared=total_decisions,final_action_differences_from_recent=total_changed,
        frozen_bindings_checked=len(bindings),input_hashes_unchanged=True,
        budget_stop_triggered=False,performance_upgrade_condition_failed=True,
        true_RL_headroom='unknown',old_branch_remains_stopped=True,G8_original=False)
    write(OUT/'read_only_diagnostic.json',rational(result))
    report=f'''# 修复小试最终收尾：学习完成，未观察到部署增量

2026-10-15。题目、场景和旧有限分支停止状态保持。本文件补充解释v2冻结结果，不修改原判定、失败源或报告。本收尾没有引擎执行、参数更新或自动重试。

## 完成情况与停止

接口集成和六模型16回合机制门通过；三种子×无VQ/有VQ×64回合共384训练回合全部完成。最终权重封存后，训练子集48次、验证96次主要评价全部完成。

累计启动**578次**，其中577次完整结算并经轨迹审计，另有此前1次未完成尝试。新增545次=384训练+16验证基准+144主要评价+1固定重放；原32训练基准复用。主运行含此前失败成本约**{decision['cumulative_elapsed_seconds']:.3f}秒**。截至本次只读分析约{elapsed:.3f}秒，仍低于1800秒；未超过580次。源码准备另列，不计引擎实验耗时。

**首个固定重放完成后，结果比较器遗漏了内存元组与落盘列表的规范化，触发断言，已严格停止。** 这是本轮比较代码的实现遗漏。剩余两次固定重放没有执行，原`completed=false`和停止记录保留，不能写成3/3重放通过。

只读复核已保存的原轨迹和重放轨迹：metrics、报文结算、解码、无线尝试、学习记录全部相同；排除不要求相等的在线计时后，规范化动作记录也全部相同。从落盘数据恢复运行期actions/legal/H元组，可复现原比较失败；JSON规范化后比较通过。没有再次调用引擎。因此本次断言不支持“真实仿真不可重复”的判断，也不应抹去已经完成的主要评价。

## 逐种子结果

下表时间差和旁约束残差均为相对同实现recent的百分点；“可行”仅为有限评价样本四项旁指标均值非劣，不是逐会话SLA或总体安全。每臂训练子集n=8、验证n=16。

|种子|臂|接受/候选更新|验证时间差|验证旁约束残差|训练子集—验证相对差距|逐样本时间正例|经验可行|
|---|---|---|---:|---:|---:|---:|---|
'''
    for m in models:
        assert m['validation'] is not None and m['generalization'] is not None
        assert all(F(x)==0 for x in m['validation']['mean_cost_delta_pp'])
        assert all(F(x)==0 for x in m['generalization']['relative_cost_gap_pp'])
        report+=f"|{m['seed']}|{m['arm']}|{m['accepted_updates']}/8|0|0|0|0|是|\n"
    report+='''
全部六模型在训练8和验证16上，六项最终指标均逐实现等同recent；三种子的VQ−无VQ五成本差也全为0。相对recent的泛化差距为0，但不能把它解释为学到了有益策略或不存在总体泛化问题。

原始业务指标的验证−训练子集差距未必为0，因为两个样本集合组成不同；完整原值和差距保存在v2/model_results.json。全部16次逐一删除后，相对recent成本仍为0；没有正收益样本，所以单样本收益占比未定义，不能称“已获得不依赖单样本的稳定优势”。

## 为什么参数变化仍没有部署收益

'''
    report+=f"逐动作比较144次主要评价、{total_decisions}个决策，与各自recent的动作差异为**{total_changed}**。因此当前结果不只是最终指标相同；在这些已测实现上，最终贪心策略也没有改变动作。\n\n"
    report+='|种子|臂|约束修复更新|时间目标更新|接受的时间更新|多合法动作最小recent logit裕量|\n|---|---|---:|---:|---:|---:|\n'
    for s in stats:
        report+=f"|{s['seed']}|{s['arm']}|{s['constraint_restoration_updates']}|{s['time_objective_updates']}|{s['accepted_time_updates']}|{s['multi_H_greedy_margin_min']:.8f}|\n"
    report+='''
六模型actor均发生实际变化，46/48次候选更新被接受。约束修复与时间优化分别记录；不能把全部64回合都视为时间目标优化，也不能把已变化的概率直接当成部署改善。当前有限步长、初始recent先验、采样终端反馈与最终贪心规则之间仍有待检验的优化/部署关系；本小试不识别其中哪一项是主要瓶颈。

'''
    for x in paired:report+=f"- seed{x['seed']}：两臂64对训练回合中，{x['episodes_with_arm_action_difference']}对出现动作差异，合计{x['action_differences']}处。\n"
    report+='''
这些配对信息仅解释本次有限探索范围，不证明VQ在其他政策或充分优化后无效。VQ臂确实输入公开合同债务，具体非零输入计数及最终动作间隔保存在只读诊断。

## 研究结论与停止条件

**已证实修复后反馈学习机制能运行，未证实RL部署收益或VQ独立增量。** 全部模型时间改善0，未达到0.01pp升级条件；由此独立触发“不扩大真实任务训练投入”的资源停止条件。同时首个重放比较断言也已触发运行停止，两项原因分别记录。

不追加回合、不换种子、不更换场景、不修补后补跑剩余两次重放。预算尚余2次不构成继续授权。当前没有真实任务紧界，也没有公平充分优化BC/监督对照，不能宣称接近真实上限或一般RL没有优势。若后续另立研究，应优先在已有可认证小问题上区分优化不足和表示/部署瓶颈；该建议不是继续训练或解除停止。

接口已核验范围仍不覆盖冻结基准中未出现的feedback_pending边界。现有受控真实轨迹均经因果/动作/结算审计，不把未覆盖边界写成已验证。

## 证据

- 原冻结运行报告：`G8_RL_EXPLORATORY_LEARNING_V2_FINDINGS_20261015.md`，协议：`G8_RL_EXPLORATORY_LEARNING_V2_PROTOCOL.md`。
- 原运行证据：`artifacts/g8_rl_exploratory_learning_v2`下model_results.json、sample_results.json、generalization.csv、mechanism_gate.json、failure.json、decision.json与全部轨迹。
- 本只读诊断：`artifacts/g8_rl_exploratory_learning_v2_closure/read_only_diagnostic.json`；独立包`research/g8_rl_exploratory_learning_v2_closure`，入口run。
- 两层证据各自保存哈希；只读收尾未修改v2失败源、原报告、权重或任何旧绑定输入。
'''
    REPORT.write_text(report,encoding='utf-8')
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    bindings[parent.relative_to(ROOT).as_posix()]=sha(parent)
    for p in (REPORT,*Path(__file__).parent.glob('*.py'),*OUT.rglob('*')):
        if p.is_file():bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'delivery_manifest.json',dict(bindings=bindings,new_environment_executions=0,new_optimizer_updates=0,
        original_stop_unchanged=True,cumulative_started=578,cumulative_through_readonly_seconds=clocks['prior_seconds']+monotonic()-clocks['started_monotonic']))
    print(rational(result),flush=True);print(REPORT,flush=True)


if __name__=='__main__':main()

"""Preserve all results, including stops; do not select checkpoints or seeds."""
from fractions import Fraction as F
from pathlib import Path
import csv
from .common import *

OLD=BASE/'artifacts/g8_rl_exploratory_learning_v1'
TOL=F(1,100000000)


def average(rows):return [sum(v[j] for v in rows)/len(rows) for j in range(len(rows[0]))]
def joint(v):return all(x<=TOL for x in v[1:])
def fmt(x):return '未评估' if x is None else f'{float(F(x)):.6f}'


def finish(budget,bindings,learners,records,stage,failure):
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    oldbase={int(i):{k:F(v) for k,v in a.items()} for i,a in read(OLD/'training_baselines.json').items()}
    bases={('train',i):a for i,a in oldbase.items()}
    for r in records:
        if r['metadata']['kind']=='baseline':bases['validation',r['metadata']['index']]={k:F(v) for k,v in r['values'].items()}
    summaries=[];sample_rows=[];csvrows=[]
    for seed in SEEDS:
        for arm in ARMS:
            learner=learners.get((arm,seed));splits={}
            for split,size in (('train',8),('validation',16)):
                selected=sorted([r for r in records if r['metadata']['kind']=='final' and r['metadata']['split']==split
                    and r['metadata']['arm']==arm and r['metadata']['seed']==seed],key=lambda r:r['metadata']['index'])
                if len(selected)!=size:splits[split]=None;continue
                deltas=[];raw=[];refs=[]
                for r in selected:
                    i=r['metadata']['index'];v=r['values'];b=bases[split,i]
                    delta=[100*s*(F(v[k])-b[k]) for k,s in zip(COST_KEYS,SIGNS)]
                    deltas.append(delta);raw.append([100*F(v[k]) for k in KEYS]);refs.append([100*b[k] for k in KEYS])
                    sample_rows.append(dict(seed=seed,arm=arm,split=split,index=i,cost_delta_pp=delta,
                        metrics_percent=raw[-1],reference_percent=refs[-1]))
                d=average(deltas);loo=[]
                for omitted in range(size):
                    v=average([x for j,x in enumerate(deltas) if j!=omitted])
                    loo.append(dict(omitted_index=selected[omitted]['metadata']['index'],cost_delta_pp=v,
                        side_constraints_noninferior=joint(v),joint_time_improvement=joint(v) and v[0]<-TOL))
                best=min(range(size),key=lambda i:deltas[i][0]);benefit=[-v[0] for v in deltas];total=sum(benefit)
                sensitivity=dict(positive_time_sample_count=sum(v>TOL for v in benefit),
                    best_index=selected[best]['metadata']['index'],best_absolute_time_benefit_pp=benefit[best],
                    best_share_of_net_benefit=benefit[best]/total if total>TOL else None,
                    delete_best=loo[best],leave_one_out=loo,
                    all_deletions_joint_positive=all(v['joint_time_improvement'] for v in loo))
                splits[split]=dict(samples=size,mean_cost_delta_pp=d,metrics_percent=average(raw),reference_percent=average(refs),
                    empirical_side_feasible=joint(d),max_positive_constraint_residual_pp=max(F(0),*d[1:]),
                    substantive_time_gain=d[0]<=-F(1,100),sensitivity=sensitivity)
                csvrows.append(dict(seed=seed,arm=arm,split=split,n=size,**{f'delta_{k}_pp':str(v) for k,v in zip(COST_KEYS,d)},
                    feasible=joint(d),positive_time_samples=sensitivity['positive_time_sample_count'],
                    best_index=sensitivity['best_index'],delete_best_time_delta_pp=str(loo[best]['cost_delta_pp'][0])))
            train=splits['train'];val=splits['validation']
            gap=None if train is None or val is None else dict(
                relative_cost_gap_pp=[b-a for a,b in zip(train['mean_cost_delta_pp'],val['mean_cost_delta_pp'])],
                raw_metric_gap_pp=[b-a for a,b in zip(train['metrics_percent'],val['metrics_percent'])],
                scope='fixed train subset 0..7 versus validation 0..15; not full-training risk or pure overfit attribution')
            logs=[] if learner is None else learner.logs
            summaries.append(dict(seed=seed,arm=arm,episodes=0 if learner is None else learner.episodes,
                candidate_updates=len(logs),accepted_updates=sum(r['accepted'] for r in logs),
                restoration_updates=sum(r['restoration'] for r in logs),train_subset=train,validation=val,
                generalization=gap,logs=logs))
    contrasts=[]
    for seed in SEEDS:
        pair={r['arm']:r for r in summaries if r['seed']==seed};a=pair['noVQ']['validation'];b=pair['VQ']['validation']
        contrasts.append(dict(seed=seed,VQ_minus_noVQ_cost_pp=None if a is None or b is None else [y-x for x,y in zip(a['mean_cost_delta_pp'],b['mean_cost_delta_pp'])]))
    complete=stage=='completed' and failure is None
    vals=[r['validation'] for r in summaries]
    recommended=complete and all(v is not None and v['empirical_side_feasible'] and v['substantive_time_gain']
        and v['sensitivity']['all_deletions_joint_positive'] for v in vals)
    counts=dict(prior_started=33,prior_complete=32,prior_incomplete=1,new_started=budget.count-33,
        new_complete_audited=len(records),cumulative_started=budget.count,cumulative_complete=32+len(records),
        cumulative_incomplete=1+(budget.count-33-len(records)),
        new_training_complete=sum(r['metadata']['kind']=='training' for r in records),
        new_baseline_complete=sum(r['metadata']['kind']=='baseline' for r in records),
        new_final_evaluations=sum(r['metadata']['kind']=='final' for r in records),
        fixed_replays=sum(r['metadata']['kind']=='replay' for r in records))
    checked={k:sum(r['checks'][k] for r in records) for k in ('decisions','decodes','callbacks','shaping_identities')}
    seals=read(OUT/'weights_seal.json') if (OUT/'weights_seal.json').exists() else None
    if seals:
        for r in seals['models']:assert sha(ROOT/r['path'])==r['sha256']
    decision=dict(completed=complete,stopped_at=stage,mechanism16_passed=read(OUT/'mechanism_gate.json')['passed'] if (OUT/'mechanism_gate.json').exists() else None,
        counts=counts,cumulative_elapsed_seconds=budget.elapsed(),checks=checked,
        budget_respected=budget.count<=580 and budget.elapsed()<1800,upgrade_recommended=recommended,
        RL_independent_advantage_established=False,real_task_near_optimality_established=False,
        old_branch_remains_stopped=True,old_weights_unchanged=True,confirmation_access=False,
        G8_original=False,no_automatic_retry=True,
        interpretation='exploratory fixed-budget policy results only; no BC control or real-task tight bound')
    write(OUT/'model_results.json',rational(summaries));write(OUT/'sample_results.json',rational(sample_rows))
    write(OUT/'VQ_contrasts.json',rational(contrasts));write(OUT/'records.json',rational(records));write(OUT/'decision.json',decision)
    if csvrows:
        with (OUT/'generalization.csv').open('x',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(csvrows[0]));writer.writeheader();writer.writerows(csvrows)
    report=f'''# 修复版v2探索性学习结果

2026-10-15。题目、四流78报文、p=0.1、64ms完整FLUSH及旧有限分支停止状态保持。原G8未通过。本轮为真实事件引擎中的有限12机会控制，不是硬件部署或全会话任意动作优化。

## 执行与停止

本轮状态：**{stage}**；前16回合机制门：**{decision['mechanism16_passed']}**。v1源与失败记录保持。v2只修复公开请求JSON规范化；学习算法、种子、网络、数据命名空间和贪心部署继承v1。

累计启动{budget.count}次，其中完整且审计通过{counts['cumulative_complete']}次、未完整/未通过审计{counts['cumulative_incomplete']}次；包含此前32基准与1失败。v2新增训练{counts['new_training_complete']}、验证基准{counts['new_baseline_complete']}、最终评价{counts['new_final_evaluations']}、固定重放{counts['fixed_replays']}。累计实验耗时约{budget.elapsed():.3f}秒，包含v1的37.766秒和v2接口集成、训练、评价及复核，不含版本源码准备。计数/时间预算遵守：{decision['budget_respected']}。

'''
    if failure:report+=f"停止原因：`{failure['error']}`，阶段`{failure['stage']}`。没有自动重试；缺失结果不填0。详细堆栈见failure.json。\n\n"
    integration_path=OUT/'integration.json'
    if integration_path.exists():
        it=read(integration_path)
        report+=f"接口集成通过：{it['counts']['controller_calls']}次冻结公开状态调用、{it['counts']['callbacks']}次实际控制器回调；5项负例被拒绝，无引擎执行或参数更新。未覆盖的已有快照边界：{it['snapshot_coverage_gaps']}。这些重放仅核验相同初始策略接口，不代替真实采样动作后的轨迹。\n\n"
    report+='''## 逐种子最终策略

所有差值为相对同外生实现recent的百分点；成本统一越小越好。可行性仅指四旁指标的经验均值非劣。主策略固定为最终64回合贪心，不选中途最优。训练侧仅固定0–7八个实现，验证为0–15十六个实现。

|种子|臂|完整训练回合|接受/候选更新|训练子集时间差|验证时间差|验证最大旁约束残差|验证联合可行|相对时间泛化差距|验证时间正例数|删除最佳后时间差|
|---|---|---:|---|---:|---:|---:|---|---:|---:|---:|
'''
    for r in summaries:
        a=r['train_subset'];b=r['validation'];g=r['generalization']
        report+='|'+ '|'.join(map(str,[r['seed'],r['arm'],r['episodes'],f"{r['accepted_updates']}/{r['candidate_updates']}",
            fmt(None if a is None else a['mean_cost_delta_pp'][0]),fmt(None if b is None else b['mean_cost_delta_pp'][0]),
            fmt(None if b is None else b['max_positive_constraint_residual_pp']),
            '未评估' if b is None else b['empirical_side_feasible'],fmt(None if g is None else g['relative_cost_gap_pp'][0]),
            '未评估' if b is None else b['sensitivity']['positive_time_sample_count'],
            fmt(None if b is None else b['sensitivity']['delete_best']['cost_delta_pp'][0])]))+'|\n'
    report+='''
泛化差距为“验证相对recent差值−训练子集相对recent差值”，正值表示验证侧相对表现更差；原始六指标差距也完整保存。不能把两个有限样本集合的差异全部解释为过拟合。

## 单样本依赖与VQ作用

每模型保留验证16样本完整配对结果与全部16次逐一删除。删除只用于敏感性分析，不修改主样本集。若净时间收益不为正，不给出易误导的最佳样本贡献比；所有旁约束随删除一起重算。旧索引5不用于筛选新实现。

'''
    for r in summaries:
        b=r['validation']
        if b is None:continue
        s=b['sensitivity'];report+=f"- seed{r['seed']}/{r['arm']}：最佳验证坐标{s['best_index']}，绝对时间收益{fmt(s['best_absolute_time_benefit_pp'])}pp；删最佳后旁约束非劣={s['delete_best']['side_constraints_noninferior']}，全部删除仍联合正收益={s['all_deletions_joint_positive']}。\n"
    report+='\n逐种子VQ−无VQ验证成本向量（时间、平均合同、最差流、负按时、负合同满足）如下：\n\n'
    for r in contrasts:
        report+=f"- seed{r['seed']}："+('未评估' if r['VQ_minus_noVQ_cost_pp'] is None else ', '.join(fmt(v) for v in r['VQ_minus_noVQ_cost_pp']))+' pp。\n'
    report+=f'''
## 研究判断

是否建议升级真实任务训练投入：**{recommended}**。筛查要求全部六模型三种子相对recent旁约束非劣、时间收益至少0.01pp，并且删除任一单样本后仍有联合正收益。未通过时停止扩大训练预算，不据此否定一般RL空间。

本试验最多8次候选更新/模型，不能证明优化充分或接近真实上限。无公平充分优化BC/监督对照，不能建立RL独立优势；16验证实现与3训练种子不能证明总体显著性、总体联合约束或逐会话SLA。VQ为公开历史债务摘要；两臂结果不能单独识别信用分配因果机制。

独立轨迹复核：新增{checked['decisions']}份因果决策、{checked['decodes']}次解码、{checked['callbacks']}次公开回调、{checked['shaping_identities']}份完整终端势差恒等式。另复核原32基准。势差未用作差异奖励。最终权重评价前封存、评价后哈希保持；此前冻结输入与旧权重未改变。

## 复现文件

协议`G8_RL_EXPLORATORY_LEARNING_V2_PROTOCOL.md`；包`research/g8_rl_exploratory_learning_v2`，入口`python -B -m r20_6g_tsn.research.g8_rl_exploratory_learning_v2.run`，独占创建，禁止覆盖重跑。证据目录`artifacts/g8_rl_exploratory_learning_v2`。

`integration.json`为接口门，`mechanism_gate.json`为六模型16回合门，`weights_seal.json`为验证前权重封存；`model_results.json`、`sample_results.json`、`generalization.csv`保存逐模型/逐样本/泛化完整数据；`VQ_contrasts.json`保存臂间差值；`decision.json`、计数凭证、完整压缩轨迹及`delivery_manifest.json`支持复核。未进入相应阶段的文件可以不存在，不能据此补造评价。
'''
    REPORT.write_text(report,encoding='utf-8')
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    for p in (REPORT,*Path(__file__).parent.glob('*.py'),*OUT.rglob('*')):
        if p.is_file():bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    assert budget.count<=580 and budget.elapsed()<1800
    write(OUT/'delivery_manifest.json',dict(bindings=bindings,completed=complete,cumulative_started=budget.count,
        cumulative_elapsed_seconds=budget.elapsed(),old_branch_remains_stopped=True,G8_original=False))
    print(dict(FINAL=decision,report=str(REPORT)),flush=True)

import csv
from .core import *


def fmt(x):return '不适用' if x is None else f'{float(F(x)):.12g}'
def vec(x):return ', '.join(fmt(v) for v in x)


def contrasts(records):
    by={(r['plan'],r['seed'],r['kind']):r for r in records if not r['label'].endswith('C97T0')}
    results=[]
    for k in (1,2):
        for seed in SEEDS:
            if not all((k,seed,kind) in by for kind in ('O_D','B_D','O_M','B_M')):continue
            costs={kind:by[k,seed,kind]['evaluation']['delta_pp'] for kind in ('O_D','B_D','O_M','B_M')}
            gain={kind:by[k,seed,kind]['evaluation']['time_gain_pp'] for kind in costs}
            delta=lambda x,y:tuple(a-b for a,b in zip(costs[x],costs[y]))
            results.append(dict(plan=k,seed=seed,time_gain_pp=gain,
                same_data_recompute_cost_effect=delta('B_D','O_D'),
                feedback_effect_online=delta('O_M','O_D'),feedback_effect_batch=delta('B_M','B_D'),
                recompute_effect_model=delta('B_M','O_M'),
                interaction=tuple(a-b-c+d for a,b,c,d in zip(costs['B_M'],costs['O_M'],costs['B_D'],costs['O_D'])),
                role='paired diagnostic; no main-candidate substitution'))
    return results


def residual_summary(all_residuals):
    out=[]
    keys=('historical_target_residual','feedback_target_difference','deployment_target_difference')
    for (k,seed),rows in all_residuals.items():
        summary={key:dict(mean_absolute=tuple(sum(abs(r[key][j]) for r in rows)/len(rows) for j in range(5)),
                          max_absolute=tuple(max(abs(r[key][j]) for r in rows) for j in range(5)),
                          nonzero_rows=sum(any(r[key]) for r in rows)) for key in keys}
        out.append(dict(plan=k,seed=seed,support_rows=len(rows),summary=summary,
            root_rows=[r for r in rows if r['node']==0],
            model_targets_with_unknown_mass=sum(r['model_unknown_mass']>0 for r in rows),
            interpretation='final fixed-Q one-step residuals; not causal percentages of policy costs'))
    return out


def output(records,residuals,budget,gate,model_stage,failure,stage):
    save(OUT/'cell_results.json',records)
    paired=contrasts(records);save(OUT/'factor_contrasts.json',paired)
    summary=residual_summary(residuals);save(OUT/'residual_summary.json',summary)
    with (OUT/'all_cells.csv').open('x',encoding='utf-8-sig',newline='') as f:
        fields=['label','plan','seed','kind','primary','root_action','feasible','success','gain_pp','gap_pp','delta_T_pp','delta_A_pp','delta_W_pp','delta_M_pp','delta_S_pp','expected_unknown_decisions']
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in records:
            e=r['evaluation'];row=dict(label=r['label'],plan=r['plan'],seed=r['seed'],kind=r['kind'],primary=r['primary'],
                root_action=r['root_action'],feasible=e['strictly_feasible'],success=e['success'],gain_pp=str(e['time_gain_pp']),
                gap_pp=e['certified_gap_pp'],expected_unknown_decisions=e.get('expected_unvisited_action_decisions_per_path'))
            row.update({key:str(value) for key,value in zip(fields[10:15],e['delta_pp'])});writer.writerow(row)
    main=[r for r in records if r['kind']=='B_D' and not r['label'].endswith('C97T0')]
    censored=next((r for r in records if r['label'].endswith('C97T0')),None)
    complete=failure is None and stage=='completed'
    decision=dict(completed=complete,correctness_passed=failure is None,phase1_gate=gate,
        model_stage_executed=model_stage,main_success_count=sum(r['evaluation']['success'] for r in main),
        main_cells=len(main),main_candidate='B_D',no_best_variant_selection=True,
        stop=True,real_training_admitted=False,old_branch_stopped=True,real_v2_stopped=True,
        G8_original=False,RL_independent_advantage_proven=False,VQ_advantage_proven=False,
        reason='protocol_complete_main_gate_failed' if complete and not gate.get('joint_and_label_success') else
               'protocol_complete_frozen_graph_only' if complete else 'correctness_or_budget_stop',**budget.receipt())
    save(OUT/'decision.json',decision)
    lines=['# 固定日志反馈与估计机制分离：执行报告','',
        '日期：2026-10-16。严格依据已登记协议，另立g8_rl_feedback_estimator_v1版本。原题目、物理场景、H及五成本保持；旧分支/v2停止。', '',
        f'本次完成={complete}；预定主候选只有B_D（经验反馈的最终反向重算）。模型反馈与旁排序仅为诊断，不替换主结论。阶段2执行={model_stage}。', '',
        '## 六单元主候选与第97标签控制','',
        '|图|种子|原O_D收益pp|B_D收益pp|B_D四旁可行|B_D认证差距pp|达标|未知动作预期决策数/路径|',
        '|---|---|---:|---:|---|---:|---|---:|']
    lookup={(r['plan'],r['seed'],r['kind']):r for r in records if not r['label'].endswith('C97T0')}
    for r in main:
        e=r['evaluation'];old=lookup[r['plan'],r['seed'],'O_D']['evaluation']
        lines.append(f'|{r["plan"]}|{r["seed"]}|{fmt(old["time_gain_pp"])}|{fmt(e["time_gain_pp"])}|{e["strictly_feasible"]}|{fmt(e["certified_gap_pp"])}|{e["success"]}|{fmt(e["expected_unvisited_action_decisions_per_path"])}|')
    lines.extend(['',f'预定联合标准：{gate}。四旁可行必须精确非劣；正图近界差距≤min(0.001pp,空间10%)；零图时间不劣于参考。报告的是原始候选，没有用回退参考冒充成功。',''])
    if censored:
        original=lookup[2,43,'B_D'];a=original['evaluation'];b=censored['evaluation']
        lines.extend([f'正图seed43原始/置零根动作={original["root_action"]}/{censored["root_action"]}，收益={fmt(a["time_gain_pp"])}/{fmt(b["time_gain_pp"])}pp；原始/置零近界成功={a["success"]}/{b["success"]}。仅变第97路径终端时间标签，计数、转移与四旁标签保持。', '',
            ('原始与置零同时成功，本次有限干预未破坏成功；不外推跨日志稳健。' if a['success'] and b['success'] else
             '原始成功在置零后消失，当前主候选仍依赖该单标签。' if a['success'] and not b['success'] else
             '原始主候选本身未成功，不能将两者同失败称为消除单事件依赖；该标签控制只报告敏感性。'), ''])
    lines.extend(['## 模型期望反馈与因素交互','',
                  '|图|种子|O_D收益pp|B_D收益pp|O_M收益pp|B_M收益pp|O_M可行/达标|B_M可行/达标|',
                  '|---|---|---:|---:|---:|---:|---|---|'])
    for r in paired:
        k=r['plan'];seed=r['seed'];om=lookup[k,seed,'O_M']['evaluation'];bm=lookup[k,seed,'B_M']['evaluation']
        g=r['time_gain_pp'];lines.append(f'|{k}|{seed}|{fmt(g["O_D"])}|{fmt(g["B_D"])}|{fmt(g["O_M"])}|{fmt(g["B_M"])}|{om["strictly_feasible"]}/{om["success"]}|{bm["strictly_feasible"]}/{bm["success"]}|')
    lines.extend(['','五成本配对差、反馈×重算交互及逐种子结果见factor_contrasts.json、all_cells.csv。模型核只用于已访问行，未知行保持(1,0,0,0,0)，不是完整反馈；模型控制成功不能记作采样RL增量。',''])
    for k in (1,2):
        for seed in SEEDS:
            if not all((k,seed,kind) in lookup for kind in ('B_D','O_M','B_M')):continue
            bd=lookup[k,seed,'B_D']['evaluation'];om=lookup[k,seed,'O_M']['evaluation'];bm=lookup[k,seed,'B_M']['evaluation']
            if not bd['success'] and bm['success']:
                message='批量机制固定时，模型反馈通过而日志反馈失败，支持该控制下的反馈信息瓶颈；不证明普通增样必能修复。'
            elif not bm['success']:
                message='局部模型期望控制仍未通过，完整全图正控制通过；未知支持边界与决策不足未被排除，不能判为没有空间或优化已经充分。'
            else:message='同日志主候选已通过此单元；仍须六单元联合与标签门，不用该单元替代整体判断。'
            if bm['success'] and not om['success']:message+=' 同模型反馈下仅反向重算通过，估计机制仍有作用。'
            lines.append(f'- 图{k}/seed{seed}：{message}')
    lines.extend(['','## 零图旁排序正控制','',
                  '只在旧主候选三个竞争节点0、1、3替换四旁Q为冻结全反馈续策Q，时间Q及其他内容保持。该控制使用最优续策信息，只证明条件性决策修复，不证明日志能学到正确旁成本。','',
                  '|种子|四旁可行|收益pp|五成本相对参考残差pp|达标|','|---|---|---:|---|---|'])
    for r in records:
        if r['kind']=='exact_sides':
            e=r['evaluation'];lines.append(f'|{r["seed"]}|{e["strictly_feasible"]}|{fmt(e["time_gain_pp"])}|{vec(e["delta_pp"])}|{e["success"]}|')
    lines.extend(['','## 固定Q残差及支持边界','',
        '逐行精确分解：Q−模型部署目标 = 历史/最终经验目标残差 + 经验/模型反馈目标差 + 备份/部署目标差。所有恒等式及独立实现均要求精确一致。这不是业务收益的因果百分比；历史目标残差包含目标策略随训练变化，不等于代码错误。','',
        '|图|种子|历史目标非零行|反馈目标非零行|备份/部署非零行|含未知后继的模型目标行|','|---|---|---:|---:|---:|---:|'])
    for r in summary:
        s=r['summary'];lines.append(f'|{r["plan"]}|{r["seed"]}|{s["historical_target_residual"]["nonzero_rows"]}|{s["feedback_target_difference"]["nonzero_rows"]}|{s["deployment_target_difference"]["nonzero_rows"]}|{r["model_targets_with_unknown_mass"]}|')
    lines.extend(['','每行未知后继概率在targets文件中记录，部署对未知行使用在evaluations中记录。每路径未知动作决策数是期望计数，可大于1，不是至少发生一次的概率。残差大小、根行分量及未知支持均见residual_summary.json。','',
                  '## 停止、预算及研究结论','',
                  f'执行状态：{stage}；失败记录：{failure}。预算凭证（报告生成时）：{budget.receipt()}。完整收尾计时及最终哈希见final_receipt.json。', '',
                  '若B_D联合或标签标准任一失败，本修复路线不升级；诊断控制成功不替代主失败。全部标准即便通过，也只代表固定小图机制通过，不能自动准入真实训练。没有新增路径、真实执行/训练或额外最优策略搜索，旧累计578不变。', '',
                  '本次最多验证同一场景、既有小图和冻结日志下的反馈/机制差异，不是独立数据泛化试验。正图局部认证空间仍存在，零图空间仍为0；RL独立优势、VQ增量及真实任务近上限结论均未建立。不挑最佳变体，G8未通过及旧停止保持。'])
    with REPORT.open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    return decision

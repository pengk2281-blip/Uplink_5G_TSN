"""Predefined paired endpoints; consumes only the completed P1 result matrix."""
import json
from pathlib import Path

import numpy as np

METRICS = ('J', 'on_time_ratio', 'average_excess', 'worst_flow_miss', 'time_excess',
           'satisfied_ratio', 'undelivered', 'late', 'attempts', 'retries',
           'controller_mean_ms', 'controller_p95_ms', 'trajectory_seconds')
SIDES = ('on_time_ratio', 'worst_flow_miss', 'time_excess', 'satisfied_ratio')
SIGNS = np.array([-1., 1., 1., -1.])


def dependence(values):
    """One value per common external realization, after any seed averaging."""
    values = np.asarray(values, dtype=float)
    loo = (values.sum() - values) / (len(values) - 1)
    benefit = -values; total = float(benefit.sum())
    largest = int(np.argmax(benefit))
    return dict(mean=float(values.mean()), leave_one_out_means=loo.tolist(),
        maximum_leave_one_out_mean=float(loo.max()), all_leave_one_out_beneficial=bool((loo < -1e-12).all()),
        largest_benefit_index=largest, largest_single_benefit=float(benefit[largest]),
        largest_single_share_of_net_benefit=float(benefit[largest] / total) if total > 1e-12 else None,
        largest_harm_index=int(np.argmax(values)), per_realization_delta=values.tolist())


def analyze(folder, spec, budget):
    from .run import write
    folder = Path(folder)
    rows = json.loads((folder / 'records.json').read_text(encoding='utf-8'))
    seeds = (42, 43, 44); arms = ('A0', 'S', 'V', 'C'); modes = ('greedy', 'sample')
    def vector(r):
        return np.array([r['values'][k] for k in METRICS], dtype=float)
    matrices = {}; raw = {}
    for seed in seeds:
        for arm in arms:
            for mode in modes:
                group = [r for r in rows if r['category'] in
                    ('RL_validation_greedy_and_two_samples', 'BC_validation_greedy_and_two_samples')
                    and r['seed'] == seed and r['arm'] == arm and r['mode'] == mode]
                assert len(group) == (32 if mode == 'greedy' else 64)
                per = []
                for i in range(32):
                    same = [r for r in group if r['index'] == i]
                    assert len(same) == (1 if mode == 'greedy' else 2)
                    per.append(np.mean([vector(r) for r in same], axis=0))
                matrices[seed, arm, mode] = np.stack(per)
                raw[seed, arm, mode] = group
    for arm in ('teacher', 'recent'):
        group = [r for r in rows if r['category'] == 'teacher_and_recent_validation' and r['arm'] == arm]
        assert len(group) == 32
        matrix = np.stack([vector(next(r for r in group if r['index'] == i)) for i in range(32)])
        for seed in seeds:
            for mode in modes:
                matrices[seed, arm, mode] = matrix
    boot = np.random.default_rng(2026101602).integers(0, 32, size=(10000, 32))
    ji = METRICS.index('J'); si = [METRICS.index(k) for k in SIDES]
    means = {}; paired = {}; primary = {}; business = {}; fits = json.loads((folder / 'BC_fit.json').read_text())
    for seed in seeds:
        means[str(seed)] = {}
        paired[str(seed)] = {}
        for mode in modes:
            means[str(seed)][mode] = {}
            paired[str(seed)][mode] = {}
            for arm in (*arms, 'teacher', 'recent'):
                matrix = matrices[seed, arm, mode]
                means[str(seed)][mode][arm] = {k: float(matrix[:, j].mean()) for j, k in enumerate(METRICS)}
                if arm in arms:
                    originals = raw[seed, arm, mode]
                    means[str(seed)][mode][arm]['all_contracts_path_fraction'] = float(np.mean(
                        [abs(r['values']['satisfied_ratio'] - 1.) < 1e-12 for r in originals]))
            for control in ('S', 'A0', 'C', 'teacher', 'recent'):
                delta = matrices[seed, 'V', mode] - matrices[seed, control, mode]
                paired[str(seed)][mode]['V-' + control] = dict(
                    metric_differences={k: float(delta[:, j].mean()) for j, k in enumerate(METRICS)},
                    J_win=int((delta[:, ji] < -1e-12).sum()), J_tie=int((abs(delta[:, ji]) <= 1e-12).sum()),
                    J_loss=int((delta[:, ji] > 1e-12).sum()),
                    dependence=dependence(delta[:, ji]),
                    descriptive95_J_interval=np.quantile(delta[:, ji][boot].mean(1), [.025, .975]).tolist())
    for control in ('S', 'A0'):
        all_delta = np.stack([matrices[s, 'V', 'greedy'] - matrices[s, control, 'greedy'] for s in seeds])
        by_realization = all_delta[:, :, ji].mean(0)
        means_by_seed = all_delta[:, :, ji].mean(1)
        dep = dependence(by_realization)
        interval = np.quantile(by_realization[boot].mean(1), [.0125, .9875])
        point = bool(dep['mean'] <= -.0005 and (means_by_seed < -1e-12).sum() >= 2
                     and dep['all_leave_one_out_beneficial'])
        primary['V-' + control] = dict(**dep, by_seed=means_by_seed.tolist(),
            adjusted97_5_J_interval=interval.tolist(), favorable_seeds=int((means_by_seed < -1e-12).sum()),
            point_screen_passed=point, interval_supports_improvement=bool(interval[1] < 0),
            supported_exploratory_effect=bool(point and interval[1] < 0))
        business['V-' + control] = {}
        for mode in modes:
            dd = np.stack([matrices[s, 'V', mode][:, si] - matrices[s, control, mode][:, si]
                           for s in seeds]) * SIGNS
            pooled = dd.mean((0, 1))
            business['V-' + control][mode] = dict(cost_names=['on_time_loss','worst_flow_miss','time_excess','unsatisfied_ratio'],
                grand_mean_residual=pooled.tolist(), by_seed_mean=dd.mean(1).tolist(),
                worst_realization_residual=dd.max((0, 1)).tolist(),
                no_mean_deterioration=bool((pooled <= 1e-12).all()))
    generalization = {}
    for seed in seeds:
        generalization[str(seed)] = {}
        for arm in ('A0', 'S', 'V'):
            group = [r for r in rows if r['category'] == 'RL_final_greedy_training_reuse'
                     and r['seed'] == seed and r['arm'] == arm]
            assert len(group) == 4 and sorted(r['index'] for r in group) == [0,25,50,75]
            train = float(np.mean([r['values']['J'] for r in group]))
            val = float(matrices[seed, arm, 'greedy'][:, ji].mean())
            generalization[str(seed)][arm] = dict(final_greedy_train_J=train,
                final_greedy_validation_J=val, validation_minus_training_J=val-train,
                training_realizations=4,validation_realizations=32,descriptive_only=True)
    supported = all(p['supported_exploratory_effect'] for p in primary.values())
    point = all(p['point_screen_passed'] for p in primary.values())
    all_business = all(business[c][m]['no_mean_deterioration'] for c in business for m in modes)
    sampled_directions = {}
    for control in ('S','A0'):
        values = np.stack([matrices[s,'V','sample'][:,ji]-matrices[s,control,'sample'][:,ji] for s in seeds])
        sampled_directions['V-'+control] = dict(grand_mean=float(values.mean()),
            by_seed=values.mean(1).tolist(),favorable_seeds=int((values.mean(1)<-1e-12).sum()))
    sampled_ok = all(v['grand_mean'] < -1e-12 and v['favorable_seeds'] >= 2 for v in sampled_directions.values())
    fit_rates = [fits[str(seed)][part]['multiple_accuracy']
                 for seed in seeds for part in ('demo', 'validation_teacher')]
    # Unchanged >=95% AND criterion, with explicit unknown for unsaved inputs.
    bc_fit_ok = (False if any(x is not None and x < .95 for x in fit_rates)
                 else None if any(x is None for x in fit_rates) else True)
    baseline_descriptive = {}
    for control in ('C','teacher','recent'):
        baseline_descriptive['V-'+control] = {}
        for mode in modes:
            delta = np.stack([matrices[s,'V',mode]-matrices[s,control,mode] for s in seeds])
            realization = delta[:,:,ji].mean(0)
            baseline_descriptive['V-'+control][mode] = dict(mean_delta_J=float(realization.mean()),
                by_seed_delta_J=delta[:,:,ji].mean(1).tolist(),
                descriptive95_J_interval=np.quantile(realization[boot].mean(1),[.025,.975]).tolist(),
                business_cost_residual=(delta[:,:,si]*SIGNS).mean((0,1)).tolist(),
                no_business_mean_deterioration=bool(((delta[:,:,si]*SIGNS).mean((0,1))<=1e-12).all()))
    decision = dict(technical_execution_passed=True, all16_gate_passed=True,
        VQ_point_screen_passed=point, supported_exploratory_VQ_effect=supported,
        primary_uncertain=bool(point and not supported), both_mode_business_nonregression=all_business,
        practical_two_policy_advantage=bool(supported and all_business and sampled_ok),
        BC_fit_threshold_passed=bc_fit_ok, RL_independent_superiority_certified=False,
        RL_exploratory_all_baseline_J_means_favorable=all(
            baseline_descriptive[c][m]['mean_delta_J'] < -1e-12
            for c in baseline_descriptive for m in modes),
        next='review evidence; no automatic confirmation' if supported else 'stop candidate verification; no local repair or extra training',
        original_G8_passed=False,old_stop_states_unchanged=True)
    result=dict(budget=budget,decision=decision,means_by_seed=means,paired_by_seed=paired,
                primary=primary,business=business,sampled_directions=sampled_directions,
                baseline_comparisons=baseline_descriptive,generalization=generalization,BC_fit=fits,
                uncertainty_scope='32 paired external realizations, three fixed training seeds; no universal RL or safety inference')
    result['BC_fit_scope_note'] = 'Full validation teacher-state fit unavailable:3328 missing inputs; no extra rollout or label requested; unchanged threshold not waived.'
    write(folder/'analysis.json',result)
    text=['# P1表征比较执行结果','',
          '本版仅补齐292次评价，合并原1896次完成记录；旧1次中断启动已累计计费，权重与判据不变。',
          f"完整执行{budget['completed']}/{budget['started']}次，失败{budget['failed']}次；分析开始时累计{budget['elapsed_seconds']/60:.2f}分钟。最终成本以stop.json为准。",
          '本报告区分技术正确、表征效果、RL独立增量与业务代价；原G8未通过及旧停止保持。',
          'BC完整teacher验证状态输入有3328行未被原程序保存，完整拟合率未知；已报告4096行示范拟合及新保存768行验证子集，不替代完整检查。','',
          '## 主比较（最终贪心）','',
          '|比较|平均ΔJ(pp)|三个种子ΔJ(pp)|调整后97.5%区间(pp)|删一实现后最差均值(pp)|点筛查/区间支持|',
          '|---|---:|---|---|---:|---|']
    fmt=lambda x:f'{100*x:.6f}'
    for name,v in primary.items():
        text.append(f"|{name}|{fmt(v['mean'])}|{', '.join(map(fmt,v['by_seed']))}|{', '.join(map(fmt,v['adjusted97_5_J_interval']))}|{fmt(v['maximum_leave_one_out_mean'])}|{v['point_screen_passed']}/{v['interval_supports_improvement']}|")
    text+=['','## 逐种子部署表现','',
           'J、按时率、最差流失期、时间超额、合同满足均为%；sample为同实现两条完整路径成本的平均。', '',
           '|种子|组别|策略|J|按时率|最差流失期|时间超额|合同满足|',
           '|---|---|---|---:|---:|---:|---:|---:|']
    for seed in seeds:
        for mode in modes:
            for arm in arms:
                v=means[str(seed)][mode][arm]
                text.append(f"|{seed}|{'BC' if arm=='C' else arm}|{mode}|"+'|'.join(fmt(v[k]) for k in ('J','on_time_ratio','worst_flow_miss','time_excess','satisfied_ratio'))+'|')
    text+=['','## 公开规则与RL独立增量','',
           '|规则|J(%)|按时率(%)|最差流失期(%)|时间超额(%)|合同满足(%)|','|---|---:|---:|---:|---:|---:|']
    for arm in ('teacher','recent'):
        v=means['42']['greedy'][arm]
        text.append('|'+arm+'|'+'|'.join(fmt(v[k]) for k in ('J','on_time_ratio','worst_flow_miss','time_excess','satisfied_ratio'))+'|')
    text+=['',f'BC多选择状态拟合≥95%门槛：{bc_fit_ok}。规则/BC对照为探索描述；本轮不认证一般RL独立领先。',
           '完整成本、拟合、逐种子与两策略对照见analysis.json，不隐去非RL更优或拟合不足。','',
           '## 业务代价','',
           '|比较|策略|按时损失Δ(pp)|最差失期Δ(pp)|时间超额Δ(pp)|不满足比例Δ(pp)|均值逐项不退化|',
           '|---|---|---:|---:|---:|---:|---|']
    for name,mm in business.items():
        for mode,v in mm.items():
            text.append(f'|{name}|{mode}|'+ '|'.join(map(fmt,v['grand_mean_residual']))+f"|{v['no_mean_deterioration']}|")
    text+=['','该检查仅为有限样本总体均值，不是逐路径或总体SLA保证；最坏实现和逐种子残差保留在原始结果中。','',
           '## 最终固定策略的泛化差距','',
           '固定训练索引0/25/50/75，仅4实现，以下为贪心描述；采样及BC的部署泛化差距未知。', '',
           '|种子|组别|训练J(%)|验证J(%)|验证−训练(pp)|','|---|---|---:|---:|---:|']
    for seed in seeds:
        for arm,v in generalization[str(seed)].items():
            text.append(f'|{seed}|{arm}|'+ '|'.join(fmt(v[k]) for k in ('final_greedy_train_J','final_greedy_validation_J','validation_minus_training_J'))+'|')
    text+=['','## 单实现依赖','']
    for name,v in primary.items():
        share=v['largest_single_share_of_net_benefit']
        text.append(f"- {name}：最大单实现收益索引{v['largest_benefit_index']}，占净收益{100*share:.2f}%；删任一实现仍有利={v['all_leave_one_out_beneficial']}。" if share is not None else
                    f"- {name}：净收益不为正，收益占比未定义；删任一实现仍有利={v['all_leave_one_out_beneficial']}。")
    text+=['','## 结论及停止','',
           f"表征点筛查={point}；区间支持的探索性VQ效果={supported}；双策略业务均值不退化={all_business}；双策略实用优势={decision['practical_two_policy_advantage']}。",
           f"下一步：{decision['next']}。不自动增加样本、种子、轮次或进行局部修复。",
           '所有结论限于当前物理负载、公开信息权限、固定模型和预算。既有终局负结果不因本轮结果而改判。','']
    (folder/'RESULTS.md').write_text('\n'.join(text),encoding='utf-8')
    return result

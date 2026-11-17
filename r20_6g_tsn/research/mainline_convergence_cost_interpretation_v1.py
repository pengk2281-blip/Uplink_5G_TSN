"""Read-only calibration from the complete100/1000/1000 trial."""
from collections import Counter
from pathlib import Path
from .mainline_convergence_cost_trial_v1_1.common import ROOT,BASE,read,sha,verify,write_at,seal,cells,settings

NEW=BASE/'artifacts/mainline_convergence_cost_trial_v1_1'
OLD=BASE/'artifacts/mainline_norm_reserve_trial_v1'
OUT=BASE/'artifacts/mainline_convergence_cost_interpretation_v1'
PROTO=BASE/'docs/MAINLINE_CONVERGENCE_COST_INTERPRETATION_V1_PROTOCOL.md'


def main():
    if OUT.exists():raise FileExistsError('one read-only cost analysis')
    manifest=NEW/'delivery_manifest.json';m=read(manifest);verify(m['bindings'],m['external'])
    assert read(NEW/'decision.json')['status']=='CONVERGENCE_COST_TRIAL_CLOSED'
    files=[Path(__file__),PROTO,manifest]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        authorization='用户要求完整覆盖、收敛成本和上限校准，明确100/1000/1000',new_solver_calls=0)
    write_at(OUT,'entry.json',e)
    ex=read(NEW/'execution.json');costs=read(NEW/'costs.json')['cells'];old=read(OLD/'budget_review.json')['cells']
    diagnostic=read(NEW/'diagnostic_review.json')['cells'];norm=read(NEW/'norm_review.json')['cells']
    assert [r['cell'] for r in costs]==cells() and ex['all_cells_attempted']
    rows=[]
    for r in costs:
        cell=r['cell'];previous=next(v for v in old if v['cell']==cell);d=next(v for v in diagnostic if v['cell']==cell)
        p=read(NEW/'representation'/f'{cell}.json')
        selection=read(OLD/'representation'/f'{cell}.json')['joint_correction']['target']
        assert p['joint_correction']['target']==selection
        rows.append(dict(**r,old_status=previous['certificate_status'],
            old_parameters=previous['counts']['parameter_evaluations'],old_J=previous['counts']['jacobian_evaluations'],
            old_solver_seconds=previous['solver_return_seconds'],old_censored_seconds=previous['censored_solver_observed_seconds'],
            newly_corrected=previous['certificate_status']!='SAFE_CORRECTION' and r['certificate_status']=='SAFE_CORRECTION',
            first_minimum=d.get('first_minimum'),last_minimum=d.get('last_minimum'),best_observed_minimum=d.get('best_observed_minimum'),
            last_major_iteration=d['last_major_iteration'],observed_positions=d['observed_distinct_points'],
            observed_feasible_points=d.get('observed_feasible_points'),accepted_iterates_known=False,target_rho=selection['score']))
    successes=[r for r in rows if r['kind']=='SUCCESSFUL_CONVERGENCE_COST']
    failures=[r for r in rows if r['kind']=='NATURAL_SOLVER_FAILURE_COST']
    censored=[r for r in rows if r['kind'] in ('ITERATION_CENSORED','RESOURCE_CENSORED')]
    metrics=dict(successful_convergence_cells=len(successes),natural_failure_cells=len(failures),censored_cells=len(censored),
        max_success_parameters=max((r['parameters'] for r in successes),default=None),
        max_success_J=max((r['J'] for r in successes),default=None),
        max_success_iterations=max((r['iterations'] for r in successes),default=None),
        max_success_seconds=max((r['solver_seconds'] for r in successes),default=None),
        successes_at_or_above_old_parameter_cap=sum(r['parameters']>64 for r in successes),
        successes_at_or_above_old_iteration_cap=sum(r['iterations']>20 for r in successes))
    decision=read(NEW/'decision.json')
    write_at(OUT,'analysis.json',dict(metrics=metrics,cells=rows,decision=decision,
        source_settings=settings(),new_solver_calls=0,complete_cost_unknown_cells=[r['cell'] for r in censored],
        successful_cost_not_defined_for_natural_failures=True))
    lines=['# 100/1000/1000诊断：预算是否足够与实际成本','',
        f"**18/18全部尝试，成功数值收敛{len(successes)}个，求解器自然失败{len(failures)}个，仍受限{len(censored)}个。安全纠错{decision['finite_correction_cells']}/18，整体可靠纠错={decision['reliable_correction_verified']}。",'',
        '此次实际执行用户指定100次迭代、1000次参数评价、1000次导数评价，不执行早先更高建议，不自动提高上限。成功成本、自然失败成本与截断成本分开统计；raw成功仍须独立安全认证。','',
        '|边界|旧状态|新状态|成本分类|迭代|参数/J|求解秒|','|---|---|---|---|---:|---:|---:|']
    for r in rows:
        sec=r['solver_seconds'] if r['solver_seconds'] is not None else r['censored_seconds']
        lines.append(f"|{r['cell']}|{r['old_status']}|{r['certificate_status']}|{r['kind']}|{r['iterations']}|{r['parameters']}/{r['J']}|{sec:.3f}|")
    lines.extend(['',
        f"成功数值收敛的最大实际消耗为{metrics['max_success_iterations']}次迭代、{metrics['max_success_parameters']}次参数评价、{metrics['max_success_J']}次导数评价及{metrics['max_success_seconds']}秒。这些是固定开发边界的观测，不是未见问题的充分上限保证。",'',
        '**更高上限的意义取决于实际停止原因。** 已在上限之前自行失败的点，不会因单纯提高未触发上限而继续搜索；应研究算法终止条件与约束可行性。仍触及100次迭代或1000次评价的点，其完整收敛成本继续未知，不能从这一轮断言更高预算无意义，也不能声称完整成本已获取。','',
        '100/1000/1000适合作为本轮有明确边界的实用性诊断。是否值得进一步增加，应同时看能否新增安全纠错、成本是否可接受、约束趋势是否改善。逐次试探位置并非已接受迭代，因此不能仅凭末次违规较大证明无解或全程停滞。原半径、范数余量、精度和安全门槛保持，不与计算预算一起放宽。','',
        '若希望获得所有成功收敛成本，前提是这些问题在当前方法下能够成功收敛；自然失败意味着该成功成本在本次运行中不存在。更高资源保护仅增加搜索机会，不能保证成功。全部18已覆盖与全部18收敛分开报告。','',
        '本分析只读已有封存数据，无新参数点、研究前向/J或求解。固定7680状态证据不推及未见状态与闭环收益；原训练/窗口、G8、四项收益、8C-5/V3保持关闭。',''])
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    write_at(OUT,'decision.json',dict(status='READ_ONLY_CONVERGENCE_COST_INTERPRETATION_CLOSED',reviewed_cells=18,
        successful_convergence_cells=len(successes),natural_failure_cells=len(failures),censored_cells=len(censored),
        correction=decision['finite_correction_cells'],new_solver_calls=0,automatic_budget_increase=False))
    verify(e['bindings'],e['external']);seal(OUT,e);f=read(OUT/'delivery_manifest.json');verify(f['bindings'],f['external'])
    print(dict(status='READ_ONLY_CONVERGENCE_COST_INTERPRETATION_CLOSED',metrics=metrics),flush=True)


if __name__=='__main__':main()

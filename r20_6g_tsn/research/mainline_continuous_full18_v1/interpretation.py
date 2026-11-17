"""Read-only finite-coverage and stage-cost analysis; no repeat optimization."""
from time import monotonic
from .common import *
COST=BASE/'artifacts/mainline_continuous_full18_interpretation_v1'

def main():
    if COST.exists():raise FileExistsError('one read-only full18 interpretation')
    begin=monotonic();p=OUT/'delivery_manifest.json';m=read(p);verify(m['bindings'],m['external'])
    e=dict(bindings={**m['bindings'],p.relative_to(ROOT).as_posix():sha(p)},external=m['external'],new_solver_calls=0,new_forwards=0,new_autograd_calls=0)
    write_at(COST,'entry.json',e);decision=read(OUT/'decision.json');review=read(OUT/'review.json');rows=[]
    for cell in CELLS:
        f=OUT/'cells'/f'{cell}.json';supervised=read(OUT/'supervision'/f'{cell}.json')
        if not f.exists():rows.append(dict(cell=cell,completed=False,supervision=supervised));continue
        r=read(f);stages=[];radii=[]
        for role in r['path_attempted']:
            leaf=OUT/'origins'/cell/role;solver=read(leaf/'solver/solver.json');stages+=solver['stages']
            record=read(leaf/'record.json');radii.append(record['finite']['norm_safe'])
        c=r['counts'];cf=r['cumulative']
        rows.append(dict(cell=cell,completed=True,success=r['finite_step_shadow_correction_verified'],adopted=len(r['path_adopted']),
            iterations=c['continuous_iterations'],parameters=c['parameter_evaluations'],full_J=c['jacobian_evaluations'],
            scalar_calls=c['restoration_objective_calls']+c['continuous_target_objective_calls'],
            restoration_iterations=sum(s['iterations'] for s in stages if s['stage']=='restoration'),
            target_iterations=sum(s['iterations'] for s in stages if s['stage']=='target_progress'),
            stop=r['path_stop'],corrected_original=cf['counts']['corrected'] if cf else 0,
            initial_errors=read(OUT/'targets'/f'{cell}.json')['entry_errors'],
            remaining_errors=(cf['entry_errors']-cf['counts']['corrected']) if cf else None,
            cumulative_original_single_norm_pass=cf['norm_safe'] if cf else None,
            work_seconds=r['seconds'],supervision=supervised,validation=r['validation_counts'],counts=c))
    done=[r for r in rows if r['completed']]
    totals={k:sum(r[k] for r in done) for k in ['adopted','iterations','parameters','full_J','scalar_calls','restoration_iterations','target_iterations','corrected_original','work_seconds']}
    numerical_counts={k:sum(r['counts'][k] for r in done) for k in done[0]['counts']} if done else {}
    write_at(COST,'analysis.json',dict(decision=decision,rows=rows,totals=totals,actual_scientific_counts=numerical_counts,
        independent_review_seconds=review['seconds'],independent_forward_counts=review['actual_forward_counts'],
        independent_autograd_calls=review['new_independent_autograd_calls'],
        independent_selection_action_rows=review['selection_review']['autodiff_action_rows'],
        state_comparisons=7680*(len(review['checks'])+len(review['cumulative_checks']))))
    lines=['# 全18有限步连续纠错结果与成本解释','',
        f"**本轮完整尝试{len(read(OUT/'execution.json')['attempted'])}/18，完成{len(done)}/18，有限步累计安全纠错{decision['finite_step_shadow_corrections']}/18。** 全18有限步通过判定为{decision['full18_finite_step_validation_passed']}，不改判原单步实验。",'',
        '|边界|获准步数|原错误纠正|迭代：恢复/目标|参数/完整J|停止原因|','|---|---:|---:|---|---|---|']
    for r in rows:
        if r['completed']:lines.append(f"|{r['cell']}|{r['adopted']}|{r['corrected_original']}/{r['initial_errors']}|{r['iterations']}：{r['restoration_iterations']}/{r['target_iterations']}|{r['parameters']}/{r['full_J']}|{r['stop'] or '达到固定目标'}|")
        else:lines.append(f"|{r['cell']}|—|—|—|—|{r['supervision']['stop_reason']}|")
    lines+=['',f"本轮主研究共{totals['iterations']}迭代、{totals['parameters']}参数评价、{totals['full_J']}完整J评价；工作阶段共{totals['work_seconds']:.3f}秒，执行至决定{decision['seconds']:.3f}秒。独立复核{review['seconds']:.3f}秒。所有成本来自本轮观测，不与旧三点成本直接换算为全算法提速倍数。",'',
        '**评价含义：** 链成功说明在当前固定批次及7680教师状态下，存在逐步重新计算Adam与比较基准、每步满足严格保护条件的有限安全参数路径，最终至少纠正1处原错误。它不证明全部错误清除、步数最短、全局可行性、其他检查点或实际训练窗口可靠。若有未通过点，停止原因与不安全指标应分别分析，预算停止不证明无解。','',
        '**预算判断：** 200/1000/1000为前瞻冻结的诊断上限；观测到的成本只能校准本方法在本18点的消耗，不能事后用通过样本最大值宣布部署上限充分。恢复与目标优化成本分别保留，失败点不重启预算。原累计总范数仍作为原单步证书项报告；累计规则允许多步总位移超原单步上限，同时要求每步原当前精确范数和完整安全门槛。','',
        '全部候选、累计末点与初始目标扫描另行独立复核。无真实训练、提交、模型保存、新教师查询或环境推进；原G8和训练窗口权限保持关闭。','']
    (COST/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    write_at(COST,'decision.json',dict(status='FULL18_FINITE_STEP_COST_INTERPRETATION_CLOSED',coverage=len(rows),
        finite_step_shadow_corrections=decision['finite_step_shadow_corrections'],full18_finite_step_validation_passed=decision['full18_finite_step_validation_passed'],
        training_permission=False,new_solver_calls=0,new_forwards=0,seconds=monotonic()-begin))
    verify(e['bindings'],e['external']);seal(COST,e);print(read(COST/'decision.json'),flush=True)

if __name__=='__main__':main()

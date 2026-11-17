"""Close repaired coverage with honest interrupted and qualifying costs."""
from pathlib import Path
from time import monotonic
import json
from .mainline_continuous_full18_v1_1.common import ROOT,BASE,OLD,CERT,OUT,CONTROL,CELLS,RECOVERED,read,sha,verify,write_at,seal
CLOSE=BASE/'artifacts/mainline_continuous_full18_close_v1_1'

def profile(root,cell):
    p=root/'telemetry'/f'{cell}.jsonl';entered={};done=[]
    if p.exists():
        for line in p.read_text(encoding='utf-8').splitlines():
            a=json.loads(line)
            if a.get('stage')!='slsqp_backend':continue
            if a['kind']=='enter':entered[a['id']]=a
            elif a['kind']=='exit':
                b=entered.pop(a['id']);done.append(dict(seconds=a['seconds'],phase=b['details']['restoration_stage'],
                    major_before=b['details']['major_iteration_before'],major_after=a['after']['major_iteration_after']))
    sup=read(root/'supervision'/f'{cell}.json')
    return dict(completed_calls=len(done),completed_seconds=sum(a['seconds'] for a in done),
        stage_completed_seconds={s:sum(a['seconds'] for a in done if a['phase']==s) for s in ['restoration','target_progress']},
        longest_completed_calls=sorted(done,key=lambda a:a['seconds'],reverse=True)[:5],
        unmatched_calls=[dict(phase=a['details']['restoration_stage'],major_before=a['details']['major_iteration_before'],
            seconds_lower_bound=max(0.,sup['stop_observed_at']-a['since'])) for a in entered.values()],
        largest_logged_major_index=max([a['major_after'] for a in done]+[a['details']['major_iteration_before'] for a in entered.values()]+[0]))

def main():
    if CLOSE.exists():raise FileExistsError('one repaired coverage closure')
    begin=monotonic();m=read(OUT/'delivery_manifest.json')
    old_control=BASE/'artifacts/mainline_continuous_full18_control_v1'
    extra=[OUT/'delivery_manifest.json',Path(__file__),CONTROL/'launcher.json',CONTROL/'pipeline_complete.json',
        old_control/'launcher.json',old_control/'pipeline_failure.json',old_control/'intentional_early_terminal_stop_v1.json',
        *sorted(old_control.glob('native_cpu*.json'))]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in extra}},external=m['external'],
        new_solver_calls=0,new_forwards=0,new_autograd_calls=0,training_permission=False)
    verify(e['bindings'],e['external']);write_at(CLOSE,'entry.json',e)
    d=read(OUT/'decision.json');review=read(OUT/'review.json');assert review['passed'];rows=[]
    for cell in CELLS:
        f=OUT/'cells'/f'{cell}.json';sup=read(OUT/'supervision'/f'{cell}.json')
        if not f.exists():rows.append(dict(cell=cell,completed=False,supervision=sup));continue
        r=read(f);stages=[]
        for role in r['path_attempted']:stages+=read(OUT/'origins'/cell/role/'solver/solver.json')['stages']
        c=r['counts'];cf=r['cumulative']
        rows.append(dict(cell=cell,completed=True,recovered=cell in RECOVERED,success=r['finite_step_shadow_correction_verified'],
            adopted_steps=len(r['path_adopted']),qualifying_iterations=c['continuous_iterations'],
            restoration_iterations=sum(a['iterations'] for a in stages if a['stage']=='restoration'),
            target_iterations=sum(a['iterations'] for a in stages if a['stage']=='target_progress'),
            parameter_evaluations=c['parameter_evaluations'],full_J_evaluations=c['jacobian_evaluations'],
            scalar_calls=c['restoration_objective_calls']+c['continuous_target_objective_calls'],
            early_returns=c['early_terminal_returns'],recovered_early_terminal=cell in RECOVERED,
            corrected_original=cf['counts']['corrected'] if cf else 0,
            original_errors=cf['entry_errors'] if cf else read(OUT/'targets'/f'{cell}.json')['entry_errors'],
            cumulative_original_single_norm_pass=cf['norm_safe'] if cf else None,stop=r['path_stop'],
            worker_seconds=r['seconds'],supervised_seconds=sup['seconds'],scientific_counts=c,
            current_candidate_certificates=len(r['path_attempted']),
            inherited_uninstrumented_fields={k:c[k] for k in ['diagnostic_policy_positions','final_parameter_proposals','candidate_vector_archives']},
            native_profile=profile(OUT,cell) if cell not in RECOVERED else None))
    old_rows=[dict(cell=cell,supervision=read(OLD/'supervision'/f'{cell}.json'),native_profile=profile(OLD,cell)) for cell in RECOVERED]
    done=[r for r in rows if r['completed']]
    totals={k:sum(r[k] for r in done) for k in ['adopted_steps','qualifying_iterations','restoration_iterations','target_iterations',
        'parameter_evaluations','full_J_evaluations','scalar_calls','early_returns','corrected_original']}
    archive_records=sum(r['current_candidate_certificates'] for r in done)
    certify=read(CERT/'analysis.json');probe=read(BASE/'artifacts/mainline_continuous_zero_gap_probe_v1/analysis.json')
    newly_reviewed=[a for a in review['checks'] if not a.get('independent_review_reused_identical_inputs')]
    new_cumulative=[a for a in review['cumulative_checks'] if not a.get('reused_identical_single_step_comparison')]
    comparisons=7680*(len(newly_reviewed)+len(new_cumulative))+certify['independent_state_comparisons']
    old_seconds=sum(r['supervision']['seconds'] for r in old_rows)
    validation_keys=['legacy_packet_calls','fast_packet_calls','fast_packet_bytes']
    validations={k:sum(read(OUT/'cells'/f"{r['cell']}.json")['validation_counts'][k] for r in done) for k in validation_keys}
    write_at(CLOSE,'analysis.json',dict(decision=d,rows=rows,totals=totals,old_interrupted_rows=old_rows,
        old_attempt_supervised_seconds=old_seconds,current_execution_to_decision_seconds=d['seconds'],
        fixed_position_probe_counts=probe['counts'],existing_endpoint_certification_counts=certify,
        independent_review=review,independent_state_comparisons=comparisons,current_packet_validation_counts=validations,
        candidate_archive_records=archive_records,recovered_materialized_archive_records=len(RECOVERED),
        source_certification_cost_in_recovered_counts_not_to_add_twice=True,
        old_attempt_cost_includes_qualifying_prefixes_not_to_add_twice=True))
    lines=['# 全18连续安全纠错停止判断修复与覆盖交付','',
        f"**本轮修复覆盖已完成{len(done)}/18，有限步累计安全纠错{d['finite_step_shadow_corrections']}/18。** 全18修复诊断判定：{d['full18_finite_step_validation_passed']}。前三点复用同次实验已执行恢复前缀，其余15点首次运行；属于适配后的功能诊断，不冒充未适配的前瞻确认。",'',
        '**关键修复：** 恢复候选已有完整结构、精确范数及原终点余量时，立即进入原实际完整认证。B4种子19的恢复候选间隔1.030356896×10⁻⁶，约为要求的51倍，与旧合格参数逐位一致；梯度切向分量约0.464526，反驳单纯径向驻点解释。原接口仍优化辅助目标，导致不必要的长原生调用。新规则不扩大范数、不略过风险或损失、不改原教师目标或终点余量。','',
        '|边界|获准步数|原错误纠正|资格迭代：恢复/目标|参数/完整J|停止原因|','|---|---:|---:|---|---|---|']
    for r in rows:
        if r['completed']:lines.append(f"|{r['cell']}|{r['adopted_steps']}|{r['corrected_original']}/{r['original_errors']}|{r['qualifying_iterations']}：{r['restoration_iterations']}/{r['target_iterations']}|{r['parameter_evaluations']}/{r['full_J_evaluations']}|{r['stop'] or '达到固定目标'}|")
        else:lines.append(f"|{r['cell']}|—|—|—|—|{r['supervision']['stop_reason']}|")
    lines+=['',
        f"全部资格路径共{totals['qualifying_iterations']}迭代、{totals['parameter_evaluations']}参数评价、{totals['full_J_evaluations']}完整J评价；恢复/目标阶段迭代{totals['restoration_iterations']}/{totals['target_iterations']}。前三点前缀19、13、66次不重跑求解；后15点提前返回{totals['early_returns']}次。每链共享200/1000/1000及1000标量调用、最多16步，停止后仍继续其他点。观测成本不是最短成本，也不证明部署预算充分。",'',
        f"**全部已消费成本保留：** 旧v1前三点监督共{old_seconds:.3f}秒，其中第三点{old_rows[2]['supervision']['seconds']:.3f}秒后因已认证终点而主动停止，不是预算超时或安全拒绝。旧成本包含被复用的前缀，不能再把前缀完整加一遍。修复版执行至决定{d['seconds']:.3f}秒；前三点新worker仅恢复记录，原认证与复核消耗单列，不能用其短归档时间假装三个点低成本新收敛。",'',
        f"独立复核实际状态比较合计{comparisons}条。前三点源认证覆盖23040条，新归档逐位检查同一证书输入并复用审定，不冒充第二套新认证；单步与累计相同的比较明确复用。其余候选和累计末点全量新复核，政策2305列、B4价值1441列及NumPy Adam另核对；初始目标扫描动作行{review['selection_review']['autodiff_action_rows']}由独立自动微分检查。新增前向、普通autograd和目标扫描动作行分别记录。",'',
        '**计数解释：** 当前候选归档数量按实际文件与证书计。旧diagnostic_policy_positions、final_parameter_proposals、candidate_vector_archives字段在公共接口未更新，默认0不代表没有位置或候选。参数评价不是全历史新物理位置计数。被主动停止的未返回步骤continuous_iterations未累加，不代表没有外层迭代；原生日志最大索引、已返回长调用及未返回调用时间下界均保留，不凭包装层计时断言具体内部子程序原因。','',
        '**结果边界：** 合格链证明在这些固定批次和7680教师状态下，有逐步更新当前Adam及比较基准、每步满足严格安全保护的有限参数路径，最终至少纠正1处原错误。它不证明全部错误清除、全局最优、泛化或实际推进批次/环境的训练窗口可靠。累计总位移的原单步范数结果仍单列；原单步接受标准、原六点3/6与G8不因本轮改判。没有训练、发布、模型保存、新教师查询或环境推进。','',
        '**下一步：** 在真实批次更新前，先设计多批次影子窗口，验证批次/oldlogp更新、当前证书、矩状态及事务采用的相邻绑定；包含无原错误的保护分支。固定批次完整覆盖不能自动替代这种窗口证据。','']
    (CLOSE/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    write_at(CLOSE,'decision.json',dict(status='FULL18_CONTINUOUS_REPAIR_COVERAGE_CLOSED',coverage=len(done),
        finite_step_shadow_corrections=d['finite_step_shadow_corrections'],full18_finite_step_validation_passed=d['full18_finite_step_validation_passed'],
        adapted_diagnostic=True,recovered_common_prefixes=RECOVERED,remaining15_first_execution=True,
        original_single_step_acceptance_changed=False,training_permission=False,new_closure_solver_calls=0,new_closure_forwards=0,
        seconds=monotonic()-begin))
    verify(e['bindings'],e['external']);seal(CLOSE,e);print(read(CLOSE/'decision.json'),flush=True)

if __name__=='__main__':main()

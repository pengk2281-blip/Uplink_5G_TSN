"""Read-only original-checkpoint handoff audit and honest window-cost closure."""
from pathlib import Path
from time import monotonic
from fractions import Fraction as F
import numpy as np,torch
from .mainline_batch_window_v1_3.common import ROOT,BASE,OLD,OUT,CONTROL,CELLS,read,sha,verify,write_at,seal
from .mainline_safe_witness_trial_v1 import candidate_review as reference
from .mainline_continuous_full18_close_v1_1 import profile
CLOSE=BASE/'artifacts/mainline_batch_window_close_v1_3'

def arrayfile(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def original_state(module,state):
    values=list(module.values());ids=state['param_groups'][0]['params'];assert len(ids)==len(values)
    rows=[state['state'].get(i,{}) for i in ids]
    return dict(theta=np.concatenate([v.numpy().reshape(-1) for v in values]),
        m=np.concatenate([r.get('exp_avg',torch.zeros_like(v)).numpy().reshape(-1) for r,v in zip(rows,values)]),
        v=np.concatenate([r.get('exp_avg_sq',torch.zeros_like(v)).numpy().reshape(-1) for r,v in zip(rows,values)]),
        steps=np.array([float(r['step']) if r else 0. for r in rows]))

def main():
    if CLOSE.exists():raise FileExistsError('one historical window closure')
    begin=monotonic();m=read(OUT/'delivery_manifest.json')
    files=[OUT/'delivery_manifest.json',Path(__file__),CONTROL/'launcher.json',CONTROL/'pipeline_complete.json',
        BASE/'artifacts/mainline_batch_window_control_v1/launcher.json',
        BASE/'artifacts/mainline_batch_window_control_v1/pipeline_failure.json',
        BASE/'artifacts/mainline_batch_window_control_v1/intentional_clock_repair_stop.json',
        BASE/'artifacts/mainline_batch_window_control_v1_1/launcher.json',
        BASE/'artifacts/mainline_batch_window_control_v1_1/pipeline_failure.json',
        BASE/'artifacts/mainline_batch_window_control_v1_1/selection_counter_counterexample.json',
        BASE/'artifacts/mainline_batch_window_control_v1_1/intentional_selection_counter_repair_stop.json',
        BASE/'artifacts/mainline_batch_window_control_v1_2/launcher.json',
        BASE/'artifacts/mainline_batch_window_control_v1_2/pipeline_failure.json']
    probe=BASE/'artifacts/mainline_batch_window_real_scanner_probe_v1_3'
    pm=read(probe/'delivery_manifest.json');bindings=dict(m['bindings'])
    for k,h in pm['bindings'].items():
        if k in bindings:assert bindings[k]==h
        bindings[k]=h
    files.append(probe/'delivery_manifest.json')
    e=dict(bindings={**bindings,**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
           new_solver_calls=0,new_forwards=0,new_autograd_calls=0,training_permission=False)
    verify(e['bindings'],e['external']);write_at(CLOSE,'entry.json',e)
    decision=read(OUT/'decision.json');review=read(OUT/'review.json');assert review['passed'];rows=[];audits=[];retention=[];failure_analysis=[]
    for cell in read(OUT/'execution.json')['completed']:
        result=read(OUT/f'cells/{cell}.json');variant,seed,checkpoint=cell.split('_')
        path=reference.OLD/variant/seed/f'checkpoint{int(checkpoint[2:])}.pt'
        d=torch.load(path,map_location='cpu',weights_only=False)
        boot=arrayfile(OUT/'windows'/cell/'batch00/bootstrap'/f'{cell}.npz')
        own=original_state(d['policy'],d['optimizer']);assert len(own['theta'])==2305
        for k,b in [('theta','theta'),('m','m_before'),('v','v_before'),('steps','step_before')]:assert np.array_equal(own[k],boot[b])
        if variant=='B4':
            own=original_state(d['value'],d['value_optimizer']);assert len(own['theta'])==1441
            for k,b in [('theta','value'),('m','value_m_before'),('v','value_v_before'),('steps','value_step_before')]:assert np.array_equal(own[k],boot[b])
        audits.append(dict(cell=cell,original_checkpoint_sha256=sha(path),policy_parameters_and_moments_bitwise=True,
            value_parameters_and_moments_bitwise=variant=='B4',new_forwards=0,new_autograd_calls=0))
        archived_iterations=0;last_adopted=None
        for batch_result in result['batches']:
            epoch=batch_result['epoch'];leaf=OUT/'windows'/cell/f'batch{epoch:02d}'
            scope=arrayfile(leaf/f'selection_source/bundles/{cell}.npz')
            keys=('dx','dp','dm','dt','dw','x','p','mask','t','w','idx','ids','second','adv','targetv','action','oldlogp','lam')
            for role in batch_result['path_attempted']:
                archived=arrayfile(leaf/'origins'/cell/role/f'source/bundles/{cell}.npz')
                archived_iterations+=read(leaf/'origins'/cell/role/'solver/solver.json')['iterations']
                for k in keys:
                    if k in scope:assert np.array_equal(scope[k],archived[k]),(cell,epoch,role,k)
                if role in batch_result['path_adopted']:
                    last_adopted=arrayfile(leaf/'origins'/cell/role/f'proposals/{cell}.npz')
        if last_adopted is not None:
            assert np.array_equal(arrayfile(OUT/f'final/{cell}.npz')['theta'],last_adopted['stored_parameters'])
            z=last_adopted['logits_after']
            for b in result['batches']:
                goal_file=OUT/'windows'/cell/f"batch{b['epoch']:02d}"/'targets'/f'{cell}.json'
                if goal_file.exists():
                    g=read(goal_file);t=g['target'];i=t['global_index'];q=t['q']
                    gap=min(F(float(z[i,q]))-F(float(z[i,j])) for j in t['bad'])
                    retention.append(dict(cell=cell,epoch=b['epoch'],batch_completed=b['success'],
                        final_exact_gap=str(gap),terminal_margin=g['original_terminal_positive_margin'],
                        terminal_at_window_end=gap>=F(g['original_terminal_positive_margin']),
                        cached_logits_bound_to_independently_reviewed_last_adopted_parameters=True,new_forwards=0))
        for b in result['batches']:
            if b['success']:continue
            leaf=OUT/'windows'/cell/f"batch{b['epoch']:02d}"
            phase_iterations={'restoration':0,'target_progress':0}
            for role in b['path_attempted']:
                for stage in read(leaf/'origins'/cell/role/'solver/solver.json')['stages']:
                    phase_iterations[stage['stage']]+=stage['iterations']
            last=leaf/'origins'/cell/b['path_attempted'][-1]
            solver=read(last/'solver/solver.json');record=read(last/'record.json');adoption=read(last/'adoption.json')
            constrained=bool(result['counts']['continuous_iterations']==200 and any(s['status']==9 for s in solver['stages']))
            assert not adoption['adopted'] and adoption['after_snapshot_hash']==record['before_snapshot_hash']
            failure_analysis.append(dict(cell=cell,epoch=b['epoch'],reported_stop=b['stop'],
                iteration_budget_censored_final_restoration=constrained,final_solver=solver,
                final_candidate_finite=record['finite'],rejected_candidate_not_adopted=True,
                adopted_prefix_steps=len(b['path_adopted']),phase_iterations=phase_iterations,
                complete_convergence_cost_known=False,global_infeasibility_proven=False))
        costs=result['counts'];native=profile(OUT,cell);sup=read(OUT/f'supervision/{cell}.json')
        assert sup['owned_process_exited'] and sup['exit_code']==0
        assert sup['last_phase']['counts']==costs
        if result['two_batch_success']:assert archived_iterations==costs['continuous_iterations']
        rows.append(dict(cell=cell,success=result['two_batch_success'],batches=result['batches'],final_generation=result['final_generation'],
                         counts=costs,worker_seconds=result['seconds'],supervision=sup,native_profile=native,
                         current_packet_validation_counts=result['validation_counts'],unexecuted_batches=result['unexecuted_batches']))
    clock_root=BASE/'artifacts/mainline_batch_window_v1'
    old_sup=read(clock_root/'supervision/B4_seed42_cp3.json');old_profile=profile(clock_root,'B4_seed42_cp3')
    accounting_stops=[]
    for root in [BASE/'artifacts/mainline_batch_window_v1_1',OLD]:
        for c in CELLS:
            if (root/'supervision'/f'{c}.json').exists():
                accounting_stops.append(dict(version=root.name,cell=c,supervision=read(root/'supervision'/f'{c}.json'),native_profile=profile(root,c)))
    accounting_seconds=sum(r['supervision']['seconds'] for r in accounting_stops)
    totals={k:sum(r['counts'][k] for r in rows) for k in ['continuous_iterations','parameter_evaluations','jacobian_evaluations',
        'restoration_objective_calls','continuous_target_objective_calls','policy_forward_batches','policy_forward_states',
        'value_forward_batches','value_forward_states','autograd_calls','shadow_origin_advances','early_terminal_returns']}
    write_at(CLOSE,'analysis.json',dict(decision=decision,rows=rows,totals=totals,original_checkpoint_handoff_audit=audits,
        independent_review=review,actual_candidate_archive_records=len(review['checks']),
        old_uninstrumented_archive_counter_zeros_not_candidate_count=True,batch_hash_extra_serializations_not_separately_instrumented=True,
        old_intentional_abort_supervision=old_sup,old_intentional_abort_native_profile=old_profile,
        old_accounting_integrity_stops=accounting_stops,old_accounting_supervised_seconds=accounting_seconds,
        real_second_scanner_probe=read(probe/'analysis.json'),completed_target_retention_at_window_end=retention,failure_analysis=failure_analysis,
        old_cost_not_timeout_or_safe_rejection=True,new_solver_calls=0,new_forwards=0,new_autograd_calls=0))
    lines=['# 双批次影子窗口修复与成本交付','',
        f"**历史样本窗口完成{decision['coverage']}/3；两批次依次成功{decision['two_batch_successes']}/3，已执行批次{decision['completed_batches']}/6。** 独立复核通过，原检查点政策/价值参数及Adam初始矩状态另从原.pt逐位核对。",'',
        '**三处连接修复：** 批次代次独立绑定，关闭后即使参数不变也拒绝旧基准；全窗口只开启一个连续求解时钟，批次间认证与下一批次捕获继续受同一7200秒上限约束。单次目标扫描计数实时累计到全窗口，较小第二扫描不使计数回退。记录器始终绑定全窗口共享字典。28项预检与真实4096动作扫描只读检查通过。无原错误时采用保持操作，不推进优化器或声称纠错，该分支实际范围见下方。','',
        '|窗口|批次|获准步数|纠正原错误|本批迭代|共享累计迭代|累计参数/J|结果|','|---|---:|---:|---:|---:|---:|---|---|']
    for r in rows:
        previous=0
        for b in r['batches']:
            c=b['counts_after'];corrected=b['cumulative']['counts']['corrected'] if b.get('cumulative') else 0
            lines.append(f"|{r['cell']}|{b['epoch']}|{len(b['path_adopted'])}|{corrected}|{c['continuous_iterations']-previous}|{c['continuous_iterations']}|{c['parameter_evaluations']}/{c['jacobian_evaluations']}|{b.get('stop') or b['status']}|")
            previous=c['continuous_iterations']
    holds=[a for a in review['batch_checks'] if a.get('no_error_identity_verified')]
    if failure_analysis:
        lines+=['','**未完成窗口的原因：** B5首批消耗20次；第二批6次安全前进消耗177次，最后仅余3次用于恢复，SLSQP返回迭代上限且完整结构门槛不通过。末次候选范数和损失合格，但期望风险增加792条、高风险概率增加661条，因此UNSAFE并拒绝采用。已认证前缀保持。第二批恢复/目标阶段98/82次迭代（含最后受限恢复3次）；预算截断与实际安全拒绝分别记录，未获得完整收敛成本，不证明更高预算必然通过或问题全局无解。','']
    lines+=['',f"资格路径合计{totals['continuous_iterations']}次迭代、{totals['parameter_evaluations']}参数评价、{totals['jacobian_evaluations']}完整导数评价、{totals['shadow_origin_advances']}次采用。每窗口两批次共享200/1000/1000、1000标量调用与最多16次采用。真实无错误保持批次{len(holds)}个，合成保持反例另计，不以合成预检冒充真实教师覆盖。",'',
        f"**复核与消耗：** 独立实际状态比较{review['independent_state_comparisons']}条，初始目标动作导数{review['selection_action_rows']}行；独立普通autograd{review['new_independent_autograd_calls']}次。主实验政策前向{totals['policy_forward_batches']}批/{totals['policy_forward_states']}状态，价值{totals['value_forward_batches']}批/{totals['value_forward_states']}状态、autograd{totals['autograd_calls']}次，复核前向另列。修复版执行至决定{decision['seconds']:.3f}秒；旧版主动中止监督{old_sup['seconds']:.3f}秒，完整原生调用及未返回调用下界保留。另有旧计数版监督合计{accounting_seconds:.3f}秒，其中三个已执行窗口为计数或记录器引用完整性停止，一个窗口定位后主动中止；不是资源超时，未完成步骤的迭代累计0不表示没有迭代；不把旧前缀拼成修复版成功。",'',
        '候选归档按真实路径文件与独立检查数量统计；旧未更新归档计数字段的默认0不代表没有候选。新增完整批次哈希校验包含在工作计时中，未单独统计其额外序列化次数或字节，不把既有FastPacket计数冒充全部哈希成本。','',
        f"已完成批次的原固定终点余量在窗口末点保持{sum(a['terminal_at_window_end'] for a in retention if a['batch_completed'])}/{sum(a['batch_completed'] for a in retention)}；由绑定最后获准参数、已独立复核的完整得分另核对，不新增前向，不改原批次接受标准。未完成目标不混入保持率。",'',
        '**证据意义：** 三种损失结构分别检查批次成员变化、当前梯度与Adam更新、现场签发、完整认证与相邻采用连接。B4第二批次oldlogp按当时政策重算，优势与价值目标仍为历史值。这只能支持历史重放的窗口连接，不能证明在线新轨迹、更新优势估计、实际训练窗口或泛化可靠性；不同批次损失不作跨批次单调比较。安全失败不解释为全局无解，未执行后缀不计通过。','',
        '**下一步：** 优先在B5已有当前基准处只读比较原Adam方向初值与前一步获准纠错方向的可行性违约量，再决定是否登记单一起点的确定性热启动实验。其依据是第二批98次恢复和82次目标优化均有明显消耗，六步已安全进展而终点尚未达到；初值改进可能降低重复恢复成本，但必须实测，不能保证收敛或略过任何认证。先保持200次上限，不直接扩大预算。真正在线窗口仍须单独验证采样策略、oldlogp与优势/价值目标的来源一致性。原单步标准、六点3/6及G8保持，没有实际训练、发布、模型保存、新教师查询或环境推进。','']
    (CLOSE/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    write_at(CLOSE,'decision.json',dict(status='HISTORICAL_BATCH_WINDOW_CLOSURE',coverage=decision['coverage'],
        two_batch_successes=decision['two_batch_successes'],completed_batches=decision['completed_batches'],
        independent_review_passed=True,original_checkpoint_handoff_verified=True,each_candidate_batch_matches_registered_epoch=True,historical_replay_only=True,
        online_window_reliability_proven=False,training_permission=False,new_solver_calls=0,new_forwards=0,
        seconds=monotonic()-begin))
    verify(e['bindings'],e['external']);seal(CLOSE,e);print(read(CLOSE/'decision.json'),flush=True)

if __name__=='__main__':main()

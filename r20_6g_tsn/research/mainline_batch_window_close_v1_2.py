"""Read-only original-checkpoint handoff audit and honest window-cost closure."""
from pathlib import Path
from time import monotonic
import numpy as np,torch
from .mainline_batch_window_v1_2.common import ROOT,BASE,OLD,OUT,CONTROL,CELLS,read,sha,verify,write_at,seal
from .mainline_safe_witness_trial_v1 import candidate_review as reference
from .mainline_continuous_full18_close_v1_1 import profile
CLOSE=BASE/'artifacts/mainline_batch_window_close_v1_2'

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
        BASE/'artifacts/mainline_batch_window_control_v1_1/intentional_selection_counter_repair_stop.json']
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
           new_solver_calls=0,new_forwards=0,new_autograd_calls=0,training_permission=False)
    verify(e['bindings'],e['external']);write_at(CLOSE,'entry.json',e)
    decision=read(OUT/'decision.json');review=read(OUT/'review.json');assert review['passed'];rows=[];audits=[]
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
        costs=result['counts'];native=profile(OUT,cell);sup=read(OUT/f'supervision/{cell}.json')
        assert sup['owned_process_exited'] and sup['exit_code']==0
        rows.append(dict(cell=cell,success=result['two_batch_success'],batches=result['batches'],final_generation=result['final_generation'],
                         counts=costs,worker_seconds=result['seconds'],supervision=sup,native_profile=native,
                         current_packet_validation_counts=result['validation_counts'],unexecuted_batches=result['unexecuted_batches']))
    clock_root=BASE/'artifacts/mainline_batch_window_v1'
    old_sup=read(clock_root/'supervision/B4_seed42_cp3.json');old_profile=profile(clock_root,'B4_seed42_cp3')
    accounting_stops=[dict(cell=c,supervision=read(OLD/'supervision'/f'{c}.json'),native_profile=profile(OLD,c)) for c in CELLS]
    accounting_seconds=sum(r['supervision']['seconds'] for r in accounting_stops)
    totals={k:sum(r['counts'][k] for r in rows) for k in ['continuous_iterations','parameter_evaluations','jacobian_evaluations',
        'restoration_objective_calls','continuous_target_objective_calls','policy_forward_batches','policy_forward_states',
        'value_forward_batches','value_forward_states','autograd_calls','shadow_origin_advances','early_terminal_returns']}
    write_at(CLOSE,'analysis.json',dict(decision=decision,rows=rows,totals=totals,original_checkpoint_handoff_audit=audits,
        independent_review=review,actual_candidate_archive_records=len(review['checks']),
        old_uninstrumented_archive_counter_zeros_not_candidate_count=True,batch_hash_extra_serializations_not_separately_instrumented=True,
        old_intentional_abort_supervision=old_sup,old_intentional_abort_native_profile=old_profile,
        old_accounting_integrity_stops=accounting_stops,old_accounting_supervised_seconds=accounting_seconds,
        old_cost_not_timeout_or_safe_rejection=True,new_solver_calls=0,new_forwards=0,new_autograd_calls=0))
    lines=['# 双批次影子窗口修复与成本交付','',
        f"**历史样本窗口完成{decision['coverage']}/3；两批次依次成功{decision['two_batch_successes']}/3，已执行批次{decision['completed_batches']}/6。** 独立复核通过，原检查点政策/价值参数及Adam初始矩状态另从原.pt逐位核对。",'',
        '**三处连接修复：** 批次代次独立绑定，关闭后即使参数不变也拒绝旧基准；全窗口只开启一个连续求解时钟，批次间认证与下一批次捕获继续受同一7200秒上限约束。单次目标扫描计数实时累计到全窗口，较小第二扫描不使计数回退。25项预检通过。无原错误时采用保持操作，不推进优化器或声称纠错，该分支实际范围见下方。','',
        '|窗口|批次|获准步数|纠正原错误|本批迭代|共享累计迭代|累计参数/J|结果|','|---|---:|---:|---:|---:|---:|---|---|']
    for r in rows:
        previous=0
        for b in r['batches']:
            c=b['counts_after'];corrected=b['cumulative']['counts']['corrected'] if b.get('cumulative') else 0
            lines.append(f"|{r['cell']}|{b['epoch']}|{len(b['path_adopted'])}|{corrected}|{c['continuous_iterations']-previous}|{c['continuous_iterations']}|{c['parameter_evaluations']}/{c['jacobian_evaluations']}|{b.get('stop') or b['status']}|")
            previous=c['continuous_iterations']
    holds=[a for a in review['batch_checks'] if a.get('no_error_identity_verified')]
    lines+=['',f"资格路径合计{totals['continuous_iterations']}次迭代、{totals['parameter_evaluations']}参数评价、{totals['jacobian_evaluations']}完整导数评价、{totals['shadow_origin_advances']}次采用。每窗口两批次共享200/1000/1000、1000标量调用与最多16次采用。真实无错误保持批次{len(holds)}个，合成保持反例另计，不以合成预检冒充真实教师覆盖。",'',
        f"**复核与消耗：** 独立实际状态比较{review['independent_state_comparisons']}条，初始目标动作导数{review['selection_action_rows']}行；独立普通autograd{review['new_independent_autograd_calls']}次。主实验政策前向{totals['policy_forward_batches']}批/{totals['policy_forward_states']}状态，价值{totals['value_forward_batches']}批/{totals['value_forward_states']}状态、autograd{totals['autograd_calls']}次，复核前向另列。修复版执行至决定{decision['seconds']:.3f}秒；旧版主动中止监督{old_sup['seconds']:.3f}秒，完整原生调用及未返回调用下界保留。另有旧计数版监督合计{accounting_seconds:.3f}秒，前两窗口为明确计数完整性停止，第三窗口定位后主动中止；不是资源超时，未完成步骤的迭代累计0不表示没有迭代；不把旧前缀拼成修复版成功。",'',
        '候选归档按真实路径文件与独立检查数量统计；旧未更新归档计数字段的默认0不代表没有候选。新增完整批次哈希校验包含在工作计时中，未单独统计其额外序列化次数或字节，不把既有FastPacket计数冒充全部哈希成本。','',
        '**证据意义：** 三种损失结构分别检查批次成员变化、当前梯度与Adam更新、现场签发、完整认证与相邻采用连接。B4第二批次oldlogp按当时政策重算，优势与价值目标仍为历史值。这只能支持历史重放的窗口连接，不能证明在线新轨迹、更新优势估计、实际训练窗口或泛化可靠性；不同批次损失不作跨批次单调比较。安全失败不解释为全局无解，未执行后缀不计通过。','',
        '**下一步依据实际结果安排：** 若两批次成功，再扩大历史窗口长度并保持每窗口共享预算，分析累计可行性与预算余量；若第二批次失败，先按完整证书与阶段消耗定位，避免直接提高预算或更换目标。真正在线窗口仍须单独验证采样策略、oldlogp与优势/价值目标的来源一致性。原单步标准、六点3/6及G8保持，没有实际训练、发布、模型保存、新教师查询或环境推进。','']
    (CLOSE/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    write_at(CLOSE,'decision.json',dict(status='HISTORICAL_BATCH_WINDOW_CLOSURE',coverage=decision['coverage'],
        two_batch_successes=decision['two_batch_successes'],completed_batches=decision['completed_batches'],
        independent_review_passed=True,original_checkpoint_handoff_verified=True,historical_replay_only=True,
        online_window_reliability_proven=False,training_permission=False,new_solver_calls=0,new_forwards=0,
        seconds=monotonic()-begin))
    verify(e['bindings'],e['external']);seal(CLOSE,e);print(read(CLOSE/'decision.json'),flush=True)

if __name__=='__main__':main()

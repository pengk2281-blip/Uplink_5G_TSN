"""Close seed evidence, B5 fresh window and explicit limitations without reruns."""
from pathlib import Path
from time import monotonic
from fractions import Fraction as F
import numpy as np,torch
from .mainline_batch_warm_seed_v1.common import ROOT,BASE,OUT as SOURCE,PROBE,PREP,CONTROL,read,sha,verify,write_at,save_at,seal
from .mainline_continuous_full18_v1_1.review import arrays
from .mainline_continuous_full18_v1_1.runtime import terminal
from .mainline_behavior_contract_review_20261008.common import load_metadata
from .mainline_safe_witness_trial_v1.method import interior_start

OUT=BASE/'artifacts/mainline_batch_warm_seed_close_v1'
CELL='B5_seed19_cp3'

def stage_totals(source,result):
    stages=[s for b in result['batches'] for role in b['path_attempted'] for s in read(source/'windows'/CELL/f"batch{b['epoch']:02d}/origins"/CELL/role/'solver/solver.json')['stages']]
    return {k:sum(s['iterations'] for s in stages if s['stage']==v) for k,v in [('restoration','restoration'),('target','target_progress')]}

def main():
    if OUT.exists():raise FileExistsError('one additive B5 warm closure')
    begin=monotonic();m=read(SOURCE/'delivery_manifest.json');verify(m['bindings'],m['external'])
    e=dict(bindings={**m['bindings'],SOURCE.joinpath('delivery_manifest.json').relative_to(ROOT).as_posix():sha(SOURCE/'delivery_manifest.json'),
                     Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))},external=m['external'])
    for p in [CONTROL/'pipeline_failure.json',CONTROL/'launcher.json']:e['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',e)
    try:
        row=read(SOURCE/f'cells/{CELL}.json');review=read(SOURCE/'review.json');seedreview=read(SOURCE/'seed_review.json')
        failed=read(CONTROL/'pipeline_failure.json')
        assert failed['stage']=='review' and failed['error']=="NameError(\"name 'np' is not defined\")"
        assert read(SOURCE/'review_supervision.json')['exit_code']==0 and read(SOURCE/'review_supervision.json')['stop_reason'] is None
        assert read(SOURCE/f'supervision/{CELL}.json')['exit_code']==0 and read(SOURCE/f'supervision/{CELL}.json')['stop_reason'] is None
        d=dict(passed=review['passed'] and seedreview['passed'],seconds=None,read_only_summary_recovery=True)
        oldsource=BASE/'artifacts/mainline_batch_window_v1_3';old=read(oldsource/f'cells/{CELL}.json');probe=read(PROBE/'analysis.json')
        assert d['passed'] and review['passed'] and seedreview['passed'] and probe['all_six_better_both_scales']
        for epoch in (0,1):
            x=arrays(SOURCE/'windows'/CELL/f'batch{epoch:02d}/origins'/CELL/'path01/proposals'/f'{CELL}.npz')
            y=arrays(oldsource/'windows'/CELL/f'batch{epoch:02d}/origins'/CELL/'path01/proposals'/f'{CELL}.npz')
            assert np.array_equal(x['stored_parameters'],y['stored_parameters'])
        newst=stage_totals(SOURCE,row);oldst=stage_totals(oldsource,old);assert sum(newst.values())==row['counts']['continuous_iterations']
        meta,_=load_metadata();last=None;step_rows=[]
        for b in row['batches']:
            for role in b['path_attempted']:
                p=SOURCE/'windows'/CELL/f"batch{b['epoch']:02d}/origins"/CELL/role
                record=read(p/'record.json');ad=read(p/'adoption.json');st=read(p/'solver/solver.json')
                plan=read(p/'solver/plan.json');basis=arrays(p/'solver/basis.npz');o=arrays(p/'origin.npz');s=read(p/'seed_selection.json')
                adam=o['Adam_delta']/float(torch.tensor(o['Adam_delta']).norm());guard=plan['interior_guard']['guard']
                if s['kind']=='CURRENT_ADAM':assert np.array_equal(basis['seed'],interior_start(adam,guard))
                else:
                    src=arrays(p/'seed_source.npz');assert s['guard']==guard and np.array_equal(src['current_Adam'],adam)
                    assert np.array_equal(basis['seed'],interior_start(src['direction'],guard))
                step_rows.append(dict(epoch=b['epoch'],role=role,status=record['status'],adopted=ad['adopted'],
                    iterations=st['iterations'],stages=st['stages'],shared_iterations=ad['shared_iteration_cost'],target_gap_after=ad['target_gap_after'],
                    seed=read(p/'seed_selection.json')['kind']))
                if ad['adopted']:last=arrays(p/f'proposals/{CELL}.npz')
        final=arrays(SOURCE/f'final/{CELL}.npz');assert np.array_equal(final['theta'],last['stored_parameters'])
        retention=[]
        for b in row['batches']:
            if not b['success']:continue
            goal=read(SOURCE/'windows'/CELL/f"batch{b['epoch']:02d}/targets"/f'{CELL}.json')
            t=goal['target'];z=last['logits_after'];gap=min(F(float(z[t['global_index'],t['q']]))-F(float(z[t['global_index'],j])) for j in t['bad'])
            retention.append(dict(epoch=b['epoch'],gap=str(gap),pass_original_terminal=terminal(z,t,goal['original_terminal_positive_margin'],meta)))
        failures=[];failtotal={}
        for v in ['v1_1','v1_2','v1_3','v1_4']:
            p=BASE/f'artifacts/mainline_batch_seed_probe_{v}/failure.json';r=read(p);failures.append(dict(version=v,error=r['error'],counts=r['counts']))
            for k,n in r['counts'].items():failtotal[k]=failtotal.get(k,0)+n
        # Import failure has no scientific stage entry or network computation.
        failures.insert(0,read(BASE/'artifacts/mainline_batch_seed_probe_control_v1/failure.json'))
        ratios=[r['seeds']['warm']['max_normalized_violation']/r['seeds']['cold']['max_normalized_violation'] for r in probe['rows']]
        cold_existing=arrays(BASE/'artifacts/mainline_batch_seed_probe_v1_4/path02/warm.npz')
        assert np.array_equal(cold_existing['theta'],arrays(PROBE/'path02/warm.npz')['theta'])
        # Finite-only difference metric, read from complete latest comparisons.
        maxdiff=max(s['active_vs_full_forward_max_difference'] for r in probe['rows'] for s in r['seeds'].values())
        comparison=dict(old_cold=dict(success=old['two_batch_success'],iterations=old['counts']['continuous_iterations'],stages=oldst,
            parameter_evaluations=old['counts']['parameter_evaluations'],jacobian_evaluations=old['counts']['jacobian_evaluations']),
            new_warm=dict(success=row['two_batch_success'],iterations=row['counts']['continuous_iterations'],stages=newst,
            parameter_evaluations=row['counts']['parameter_evaluations'],jacobian_evaluations=row['counts']['jacobian_evaluations']))
        a=dict(comparison=comparison,steps=step_rows,initialization_comparison_includes_inherited_seed_scale_recomputation=True,
            direction_only_causal_effect_isolated=False,final_completed_target_retention=retention,retained=sum(t['pass_original_terminal'] for t in retention),
            total_completed_targets=len(retention),seed_probe_seconds=probe['seconds'],seed_probe_counts=probe['counts'],
            seed_probe_review_counts=probe['independent_review_counts'],seed_warm_to_cold_violation_ratio_range=[min(ratios),max(ratios)],
            prior_diagnostic_failures=failures,prior_diagnostic_failed_primary_counts=failtotal,
            prior_failed_review_cost_reconstructed=dict(v1_3=dict(policy_forward_batches=5,policy_forward_states=10726,autograd=0),
                v1_4=dict(policy_forward_batches=12,policy_forward_states=21454,autograd=8),evidence_type='sealed source control flow and completed assertions, not direct persisted counters'),
            # v1.5's field counts six warm positions observed in that run, not
            # first-seen positions across the failed and repaired versions.
            position_accounting_erratum=dict(latest_probe_field_new_warm_policy_positions=6,latest_run_observed_warm_positions=6,
                latest_run_first_seen_warm_positions=5,total_unique_warm_positions_across_diagnostic_versions=6,
                first_warm_position_already_archived_by_failed_v1_4=True,diagnostic_policy_positions_counter_not_instrumented=True),
            legal_active_vs_full_forward_max_difference=maxdiff,
            preflight=read(PREP/'checks.json'),execution=read(SOURCE/f'supervision/{CELL}.json'),review_supervision=read(SOURCE/'review_supervision.json'),
            pipeline_seconds=None,pipeline_elapsed_not_successfully_persisted=True,post_review_reporting_failure=failed,
            unchanged_cold_prefix_reexecuted_and_bitwise_verified=True,report_recovery_new_forward_and_solver_calls=0,
            review_seconds=review['seconds'],independent_state_comparisons=review['independent_state_comparisons'],
            no_new_network_or_solve_in_closure=True,online_reliability_proven=False,global_minimum_convergence_cost_proven=False)
        write_at(OUT,'analysis.json',a)
        write_at(OUT,'decision.json',dict(passed=True,status='B5_WARM_SEED_EVIDENCE_AND_WINDOW_CLOSED',new_B5_two_batch_success=row['two_batch_success'],
            new_window_coverage=1,new_batch_coverage=len(row['batches']),independent_review_passed=True,
            original_single_step_six_pass_count_unchanged=3,G8_unchanged=True,training_permission=False,
            post_review_bookkeeping_failure_recovered_read_only=True,new_solver_calls_in_recovery=0,seconds=monotonic()-begin))
        cold=comparison['old_cold'];warm=comparison['new_warm'];c=row['counts']
        lines=['# B5同批次热启动修复与双批次验证','',
            f"**从原检查点重新运行B5历史双批次窗口：完成结果{row['two_batch_success']}；共享迭代{c['continuous_iterations']}/200。** 新的方向来源12项正反例预检通过，所有现场候选、相邻Adam矩状态、批次成员和累计证书重新独立复核。未重跑B4/B6，不声称新版三窗口整体通过。",'',
            '研究问题是重复使用Adam方向作为初值产生的恢复成本。六个已归档当前基准中，上一获准纠错方向均降低自有尺度和固定冷尺度最大违约；固定所有原安全条件，替换同批次后续求解初值。原行尺度规则保持并在新初值重算；因此验证的是初始化与其伴随尺度的整体效果，没有单独隔离方向的因果贡献。暖初值仍未直接可行，不跳过恢复或完整认证。','',
            '|B5同一双批次范围|旧冷启动|新暖启动|','|---|---:|---:|',
            f"|双批次完成|{cold['success']}|{warm['success']}|",f"|共享迭代|{cold['iterations']}|{warm['iterations']}|",
            f"|恢复/目标阶段|{oldst['restoration']}/{oldst['target']}|{newst['restoration']}/{newst['target']}|",
            f"|参数/完整导数评价|{cold['parameter_evaluations']}/{cold['jacobian_evaluations']}|{warm['parameter_evaluations']}/{warm['jacobian_evaluations']}|",'',
            f"六点最大归一化违约量暖/冷比为{100*min(ratios):.4f}%～{100*max(ratios):.4f}%；完整代理、signed风险及48次独立目标梯度检查通过。只读比较主计算12参数/12完整J、90政策前向批/159588状态及18次autograd；独立复核72批/128724状态、48次autograd，记录{probe['seconds']:.3f}秒。该结果支持选择初值，不单独证明求解提速。",'',
            '|新窗口批次|路径|初值|本步迭代|累计迭代|状态|采用|','|---|---|---|---:|---:|---|---|']
        for r in step_rows:lines.append(f"|{r['epoch']}|{r['role']}|{r['seed']}|{r['iterations']}|{r['shared_iterations']}|{r['status']}|{r['adopted']}|")
        lines+=['',f"独立状态比较{review['independent_state_comparisons']}条；暖方向来源逐项核对{len(seedreview['checks'])}步。窗口末点已完成目标保留{a['retained']}/{a['total_completed_targets']}。两批次首个冷步骤均重新求解，参数与旧归档逐位一致，未拼接旧前缀。主计算全部计数及复核前向另见analysis.json和原review.json。",'',
            f"工作进程监督{a['execution']['seconds']:.3f}秒，独立复核{review['seconds']:.3f}秒。管线在复核完成后的汇总处漏导入np而失败，整体执行至决定时间未成功持久化；不补成直接测量值。原失败输出封存，本闭合只读核对两段共同冷前缀、阶段成本和终点保留，无新网络、导数、求解或采用。恢复/目标阶段的成本区别说明方法影响，不把本次消耗当作最小必要成本或部署预算充分性。",'',
            '**失败与计算核算：** 首次入口导入失败，后续只读诊断分别触发目标函数绑定、Tensor归档、全状态风险复核及禁止动作负无穷诊断字段写入错误，均追加保留；全部SLSQP/采用0。失败主计算合计'+f"{failtotal.get('parameter_evaluations',0)}参数/{failtotal.get('jacobian_evaluations',0)}完整J、{failtotal.get('policy_forward_batches',0)}政策前向批/{failtotal.get('policy_forward_states',0)}状态及{failtotal.get('autograd_calls',0)}次autograd。失败独立复核未持久化计数部分按封存代码控制流重建，明确证据类型；未测得的时间不冒充收敛时间。",'',
            '**位置字段勘误：** 最新只读诊断的“new_warm_policy_positions=6”表示本次观察六个暖位置；其中首点已由失败v1.4归档，v1.5相对此前首次出现5个，整个诊断系列共有6个独特暖位置。未维护的diagnostic_policy_positions计数器为0，不代表没有候选计算。冻结记录原样保留，以本勘误解释跨版本范围。', '',
            f"合法动作子批与全状态前向最大差为{maxdiff:.17g}；这解释了不能把子批分数替代完整证书分数。独立风险复核采用实际全部7680状态前向，门槛保持。",'',
            '**范围与下一步：** 本轮属于方法修复后的单个历史窗口验证。原单步六点3/6、全18与G8既有结论保持；实际训练、发布、保存模型、新教师查询和环境推进0。应先对暖初始化方法登记未参与本轮诊断的窗口与连续多批次验证，再处理在线采样、oldlogp及优势/价值目标来源一致性；不因单个窗口通过直接放开真实训练。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(e['bindings'],e['external']);seal(OUT,e)
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc)))
        if not (OUT/'delivery_manifest.json').exists():seal(OUT,e)
        raise
    print(read(OUT/'decision.json'),flush=True)

if __name__=='__main__':main()

"""Metadata-only closure; all new-interface limitations remain explicit."""
from pathlib import Path
from time import monotonic
from .mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal

OUT=BASE/'artifacts/g8_online_safe_admission_close_v1'
PARENT=BASE/'artifacts/g8_safe_29_derivative_admission_v1'
DOC=BASE/'docs/G8_ONLINE_SAFE_INTERFACE_PROGRESS_20261014.md'


def main():
    if OUT.exists():raise FileExistsError('one additive online admission closure')
    parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'],parent['external'])
    entry=dict(bindings=dict(parent['bindings']),external=parent['external'],new_computation=False)
    for p in (PARENT/'delivery_manifest.json',Path(__file__),DOC):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic()
    try:
        v3=read(BASE/'artifacts/g8_public_relation_coverage_v3/analysis.json')
        online=read(BASE/'artifacts/g8_online_lineage_admission_v1/analysis.json')
        capture=read(BASE/'artifacts/g8_online_public_capture_v1/analysis.json')
        derivative=read(PARENT/'analysis.json')
        for folder in ('g8_public_relation_coverage_v3','g8_online_lineage_admission_v1','g8_online_public_capture_v1','g8_safe_29_derivative_admission_v1'):
            assert read(BASE/'artifacts'/folder/'decision.json')['passed']
        assert v3['states']==6912 and v3['unexecuted_states']==0 and v3['modes'][-1]['conflicting_groups']==0
        assert v3['modes'][0]['conflicting_groups']==v3['modes'][1]['conflicting_groups']==84
        assert online['completed_trajectories']==9 and online['total_environment_decisions']==288
        assert online['exact_queries_actual_profiled']==capture['online_exact_queries_profiled']==0
        assert capture['unique_development_states']==96 and capture['prior_numeric_states_independently_reviewed']==288
        assert derivative['full_states']==7008 and derivative['ordinary_autograd_calls']==96
        assert derivative['full_policy_derivative_columns']==2433 and derivative['full_value_derivative_columns']==1505
        maximum_policy=max(r['policy_numpy_max_abs_error'] for r in derivative['results'])
        maximum_value=max(r['value_numpy_max_abs_error'] for r in derivative['results'])
        max_auto=max(c['max_abs_error'] for r in derivative['results'] for c in r['ordinary_checks'])
        formal=read(BASE/'artifacts/g8_claims_adjudication/decision.json')
        assert formal['G8_original'] is False and formal['G8_claims_closure'] is True
        a=dict(public_state_coverage=v3,initial_online_admission=online,public_state_capture=capture,derivative_admission=derivative,
            max_all_column_policy_numpy_error=maximum_policy,max_all_column_value_numpy_error=maximum_value,
            max_ordinary_autograd_error=max_auto,full_width_derivative_review_passed=True,
            true_initial_online_source_passed=True,online_source_after_actual_adoption_passed=False,
            new_safe_constructor_integrated=False,new_optimized_O_queries=7008,new_reference_O_queries=7008,
            new_environment_rollouts=12,new_environment_decisions=384,new_joint_diagnostic_parameter_positions=2,
            new_ordinary_autograd_calls=116,new_training=0,new_adoptions=0,new_solver_calls=0,new_optimizer_steps=0,
            independent_calibration_completed=False,same_state_budget_method_comparison_completed=False,
            analysis_independent_novel_property_certified=False,G8_original=False,G8_claims_closure=True,
            original_G8_goal_still_active=True,seconds=monotonic()-start)
        write_at(OUT,'analysis.json',a);write_at(OUT,'decision.json',dict(passed=True,status='BROAD_PUBLIC_STATE_AND_INITIAL_ONLINE_NEW_WIDTH_ADMISSION_CLOSED',
            information_counterexample_and_new_input_admission=True,true_initial_online_source_verified=True,
            all_2433_policy_and_1505_value_derivative_columns_verified=True,
            actual_safe_update_verified=False,method_increment_verified=False,independent_analysis_novelty_verified=False,
            G8_original=False,G8_claims_closure=True,goal_still_active=True))
        lines=['# 原G8推进：广覆盖表示与真实在线接口','',
            '**6912状态完整覆盖、新在线来源和新全维导数准入均通过；原G8仍未通过。** 功能与来源证据增强，但方法增量、独立校准和原创分析审定仍缺失。旧失败、正式限缩结项及原G8定义保留。','',
            '|本轮阶段|已执行及独立证据|尚不能说明|','|---|---|---|',
            '|表示广覆盖|6912状态、原输入/计数84冲突类，计数+顺序0；5760多合法、1728合法重传、4608时间屏蔽|全域充分、实际SLA改善|',
            '|真实初始在线|9轨迹/288决策，三臂同初值同动作；72来源拒绝，GAE与成本独立复核|跨实际采用后的连续学习|',
            '|公开状态归档|3共同重放/96状态，公开完整几何、三输入、离线双O一致；独立读取复核父级9批|新的独立校准或确认|',
            '|全维安全导数接口|7008状态、每点12839合法行动×2433列、7008值行×1505列、两既有位置、96普通核对|新构造器已求解或安全采用|','',
            f'所有合法行动列NumPy对照最大误差{maximum_policy:.3g}，价值列{maximum_value:.3g}；普通logit/目标差分/期望风险/高风险/value核对最大{max_auto:.3g}。新层形状动态解析，旧2305列明确拒绝。老CurrentOrigin限定7680、恢复描述2305/2306等假设尚未整体替换。','',
            '**意义：** 已排除在本网格上因缺失同流关系而无法正确决策的障碍，并把动作、收集概率、已释放成本、优势及价值目标连接到真正的新在线初始轨迹。它不依赖用旧动作重锚当前概率。三臂初始相同是公平比较的准入控制，梯度不同只是表示进入了损失，不是训练收益。','',
            '**下一具体任务：** 将新的真实来源包、7008保护池和2433/1505导数接入新签发、恢复、精确范数及最终风险认证；保持共享200/1000/1000，先验证一窗成本与可行性。区分rollout锚点与每次当前参数代次，实际采用后从获准策略重新采下一轨迹。然后执行独立校准与等状态等预算方法比较，不能把当前全绿准入转成原G8通过。','',
            '新增优化/参考O各7008；12实际轨迹/384决策含3必要公共重放，不作为12独立实验单位。116普通autograd、两种未训练参数位置，新solver/optimizer/采用/训练0。资源分项及科学时钟和清单读取的区别见[进展与下一阶段](../../docs/G8_ONLINE_SAFE_INTERFACE_PROGRESS_20261014.md)。','',
            'G8_original=false、G8_claims_closure=true；目标仍在进行。独立校准数据与方法确认尚未生成，本轮全部只作已使用开发诊断，旧认证不反馈开发。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
        verify(entry['bindings'],entry['external']);print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,entry)


if __name__=='__main__':main()

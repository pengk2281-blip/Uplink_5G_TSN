"""Read-only paired evidence and resource calibration; never re-solve."""
import json
from collections import Counter
from pathlib import Path
from .mainline_norm_reserve_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,seal,cells

OUT=BASE/'artifacts/mainline_norm_resource_interpretation_v1'
NEW=BASE/'artifacts/mainline_norm_reserve_trial_v1'
OLD=BASE/'artifacts/mainline_joint_correction_trial_v1_1'
CERT=BASE/'artifacts/mainline_norm_review_repair_v1'
PROTO=BASE/'docs/MAINLINE_NORM_RESOURCE_INTERPRETATION_V1_PROTOCOL.md'


def costs(run):
    budget=read(run/'budget_review.json');diag=read(run/'diagnostic_review.json')
    rows=[]
    for r in budget['cells']:
        cell=r['cell'];s=read(run/'supervision'/f'{cell}.json')
        d=next(x for x in diag['cells'] if x['cell']==cell)
        result=read(run/'cells'/f'{cell}.json') if r['normal_return'] else None
        sel=read(run/'selection'/f'{cell}.json')['plan']['target']
        rows.append(dict(cell=cell,status=r['certificate_status'],classification=r['classification'],
            parameters=r['counts']['parameter_evaluations'],J=r['counts']['jacobian_evaluations'],major=d['last_major_iteration'],
            solver_seconds=r['solver_return_seconds'],censored_seconds=r['censored_solver_observed_seconds'],phase_seconds=s['seconds'],
            sampled_peak_RSS=s['sampled_peak_working_set_bytes'],first_minimum=d.get('first_minimum'),
            last_minimum=d.get('last_minimum'),best_observed_minimum=d.get('best_observed_minimum'),
            observed_feasible_points=d.get('observed_feasible_points'),
            corrected=result['finite']['counts']['corrected'] if result and result['finite'] else None,
            target_state=sel['global_index'] if sel else None,target_rho=sel['score'] if sel else None,
            accepted_iterate_sequence_known=False,complete_cost_known=r['normal_return'] and result['solver']['raw_solver']['success']))
    return rows


def main():
    if OUT.exists():raise FileExistsError('one read-only interpretation; no overwrite')
    manifests=[OLD/'delivery_manifest.json',NEW/'delivery_manifest.json',CERT/'delivery_manifest.json',BASE/'artifacts/mainline_norm_review_bootstrap_failure_v1/delivery_manifest.json'];bindings={};external={}
    for path in manifests:
        m=read(path);verify(m['bindings'],m['external']);bindings.update(m['bindings']);external.update(m['external'])
    assert read(NEW/'decision.json')['status']=='NORM_RESERVE_TRIAL_REVIEW_ARCHIVE_BRANCH_FAILURE_CLOSED'
    assert read(CERT/'decision.json')['status']=='NORM_RESERVE_TRIAL_REVIEW_REPAIR_CLOSED'
    for path in [Path(__file__),PROTO,*manifests]:bindings[path.relative_to(ROOT).as_posix()]=sha(path)
    e=dict(bindings=bindings,external=external,stage='READ_ONLY_RESOURCE_AND_NORM_INTERPRETATION',
        authorization='2026-10-12 用户要求解释安全纠错意义、修复内部范数余量并分析资源上限依据')
    write_at(OUT,'entry.json',e)
    before=costs(OLD);after=costs(NEW);pairs=[]
    assert [r['cell'] for r in before]==[r['cell'] for r in after]==cells()
    for a,b in zip(before,after):
        assert a['target_state']==b['target_state'] and a['target_rho']==b['target_rho']
        pairs.append(dict(cell=b['cell'],old=a,new=b,status_changed=a['status']!=b['status'],
            newly_corrected_boundary=a['status']!='SAFE_CORRECTION' and b['status']=='SAFE_CORRECTION'))
    norm_review=read(CERT/'norm_review.json');assert norm_review['passed'] and len(norm_review['cells'])==18
    old_decision=read(OLD/'decision.json');new_decision=read(CERT/'decision.json')
    normal=[r for r in after if r['complete_cost_known']]
    cap=[r['cell'] for r in after if r['status']=='NOT_CERTIFIED_EVALUATION_CAP']
    iteration=[r['cell'] for r in after if r['status']=='SOLVER_NO_CERTIFIED_CANDIDATE']
    proposal=dict(purpose='exploratory budget sensitivity, not certified sufficient ceilings',
        maxiter=40,max_parameter_evaluations=128,max_jacobian_evaluations=48,
        solver_seconds=360,cell_seconds=600,execution_seconds_including_preparation=14400,
        review_seconds=5400,worker_memory_bytes=2147483648,output_bytes=536870912,
        expected_cells=18,scientific_attempts=1,automatic_retries=0,ftol=1e-9,
        original_radius_and_all_final_gates_unchanged=True,continue_isolated_limits_after_cleanup=True,
        reason='doubling search ceilings probes whether previous censoring explains failures; time doubles to avoid earlier competing time stop',
        not_yet_registered_or_executed=True)
    evidence=dict(before=old_decision,after=new_decision,pairs=pairs,norm_input_proof=norm_review,
        complete_converged_costs=dict(cells=len(normal),max_parameters=max(r['parameters'] for r in normal),
            max_J=max(r['J'] for r in normal),max_major=max(r['major'] for r in normal),
            max_solver_seconds=max(r['solver_seconds'] for r in normal)),
        evaluation_censored_cells=cap,iteration_limited_cells=iteration,
        next_budget_proposal=proposal,new_solver_calls=0,new_parameter_points=0,new_research_forwards_or_J=0,
        causal_scope='internal upper norm representation only; resources and selected target identical',
        scientific_generalization='fixed7680 states, original18 boundaries; unseen states and closed-loop remain unknown')
    write_at(OUT,'analysis.json',evidence);write_at(OUT,'next_budget_proposal.json',proposal)
    lines=['# 范数修复效果与资源上限依据','',
        f"**新试验18/18已尝试，安全纠错{new_decision['finite_correction_cells']}/18；旧联合试验为{old_decision['finite_correction_cells']}/18。** 两轮预算、半径、目标选择和最终安全门槛保持，仅求解内部上范数行加入预留余量。新增通过边界："+', '.join(p['cell'] for p in pairs if p['newly_corrected_boundary'])+'。','',
        '安全纠错通过支持该固定边界至少一个原错误得到纠正，并同时满足全状态原安全条件。它不是全错误清零、18边界整体可靠性、未见状态泛化或闭环收益证明。通过比例与每边界纠错数量必须同时报告。','',
        '|边界|旧证书|新证书|新纠错数|参数/J|主迭代|求解秒|','|---|---|---|---:|---:|---:|---:|']
    for p in pairs:
        b=p['new'];seconds=b['solver_seconds'] or b['censored_seconds']
        lines.append(f"|{b['cell']}|{p['old']['status']}|{b['status']}|{b['corrected'] if b['corrected'] is not None else '无认证候选'}|{b['parameters']}/{b['J']}|{b['major']}|{seconds:.3f}|")
    lines.extend(['',
        '**范数余量的依据不同于资源上限。** up(20*ftol)来自求解器最大10*ftol残差容忍；本轮逐输入另计算半径舍入、点积和参数乘加误差，18输入均通过独立精确有理数界核对。条件证明不替代最终存储范数检查，未降低原零违规标准。','',
        '**预先冻结保证结果可解释，不保证上限最优。** 旧20/64/24没有被证明足够完成所有困难点，迭代和评价耗尽的完整成本属于未知截断观测。完整覆盖诊断应让全部18边界被尝试，局部耗尽后核对清理继续，并保留有限时间/内存保护。时间保护、迭代上限和评价上限各限制不同成本；参数半径、ftol及最终安全门槛不能作为资源预算一并放宽。','',
        '建议下一轮登记40次迭代、128次参数评价、48次J，求解360秒、完整阶段600秒、整批14400秒；2GiB内存、512MiB输出和5400秒复核保持。该倍增是一次预算敏感性诊断，**不是已证充分上限**。其依据是既有20/64触发、正常点消耗较低及时间与评价存在竞争；新配置应在新求解前冻结。','',
        '评价应同时检查新增认证数、先前受限点是否正常收敛、参数评价/主迭代比、约束违规趋势、已有试探点间位移与线性需求。若新增预算仍主要产生违规试探或很小变化，应优先检查联合可行性与求解过程；增加预算不能证明原半径内必然有安全解。已观察位置不是已接受迭代，不能据此宣称单调停滞。','',
        '可以先用开发诊断确定有根据的上限，再冻结后续验证协议。若将同一批边界用于选择预算和报告验证成功，必须明确这种开发属性，不把它描述成独立未见测试。该文件仅给出下一轮具体建议，尚未登记或执行倍增预算。','',
        '专项范数审查曾因未收敛边界缺少候选数组的读取分支错误停止；独立只读版本修复后18输入专项核对通过。另有登记前启动导入错误，已保留源码和失败记录。两项均未重跑研究求解或改变父结果。','',
        '本次只读分析没有新求解、参数点、研究前向/J、训练或提交。原训练/窗口、G8、四项收益、8C-5/V3保持关闭。',''])
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    write_at(OUT,'decision.json',dict(status='READ_ONLY_NORM_RESOURCE_INTERPRETATION_CLOSED',
        reviewed_cells=18,new_correction_cells=new_decision['finite_correction_cells'],
        reliable_correction_verified=new_decision['reliable_correction_verified'],new_solver_calls=0,next_budget_executed=False))
    verify(e['bindings'],e['external']);seal(OUT,e);m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print(dict(status='READ_ONLY_NORM_RESOURCE_INTERPRETATION_CLOSED',new_correction=new_decision['finite_correction_cells']))


if __name__=='__main__':main()

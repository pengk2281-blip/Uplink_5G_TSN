from collections import Counter
from .common import *
from ..mainline_signed_cache_marshal_trial_v1.finalize_base import closed


def main():
    e=entry();ex=read(RUN/'execution.json');rv=read(RUN/'review_supervision.json')
    assert not (RUN/'decision.json').exists() and rv['exit_code']==0 and rv['stop_reason'] is None
    for name in ('budget_checks','counter_checks','entrance_checks','review','representation_review','signed_review','telemetry_review',
        'guard_review','marshal_review','exp_review','cache_review','budget_review','diagnostic_review','joint_review','norm_review'):
        assert read(RUN/(name+'.json'))['passed'],name
    b=read(RUN/'budget_review.json');statuses=Counter(r['certificate_status'] for r in b['cells']);costs=[]
    for r in b['cells']:
        cell=r['cell'];result=read(RUN/'cells'/f'{cell}.json') if cell in ex['completed'] else None
        raw=result['solver']['raw_solver'] if result else None
        limited=not result or raw['status']==9
        if not result:kind='RESOURCE_CENSORED'
        elif raw['status']==9:kind='ITERATION_CENSORED'
        elif raw['success']:kind='SUCCESSFUL_CONVERGENCE_COST'
        else:kind='NATURAL_SOLVER_FAILURE_COST'
        costs.append(dict(cell=cell,kind=kind,complete_successful_convergence_cost_known=bool(raw and raw['success']),
            natural_termination_known=bool(raw and not limited),full_convergence_cost_unknown=not bool(raw and raw['success']),
            iterations=raw['iterations'] if raw else None,parameters=r['counts']['parameter_evaluations'],J=r['counts']['jacobian_evaluations'],
            solver_seconds=r['solver_return_seconds'],censored_seconds=r['censored_solver_observed_seconds'],
            raw_status=raw['status'] if raw else None,raw_message=raw['message'] if raw else None,
            certificate_status=r['certificate_status'],corrected=result['finite']['counts']['corrected'] if result and result['finite'] else None))
    correction=statuses['SAFE_CORRECTION'];safe=correction+statuses['SAFE_PROGRESS']
    decision=dict(status='CONVERGENCE_COST_TRIAL_CLOSED',attempted=len(ex['attempted']),normal_returns=len(ex['completed']),expected=18,
        statuses=dict(statuses),finite_correction_cells=correction,finite_safe_cells=safe,
        reliable_correction_verified=ex['all_cells_attempted'] and correction==18,
        cost_categories=dict(Counter(r['kind'] for r in costs)),complete_convergence_costs=sum(r['complete_successful_convergence_cost_known'] for r in costs),
        stop_reason=ex['stop_reason'],scientific_attempts=1,automatic_retries=0,**closed())
    write_at(RUN,'costs.json',dict(cells=costs,successful_convergence_not_equal_safety=True,automatic_budget_increase=False))
    write_at(RUN,'decision.json',decision)
    lines=['# 100/1000/1000完整覆盖与成本诊断','',
        f"**已尝试{len(ex['attempted'])}/18，正常返回{len(ex['completed'])}/18，安全纠错{correction}/18，有限安全{safe}/18。** 成本分类：{decision['cost_categories']}。",'',
        '本轮预算为100次迭代、1000次参数评价、1000次导数评价；7200秒求解、7500秒完整阶段、144000秒整批、3GiB进程内存和2GiB输出。仅资源设置变化，范数内缩、原半径、精度、目标及最终全状态安全门槛保持。孤立耗尽核对清理后继续，其余完整性错误停止。','',
        '|边界|成本分类|迭代|参数/J|求解秒|证书|纠错数|','|---|---|---:|---:|---:|---|---:|']
    for r in costs:
        sec=r['solver_seconds'] if r['solver_seconds'] is not None else r['censored_seconds']
        lines.append(f"|{r['cell']}|{r['kind']}|{r['iterations']}|{r['parameters']}/{r['J']}|{sec:.3f}|{r['certificate_status']}|{r['corrected'] if r['corrected'] is not None else '无认证候选'}|")
    lines.extend(['',f"含准备执行{ex['seconds']:.3f}秒；监督独立复核{rv['seconds']:.3f}秒。全部旧完整代理、stored证书、风险缓存、目标选择、范数余量、日志及资源来源独立核对。",'',
        '成功raw返回才能给出成功数值收敛成本，之后仍须安全审定。求解器自然失败记录完整失败成本，不证明无解；触及迭代/评价/时间上限的完整收敛成本未知。本轮不自动提高100/1000/1000。有限7680状态证据不推及未见状态、连续训练或闭环收益。','',
        '旧试验不续跑、不合并通过点，无训练、提交、checkpoint保存、环境重放、新O或held-out开发；原G8、四项收益、训练/窗口、8C-5/V3保持关闭。',''])
    (RUN/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    verify(e['bindings'],e['external']);assert sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())<=settings()['output_bytes']
    seal(RUN,e);m=read(RUN/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print(dict(status=decision['status'],correction=correction,costs=decision['cost_categories']),flush=True)

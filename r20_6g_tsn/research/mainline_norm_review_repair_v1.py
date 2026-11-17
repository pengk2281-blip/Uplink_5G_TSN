"""Independent input-bound reconstruction and actual final norm evidence."""
import math
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import torch
from .mainline_norm_reserve_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,seal,deadline,cells,settings
RUN=BASE/'artifacts/mainline_norm_reserve_trial_v1'
OUT=BASE/'artifacts/mainline_norm_review_repair_v1'
PROTO=BASE/'docs/MAINLINE_NORM_REVIEW_REPAIR_V1_PROTOCOL.md'
from .mainline_behavior_repair_trial_v1 import review as original
from .mainline_behavior_repair_trial_v1.transaction import digest


def ulp(x):
    # Separate exponent-based implementation; no primary math.ulp calls.
    if x<2.0**-1022:return F(1,2**1074)
    _,exp=math.frexp(x)
    return F(2)**(exp-53)


def verify_proof(theta,delta,p,ftol):
    n=len(theta);r=F(float(torch.from_numpy(delta.copy()).norm()))
    q=sum((F(*float(v).as_integer_ratio())**2 for v in delta),F())
    errors=[ulp(4*float(r))+ulp(float(np.nextafter(abs(float(x))+4*float(r),np.inf))) for x in theta]
    error=sum(errors,F());eps=F(1,2**52);gamma=(2*n*eps)/(1-2*n*eps)
    norm2_upper=1-20*F(float(ftol))+10*F(float(ftol))+2*gamma
    exact_stored_squared_upper=r*r*norm2_upper+4*r*error+error*error
    assert exact_stored_squared_upper<q
    assert p['theta_hash']==digest(theta) and p['delta_hash']==digest(delta)
    assert p['parameters']==n and F(p['radius'])==r
    assert F(p['exact_delta_squared'])==q and F(p['storage_error_l1_upper'])==error
    assert F(p['dot_error_upper'])==2*gamma
    cost=2*gamma+max(F(),1-q/r**2)+4*error/r+(error/r)**2
    assert F(p['normalized_roundoff_cost'])==cost and cost<10*F(float(ftol))
    assert p['final_exact_norm_gate_unchanged'] and not p['observed_overshoot_used_for_margin']
    return dict(normalized_roundoff_cost=float(cost),conditional_squared_bound_slack=str(q-exact_stored_squared_upper))


def resource_check(end):
    import os
    from .mainline_behavior_repair_trial_v1.resource_guard import working_set
    deadline(end)
    if working_set(os.getpid())>settings()['worker_memory_bytes']:raise MemoryError('read-only repair RSS cap')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>settings()['output_bytes']:raise MemoryError('read-only repair output cap')


def review_norm(end):
    ex=read(RUN/'execution.json');rows=[]
    for cell in ex['attempted']:
        resource_check(end);plan=read(RUN/'representation'/f'{cell}.json');p=plan['norm_reserve']
        with np.load(original.BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as f:
            theta=f['theta_before'].copy();delta=f['delta_predicted'].copy()
        proof=verify_proof(theta,delta,p,settings()['ftol'])
        assert p['full_row']==plan['original_rows']-2
        assert plan['retained_row_ids'][p['represented_row']]==p['full_row']
        expected=[i for i,j in enumerate(plan['retained_row_ids']) if j<plan['original_rows']-3 or j==p['full_row']]
        assert plan['interior_guard']['represented_ids']==expected
        row=dict(cell=cell,**proof,upper_norm_guard_applied_once=True,final_exact_gate_unchanged=True)
        if cell in ex['completed']:
            screen=read(RUN/'screen'/f'{cell}.json')
            row['raw_success']=screen['raw_solver']['success']
            if not screen['raw_solver']['success']:
                assert not (RUN/'screen'/f'{cell}.npz').exists()
                row['no_final_candidate_archive_verified']=True
                rows.append(row);continue
            with np.load(RUN/'screen'/f'{cell}.npz',allow_pickle=False) as f:
                u=f['raw_final_x'].copy();proxy=f['full_proxy'].copy()
            row.update(raw_success=screen['raw_solver']['success'],raw_upper_norm_slack=float(proxy[-2]))
            if screen['raw_solver']['success']:
                with np.load(RUN/'interior_runtime'/f'{cell}.npz',allow_pickle=False) as f:
                    assert np.array_equal(f['cached_u'],u)
                    residual=F(float(f['guarded'][p['represented_row']]))
                assert residual>-10*F(float(settings()['ftol']))
                exact_u2=sum((F(float(v))**2 for v in u),F())
                predicted=theta+float(p['radius'])*u
                exact_displacement=sum(((F(float(a))-F(float(b)))**2 for a,b in zip(predicted,theta)),F())
                exact_delta=F(p['exact_delta_squared'])
                assert exact_u2<4 and exact_displacement<=exact_delta
                row.update(guarded_upper_norm_slack=float(residual),exact_predicted_norm_safe=True,
                           exact_predicted_squared_slack=str(exact_delta-exact_displacement))
        rows.append(row)
    write_at(OUT,'norm_review.json',dict(passed=True,cells=rows,independent_exponent_and_exact_rational_proof=True,
        new_solver_calls=0,certification_tolerance_changed=False,proof_conditional_on_registered_residual=True))



def archive_required(raw_success,exists):
    if raw_success and not exists:raise ValueError('successful raw point missing final archive')
    if not raw_success and exists:raise ValueError('unregistered final archive for failed raw point')
    return raw_success


def main():
    from time import monotonic
    from collections import Counter
    if OUT.exists():raise FileExistsError('one read-only branch repair; no overwrite')
    path=RUN/'delivery_manifest.json';m=read(path);verify(m['bindings'],m['external'])
    assert read(RUN/'decision.json')['status']=='NORM_RESERVE_TRIAL_REVIEW_ARCHIVE_BRANCH_FAILURE_CLOSED'
    bootstrap=BASE/'artifacts/mainline_norm_review_bootstrap_failure_v1/delivery_manifest.json'
    bm=read(bootstrap);verify(bm['bindings'],bm['external'])
    files=[path,Path(__file__),PROTO,bootstrap]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
           stage='READ_ONLY_NORM_REVIEW_BRANCH_REPAIR',scientific_retries=0,parent_outputs_modified=False)
    write_at(OUT,'entry.json',e);end=monotonic()+5400
    names=[]
    assert archive_required(False,False) is False;names.append('normal_nonconvergence_no_candidate_required')
    assert archive_required(True,True) is True;names.append('raw_success_complete_archive_required')
    for raw,exists in [(True,False),(False,True)]:
        try:archive_required(raw,exists)
        except ValueError:pass
        else:raise AssertionError('archive negative control admitted')
        names.append('archive_branch_negative_'+str(raw)+'_'+str(exists))
    ex=read(RUN/'execution.json')
    for cell in ex['completed']:
        s=read(RUN/'screen'/f'{cell}.json');archive_required(s['raw_solver']['success'],(RUN/'screen'/f'{cell}.npz').exists())
    write_at(OUT,'branch_checks.json',dict(passed=True,checks=len(names),names=names,actual_normal_branches_checked=len(ex['completed'])))
    review_norm(end);r=read(OUT/'norm_review.json');assert r['passed'] and len(r['cells'])==18
    summaries={}
    for name in ('review','representation_review','signed_review','telemetry_review','guard_review','marshal_review',
                 'exp_review','cache_review','budget_review','diagnostic_review','joint_review'):
        value=read(RUN/(name+'.json'));assert value['passed'];summaries[name]=sha(RUN/(name+'.json'))
    b=read(RUN/'budget_review.json');statuses=dict(Counter(v['certificate_status'] for v in b['cells']))
    assert ex['all_cells_attempted'] and ex['stop_reason'] is None and statuses['SAFE_CORRECTION']==12
    write_at(OUT,'decision.json',dict(status='NORM_RESERVE_TRIAL_REVIEW_REPAIR_CLOSED',attempted=18,expected=18,normal_returns=14,
        finite_correction_cells=12,finite_safe_cells=12,reliable_correction_verified=False,statuses=statuses,
        norm_reserve_final_review_completed=True,all_prior_reviews_verified=summaries,stop_reason=None,timeouts=0,count_exhausted=4,
        full_coverage_diagnostic_completed=True,scientific_attempts=1,automatic_retries=0,new_solver_calls=0,parent_modified=False,training_permission=False))
    rows=['# 范数余量修复：完整18边界及独立审定','',
          '**18/18已尝试，14正常返回，4参数评价耗尽，无超时或整批提前停止。12/18安全纠错，整体可靠纠错仍未通过。**', '',
          '原联合试验为10/18。本轮仅将上范数表示行加入原up(20*ftol)有向内缩集合，原半径、完整原函数/导数、目标和风险门槛保持。此前B5种子19检查点3和B6种子42检查点3的纯范数拒绝均转为安全纠错，各纠正1/1222、1/1216处原错误。旧10个安全纠错边界保持通过。','',
          '独立原全状态证书、风险及其余11项检查全部通过；新增范数专项复核对18输入重建存储/点积/半径舍入界，12个raw成功点均验证精确预测范数安全，实际stored范数仍由原独立证书另行验证。原20次迭代、64参数评价/24次J、180秒求解/300秒阶段及最终零违规标准保持。','',
          '专项审查首版把正常返回但未收敛误视为有最终候选文件，因文件不存在停止。新只读版本先区分raw成功与未收敛；4项分支正反例及14个实际正常分支通过，2个未收敛边界的候选缺失得到核对，成功却缺失候选仍拒绝。旧失败及源码原地封存，未重跑研究求解，未改写父输出。','',
          '剩余6个未通过：B4/B6种子19检查点0达到20次迭代；B5种子19检查点0，以及B4种子7、B5种子42/7检查点3达到64次参数评价。完整覆盖并不表示所有搜索收敛，也不证明原半径内无安全解。','',
          '本结果支持固定7680状态和这些边界上的有效改进，不代表全部错误消除、未见状态泛化或闭环收益。训练、提交、checkpoint保存、环境重放、新O、held-out开发及原G8/四项收益/窗口/8C-5/V3仍关闭。','']
    (OUT/'RESULTS.md').write_text('\n'.join(rows),encoding='utf-8')
    verify(e['bindings'],e['external']);resource_check(end);seal(OUT,e);closed=read(OUT/'delivery_manifest.json');verify(closed['bindings'],closed['external'])
    print(dict(status='NORM_RESERVE_TRIAL_REVIEW_REPAIR_CLOSED',correction=12,inputs_proved=18,repeated_solver_calls=0),flush=True)


if __name__=='__main__':main()

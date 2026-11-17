"""Read-only, separately sealed explanation of the two observed stopping mechanisms."""
from pathlib import Path
from collections import Counter
import json
from time import monotonic
import os
from .mainline_budget_sensitivity_trial_v1_1.common import ROOT,BASE,read,sha,verify,write_at,seal,settings,ORIGINAL
from .mainline_behavior_repair_append_log_v1.transport import StatusReader
PARENT=BASE/'artifacts/mainline_budget_sensitivity_trial_v1_1'
OUT=BASE/'artifacts/mainline_budget_boundary_audit_v1_1'
CELL='B5_seed19_cp0'

def cap_classification(terminal,count,maximum,exit_code,time_stop):
    if time_stop:return 'TIME_STOP'
    if exit_code!=0 and terminal=='TimeoutError: parameter evaluation cap' and count==maximum:
        return 'PARAMETER_EVALUATION_CAP'
    return 'UNCLASSIFIED_ERROR'

def main():
    begin=monotonic();assert not OUT.exists();p=PARENT/'delivery_manifest.json';m=read(p);verify(m['bindings'],m['external'])
    import scipy.optimize._slsqp_py as slsqp
    wrapper=Path(slsqp.__file__)
    failed=BASE/'artifacts/mainline_budget_boundary_audit_v1/delivery_manifest.json'
    fm=read(failed);verify(fm['bindings'],fm['external']);m['bindings'].update(fm['bindings'])
    m['bindings'][failed.relative_to(ROOT).as_posix()]=sha(failed)
    bootstrap=BASE/'research/mainline_budget_boundary_audit_bootstrap_v1_1.py'
    m['bindings'][bootstrap.relative_to(ROOT).as_posix()]=sha(bootstrap)
    e=dict(bindings={**m['bindings'],p.relative_to(ROOT).as_posix():sha(p),
        Path(__file__).resolve().relative_to(ROOT).as_posix():sha(Path(__file__).resolve())},external={**m['external'],str(wrapper):sha(wrapper)})
    write_at(OUT,'entry.json',dict(**e,audit_seconds=300,new_solver_calls=0,new_parameter_points=0,
        resource_caps=dict(memory_bytes=2147483648,output_bytes=67108864),scope='sealed logs and sources only'))
    ex=read(PARENT/'execution.json');cfg=settings();sv=read(PARENT/'supervision'/f'{CELL}.json')
    b=read(PARENT/'budget_review.json');d=read(PARENT/'decision.json');assert b['passed']
    events=[json.loads(line) for line in (PARENT/'telemetry'/f'{CELL}.jsonl').read_bytes().split(b'\n')[:-1]]
    counts=sv['journal']['last_state']['counts'];terminal=(PARENT/'logs'/f'{CELL}.err.log').read_text(encoding='utf-8').strip().splitlines()[-1]
    cause=cap_classification(terminal,counts['parameter_evaluations'],cfg['max_parameter_evaluations'],sv['exit_code'],sv['stop_reason'])
    assert cause=='PARAMETER_EVALUATION_CAP' and ex['stop_reason']=='WORKER_ERROR' and not ex['timed_out']
    starts={v['id']:v for v in events if v['kind']=='enter'};solver=[v for v in events if v['kind']=='exit' and v['stage']=='solver']
    assert len(solver)==1 and solver[0]['error']=='TimeoutError'
    elapsed=starts[solver[0]['id']]['since']+solver[0]['seconds']-sv['journal']['solver_since']
    backend=[v for v in events if v['kind']=='exit' and v['stage']=='slsqp_backend'];group={}
    for v in backend:
        assert v['error'] is None
        a=v['after'];key=str(a['major_iteration_after']);item=group.setdefault(key,dict(function_requests=0,gradient_requests=0))
        if a['mode_after']==1:item['function_requests']+=1
        elif a['mode_after']==-1:item['gradient_requests']+=1
        else:raise AssertionError('unexpected final mode before parameter cap')
    primary=dict(cause=cause,terminal_exception=terminal,solver_exception_seconds=elapsed,
        last_parameter_evaluations=counts['parameter_evaluations'],last_J_evaluations=counts['jacobian_evaluations'],
        last_major_iteration=backend[-1]['after']['major_iteration_after'],returned_backend_calls=len(backend),
        function_requests=sum(v['function_requests'] for v in group.values()),
        gradient_requests=sum(v['gradient_requests'] for v in group.values()),by_major_iteration=group,
        sampled_memory_bytes=sv['sampled_peak_working_set_bytes'],cell_seconds=sv['seconds'],
        total_seconds=ex['seconds'],normal_returned=len(ex['completed']),attempted=len(ex['attempted']),
        correction_cells=d['finite_correction_cells'],remaining_not_attempted=18-len(ex['attempted']),
        post_exception_live_memory='UNKNOWN',numeric_feasibility_or_descent_trend='UNKNOWN',new_solver_calls=0,new_parameter_points=0)
    assert elapsed<180 and sv['seconds']<300 and ex['seconds']<5400
    assert sv['sampled_peak_working_set_bytes']<cfg['worker_memory_bytes'] and sv['output_size_after_cleanup']<cfg['output_bytes']
    write_at(OUT,'primary.json',primary)
    # Independent journal decoding and event filtering use no primary aggregates.
    r=StatusReader(PARENT/'phases'/f'{CELL}.jsonl');journal=r.finish(normal=False)
    assert journal==sv['journal'] and not journal['partial_tail_bytes']
    with (PARENT/'telemetry'/f'{CELL}.jsonl').open('r',encoding='utf-8') as stream:
        mode=Counter();returned=0;solver_start=solver_end=None
        for line in stream:
            v=json.loads(line)
            if v['kind']=='exit' and v.get('stage')=='slsqp_backend':
                returned+=1;mode[(v['after']['major_iteration_after'],v['after']['mode_after'])]+=1
            if v['kind'] in ('enter','exit') and v.get('stage')=='solver':
                if v['kind']=='enter':solver_start=v['since']
                else:solver_end=v
    assert returned==primary['returned_backend_calls'] and solver_end['error']=='TimeoutError'
    assert solver_start+solver_end['seconds']-r.solver_start==elapsed
    for key,v in group.items():
        assert v['function_requests']==mode[(int(key),1)] and v['gradient_requests']==mode[(int(key),-1)]
    assert sum(n for (it,kind),n in mode.items() if kind==1)==64
    assert sum(n for (it,kind),n in mode.items() if kind==-1)==14
    assert counts['parameter_evaluations']==64 and counts['jacobian_evaluations']==15 and max(it for it,k in mode)==15
    for field in ('research_live_commits','optimizer_step_calls','Learner_update_calls','checkpoint_saves','environment_replays','new_teacher_O_queries','held_out_semantic_reads'):
        assert counts[field]==0
    original=read(ORIGINAL);different={k for k in set(original)|set(cfg) if original.get(k)!=cfg.get(k)}
    assert different=={'solver_seconds','stop_on_integrity_resource_or_timeout'}
    source=(BASE/'research/mainline_behavior_repair_trial_v1/constructor.py').read_text(encoding='utf-8')
    assert "if key not in self.seen:" in source and "raise TimeoutError('parameter evaluation cap')" in source
    # The installed primary wrapper explicitly defines positive/negative mode requests.
    import scipy.optimize._slsqp_py as slsqp
    wrapper=Path(slsqp.__file__);code=wrapper.read_text(encoding='utf-8')
    assert 'if mode == 1:  # objective and constraint evaluation required' in code
    assert 'if mode == -1:  # gradient evaluation required' in code
    tests=[('TimeoutError: parameter evaluation cap',64,64,1,None,'PARAMETER_EVALUATION_CAP'),
        ('TimeoutError: parameter evaluation cap',63,64,1,None,'UNCLASSIFIED_ERROR'),
        ('TimeoutError: parameter evaluation cap',64,64,0,None,'UNCLASSIFIED_ERROR'),
        ('TimeoutError: registered phase deadline',64,64,1,None,'UNCLASSIFIED_ERROR'),
        ('RuntimeError: parameter evaluation cap',64,64,1,None,'UNCLASSIFIED_ERROR'),
        ('TimeoutError: Jacobian evaluation cap',64,64,1,None,'UNCLASSIFIED_ERROR'),
        ('TimeoutError: parameter evaluation cap',64,64,1,'HARD_SOLVER_TIME_LIMIT','TIME_STOP')]
    assert any(v['kind'] not in ('enter','exit') and 'stage' not in v for v in events)
    for terminal,n,cap,status,stop,want in tests:assert cap_classification(terminal,n,cap,status,stop)==want
    assert not (PARENT/'cells'/f'{CELL}.json').exists() and not (PARENT/'proposals'/f'{CELL}.npz').exists()
    write_at(OUT,'review.json',dict(passed=True,controls=len(tests),positive_controls=2,negative_controls=5,independent_status_reader=True,
        independent_event_mode_aggregation=True,installed_wrapper_source=str(wrapper),installed_wrapper_sha256=sha(wrapper),
        all_remaining_scientific_configuration_identical=True,new_solver_calls=0,new_parameter_points=0,
        objective_or_constraint_values_not_logged_so_descent_unverified=True))
    lines=['# 180秒预算试验：停止机制只读复核','',
        '**本轮尝试6/18，正常返回5个，4个SAFE_CORRECTION。整体可靠纠错未通过。**','',
        'B4 seed19 checkpoint0约145.750秒正常返回，raw status=9、20次迭代上限。延长时间暴露了未收敛结果，未形成认证候选。', '',
        f'B5 seed19 checkpoint0约{elapsed:.3f}秒异常结束；最后完整参数/J评价64/15，主迭代15。原异常精确为parameter evaluation cap，外部stop_reason为空、进程exit=1；执行层据此整批记WORKER_ERROR。这不是180秒时间超时。', '',
        f'已返回后端{len(backend)}次，其中函数/约束请求64次、梯度请求14次。初始J加14次梯度请求对应15次J；函数请求可以在同一主迭代重复出现。第11主迭代7次、第15主迭代6次函数请求。已安装SciPy包装源码定义mode=1为函数/约束请求、mode=-1为梯度请求，独立逐条聚合一致。','',
        '原构造器按参数向量的完整字节识别不同参数点。64个新点已计数；下一次新点进入时在评价之前拒绝。主迭代20和参数评价64约束不同的工作量；64不保证支持20次主迭代。重复函数请求与线搜索过程相容，但现有日志没有逐点目标值、约束值及步长，不能确认回溯的数值根因或下降趋势。', '',
        f'停止单元cell={sv["seconds"]:.3f}/300秒；整批执行含准备={ex["seconds"]:.3f}/5400秒，采样内存={sv["sampled_peak_working_set_bytes"]/2**20:.2f}MiB/2048MiB，输出={sv["output_size_after_cleanup"]/2**20:.2f}MiB/256MiB。时间、内存、输出和J评价上限均未触发；参数评价先到上限。计数仍按最后完整记录披露，不补写停止后的live状态。','',
        '本轮只允许孤立时间超时在验证清理后继续；评价次数上限仍属于整批停止条件。因此其余12个未启动，与旧120秒超时后的未启动原因不同。没有真实时间超时，实际超时续行路径本轮未触发；仅有入口合成及真实无研究子进程清理检查证据。', '',
        '180秒配置已在超过120秒的两个边界生效。它改善了可观察范围，但未证明该预算充分或最优，更未证明整体可靠纠错。本轮旧2点扩展为新登记独立复核4点，不能合并成另一组通过率。完整范围、未启动B6/checkpoint3及连续更新保持仍未知。', '',
        '下一步应先补充不增加函数/J评价的迭代观察，记录已有目标、约束余量和步长，区分持续改善与停滞。只有获得该证据后，才有依据前瞻登记迭代/评价预算敏感性。单独再调大时间不能解决本轮已观测的20次迭代与64次参数评价限制；任何新预算试验都保持原安全门槛并独立封存。','',
        '首版独立解析因阶段记录没有stage字段而停止，失败和源码已封存；本版只修正记录类型识别，不重跑真实求解。', '',
        '本审查只读封存日志、配置与源码，无新求解、参数点、teacher查询或训练。7项归因控制（2正例、5反例）与独立状态/事件聚合通过。停止不证明全局不可行；异常后live内存回退UNKNOWN。']
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    verify(e['bindings'],e['external']);assert monotonic()-begin<300
    write_at(OUT,'decision.json',dict(status='READ_ONLY_BUDGET_BOUNDARY_AUDIT_PASSED',seconds=monotonic()-begin,
        research_solver_calls=0,new_parameter_points=0,training_permission=False))
    from .mainline_behavior_repair_trial_v1.resource_guard import working_set
    assert working_set(os.getpid())<=2147483648
    seal(OUT,e);delivery=read(OUT/'delivery_manifest.json');verify(delivery['bindings'],delivery['external'])
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<=67108864 and monotonic()-begin<300
    print(dict(audit_passed=True,cause=cause,controls=len(tests),bindings=len(delivery['bindings'])),flush=True)

if __name__=='__main__':main()

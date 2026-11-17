"""Archive-only resource calibration; no numerical oracles or solver imports."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import monotonic
import numpy as np
from .mainline_behavior_repair_timed_trial_v1.common import ROOT, BASE, read, sha, verify, write_at, deadline

SOURCE = BASE/'artifacts/mainline_convergence_cost_trial_v1_1'
PARENT = BASE/'artifacts/mainline_convergence_cost_interpretation_v1'
OUT = BASE/'artifacts/mainline_budget_calibration_v1'
PROTO = BASE/'docs/MAINLINE_BUDGET_CALIBRATION_V1_PROTOCOL.md'
WINDOWS = [(0,20),(20,40),(40,60),(60,80),(80,101)]
GROUPS = ['action_preservation','explicit_correction','expected_risk','high_risk_probability',
          'policy_loss','upper_norm','lower_norm']


def layout(rep, setup):
    w = rep['joint_correction']['original_witness_count']
    t = rep['joint_correction']['target_rows']
    assert t == list(range(w, setup['witness']))
    e, h = setup['expected'], setup['high']
    full = setup['witness']+e+h+3
    assert full == setup['constraints'] == rep['original_rows']
    ids = rep['retained_row_ids']
    assert ids == sorted(set(ids)) and len(ids) == rep['represented_rows']
    def group(i):
        if i<w:return 0
        if i<setup['witness']:return 1
        if i<setup['witness']+e:return 2
        if i<full-3:return 3
        return 4+i-(full-3)
    assert ids[-3:]==list(range(full-3,full))
    assert rep['norm_reserve']['represented_row']==len(ids)-2
    return [np.asarray([j for j,i in enumerate(ids) if group(i)==g],dtype=np.int64) for g in range(7)]


def describe(values):
    if not values:return None
    a=np.asarray(values,dtype=np.float64)
    return dict(minimum=float(a.min()),median=float(np.median(a)),maximum=float(a.max()))


def subset(rows):
    if not rows:return dict(points=0)
    return dict(points=len(rows),first_index=rows[0]['index'],last_index=rows[-1]['index'],
        represented_feasible_points=sum(r['feasible'] for r in rows),
        original_upper_domain_points=sum(r['inside_upper_domain'] for r in rows),
        feasible_except_upper_points=sum(r['feasible_except_upper'] for r in rows),
        violation_count=describe([r['negative'] for r in rows]),
        objective=describe([r['objective'] for r in rows]),
        policy_loss_observed_cache=describe([r['policy_loss'] for r in rows]),
        squared_normalized_norm=describe([r['norm2'] for r in rows]),
        adjacent_distinct_trial_distance=describe([r['trial_change'] for r in rows if r['trial_change'] is not None]),
        native_alpha_of_value_request=describe([r['alpha'] for r in rows if r['alpha'] is not None]),
        groups={g:dict(best_minimum=max(r['group_minima'][g] for r in rows),
                            worst_minimum=min(r['group_minima'][g] for r in rows),
                            last_minimum=rows[-1]['group_minima'][g],
                            points_with_negative=sum(r['group_negative'][g]>0 for r in rows))
                for g in GROUPS},
        best_all_rows_point=max(rows,key=lambda r:r['minimum'])['index'],
        best_all_rows_minimum=max(r['minimum'] for r in rows))


def controls():
    rep=dict(joint_correction=dict(original_witness_count=1,target_rows=[1]),
        original_rows=7,represented_rows=7,retained_row_ids=list(range(7)),
        norm_reserve=dict(represented_row=5))
    setup=dict(witness=2,expected=1,high=1,constraints=7)
    assert [x.tolist() for x in layout(rep,setup)]==[[0],[1],[2],[3],[4],[5],[6]]
    bad=dict(rep,retained_row_ids=[0,1,2,3,4,6,5])
    try:layout(bad,setup)
    except AssertionError:pass
    else:raise AssertionError('invalid layout accepted')
    assert subset([])==dict(points=0)
    # Fewer negative rows need not imply a smaller worst violation.
    first=np.array([-0.01,-0.02,1.]);last=np.array([1.,1.,-2.])
    assert (last<0).sum()<(first<0).sum() and last.min()<first.min()
    assert not bool(np.all(np.array([1.,1.,-2.])>=0))
    assert hashlib.sha256(first.tobytes()).hexdigest()!=hashlib.sha256(last.tobytes()).hexdigest()
    return dict(passed=True,checks=6,scope='array and reduction positive/negative controls; no solver')


def analyze_cell(cost,end):
    cell=cost['cell'];rep=read(SOURCE/'representation'/f'{cell}.json')
    setup=read(SOURCE/'cells'/f'{cell}.json')['setup'];groups=layout(rep,setup)
    raw=(SOURCE/'observations'/f'{cell}.jsonl').read_bytes()
    assert raw.endswith(b'\n');observations=[json.loads(x) for x in raw.splitlines()]
    with np.load(SOURCE/'diagnostic_basis'/f'{cell}.npz',allow_pickle=False) as z:start=z['start'].copy()
    points=[];previous=None;seen=set()
    for row in observations:
        deadline(end)
        assert row['index']==len(points)+1 and row['point_hash'] not in seen
        assert row['array_file']==f"diagnostic_arrays/{cell}/point{row['index']:03d}.npz"
        with np.load(SOURCE/row['array_file'],allow_pickle=False) as z:
            assert set(z.files)=={'u','represented'};u=z['u'];v=z['represented']
        assert u.dtype==v.dtype==np.float64 and u.shape==(2305,) and v.shape==(rep['represented_rows'],)
        assert np.isfinite(u).all() and np.isfinite(v).all()
        assert hashlib.sha256(u.tobytes()).hexdigest()==row['point_hash']
        assert hashlib.sha256(v.tobytes()).hexdigest()==row['represented_hash']
        seen.add(row['point_hash']);diff=u-start
        objective=float(np.sum(diff*diff))*.5;norm2=float(np.sum(u*u))
        change=None if previous is None else float(np.sqrt(np.sum((u-previous)**2)))
        assert np.isclose(objective,row['objective'],rtol=1e-13,atol=1e-15)
        assert np.isclose(norm2,row['u_norm2'],rtol=1e-13,atol=1e-15)
        assert change is None and row['trial_position_change'] is None or change is not None and np.isclose(change,row['trial_position_change'],rtol=1e-13,atol=1e-15)
        assert float(v.min())==row['minimum_represented'] and int((v<0).sum())==row['negative_represented']
        assert not row['accepted_iterate'] and row['new_forward_or_J_evaluations']==0
        context=row['backend_context']
        if context is not None:assert context['point_hash']==row['point_hash'] and context['mode']==1
        minima={g:float(v[ix].min()) for g,ix in zip(GROUPS,groups)}
        negative={g:int((v[ix]<0).sum()) for g,ix in zip(GROUPS,groups)}
        points.append(dict(index=row['index'],major=0 if context is None else context['major_iteration'],
            alpha=None if context is None else context['native_alpha'],objective=objective,norm2=norm2,
            policy_loss=row['policy_loss'],minimum=float(v.min()),negative=int((v<0).sum()),
            feasible=bool(np.all(v>=0)),feasible_except_upper=bool(np.all(np.delete(v,len(v)-2)>=0)),
            inside_upper_domain=bool(norm2<=1),trial_change=change,group_minima=minima,group_negative=negative))
        previous=u.copy()
    assert len(points)==cost['parameters']
    summary=next(x for x in read(SOURCE/'diagnostic_review.json')['cells'] if x['cell']==cell)
    assert len(points)==summary['observed_distinct_points']
    assert max(r['minimum'] for r in points)==summary['best_observed_minimum']
    assert sum(r['feasible'] for r in points)==summary['observed_feasible_points']
    s=read(SOURCE/'supervision'/f'{cell}.json')
    result=dict(**cost,first=points[0],last=points[-1],all_points=subset(points),
        original_upper_domain=subset([r for r in points if r['inside_upper_domain']]),
        target_linear_rho=rep['joint_correction']['target']['score'],
        parameter_per_iteration=cost['parameters']/cost['iterations'],J_per_iteration=cost['J']/cost['iterations'],
        observed_phase_seconds=s['seconds'],sampled_peak_working_set_bytes=s['sampled_peak_working_set_bytes'],
        accepted_iterates_reconstructed=False,policy_loss_reinferred=False,
        windows=[dict(major_interval=[lo,hi],**subset([r for r in points if lo<=r['major']<hi])) for lo,hi in WINDOWS])
    return result,points


def proposal(rows):
    successful=[r for r in rows if r['certificate_status']=='SAFE_CORRECTION']
    maxes={k:max(r[k] for r in successful) for k in ['iterations','parameters','J','solver_seconds','observed_phase_seconds']}
    diagnostic=read(BASE/'configs/mainline_convergence_cost_scientific_v1.json')
    old=read(BASE/'configs/mainline_full_coverage_scientific_v1.json')
    keys=['maxiter','max_parameter_evaluations','max_jacobian_evaluations','solver_seconds','cell_seconds',
        'execution_seconds_including_preparation','review_seconds','worker_memory_bytes','output_bytes']
    return dict(status='PROVISIONAL_EVIDENCE_BASED_PROPOSAL_NOT_EXECUTED',
        diagnostic_reference={k:diagnostic[k] for k in keys},
        diagnostic_reference_role='already tested protective envelope; not a sufficient convergence bound',
        cost_limited_validation_candidate={k:old[k] for k in keys},
        candidate_origin='reuse already executed 20/64/24 protections; preserves known 12 successes, not 18-cell sufficiency',
        observed_success_maxima=maxes,
        margins_vs_observed_success=dict(iteration_ratio=20/maxes['iterations'],parameter_ratio=64/maxes['parameters'],
            J_ratio=24/maxes['J'],solver_time_ratio=180/maxes['solver_seconds']),
        final_reliable_validation_budget=None,final_budget_reason='6 censored cells; algorithm feasibility and accepted-step progress unknown',
        original_safety_and_ftol_unchanged=True,adaptive_stopping_rule_adopted=False,
        additional_solver_experiment_started=False,
        immediate_action='archive-only constraint and numerical-path diagnosis; no unchanged whole-batch budget sweep',
        if_additional_needed=dict(scope='one prespecified difficult boundary for a prespecified causal question, without result-dependent selection',
            reference_caps=[100,1000,1000],higher_caps_authorized=False,
            repeat_known_successes_for_budget_diagnosis=False,
            accepted_iteration_logging_must_be_explicit=True,
            full_revalidation_required_after_solver_or_constraint_change=True),
        limitations=['No application latency/compute-cost target is provided; cannot choose an optimal operational time budget.',
            'Single-machine sampled memory and one runtime per cell are not portable deterministic guarantees.',
            'Changing a cap is a new prospective experiment, not a retroactive accepted-step or stop certificate.',
            'No saved solver internal state is bound for continuation; last observed trial is not a restart checkpoint.'])


def report(rows,budget,seconds):
    hard=[r for r in rows if r['kind']=='ITERATION_CENSORED']
    hs=sum(r['solver_seconds'] for r in hard);total=sum(r['solver_seconds'] for r in rows)
    lines=['# 现有轨迹分析与预算校准','',
        '**18个边界的3666个既有参数/约束位置只读核对完成；新增研究求解、前向和导数评价均为0。** 原实验仍为12/18安全纠错通过，6/18迭代截断；本分析不改变任何证书。','',
        f'六个困难点耗时合计{hs:.3f}秒，占求解时间{100*hs/total:.1f}%。全部未观测到满足所有表示约束的试探点；完整收敛成本与非线性可行性仍未知。','',
        '|困难边界|参数/J|原上半径内点数|除上范数外全部满足的点数|末点归一化范数平方|末点上范数余量|末点违规行数|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in hard:
        a=r['all_points'];last=r['last']
        lines.append(f"|{r['cell']}|{r['parameters']}/{r['J']}|{a['original_upper_domain_points']}|{a['feasible_except_upper_points']}|{last['norm2']:.6g}|{last['group_minima']['upper_norm']:.6g}|{last['negative']}|")
    lines+=['','**违规行数下降并不代表接近可行解。** 行动、风险、政策损失和范数约束的尺度不同；减少负行可能伴随更大的半径违规。分组轨迹和固定主迭代窗口见analysis.json与trial_points.json。','',
        '所有日志位置均为约束值请求的试探点。未记录已接受迭代标签，不能给出严格的停滞判定、接受步收敛率或后续迭代成本预测。原上半径内筛选只是对已有位置的分类，既不修改位置，也不截断更新。原范数内缩和最终精确存储门槛保持。','',
        '检查点0种子19的显式纠错单对线性需求约1.08×10⁻⁵，检查点3三个困难点分别约1.582、2.058、4.101。前者目标单对较容易不代表联合安全约束可行；后者提示固定见证在局部线性模型下超过原半径，不构成非线性无解证明。','',
        '|预算用途|迭代/参数评价/导数评价|时间保护|依据与限制|',
        '|---|---|---|---|',
        '|现有诊断参照|100/1000/1000|求解7200秒，阶段7500秒|已完成覆盖；6点仍截断，不再原样重跑或自动加大|',
        '|当前方法的成本受限验证候选|20/64/24|求解180秒，阶段300秒|引用已执行预算；已知12点足够，不保证18点通过，不是部署预算|',
        '|最终整体可靠纠错验证|尚不能确定|尚不能确定|必须先解决6个困难点，再冻结预算并验证18/18|','',
        f"成功点实测最大值：{budget['observed_success_maxima']['iterations']}次迭代、{budget['observed_success_maxima']['parameters']}次参数评价、{budget['observed_success_maxima']['J']}次导数评价、{budget['observed_success_maxima']['solver_seconds']:.3f}秒求解。20/64/24相对于这些最大值约留1.82/4.92/2.18倍余量；余量是历史配置与本次观测的比较，不是统计保证或理论最优。",'',
        '参数评价与迭代成本耦合，困难点平均每迭代4.17～8.47次参数评价，导数评价约每迭代1次。若提高迭代预算，必须重新考虑参数/导数/时间/输出保护，不能用本轮平均比例作为未来最坏界。1000次导数评价本轮未接近触发，其充分性未被测试。','',
        '现有采样求解内存峰值约1517MiB，诊断配置3GiB和历史配置2GiB均高于本轮观测。全部轨迹输出随参数评价增加，本轮监督结束输出约487MiB，历史512MiB已较接近；历史配置仅作为已执行候选，不能保证新增轨迹容量。不因调整预算放宽完整性检查。','',
        '**下一步不开展原样预算扩张试验。** 优先核对约束尺度、范数域外试探与风险/行动保护的权衡，以及固定见证的保守性。仅当明确的因果问题无法由存档回答时，才预先选择一个困难边界开展有预算的针对性实验；当前没有自动触发追加求解。','',
        '最终预算仍需要应用容许时延/计算成本或预先明确的研究资源目标。不得用成功样本筛选后的最大值证明整个问题族可靠，也不得用未收敛样本证明不可行。若修改求解方法或约束构造，最终必须重新验证全部18点；仅做预算诊断时无需重复12个已通过点。','',
        f'本次只读分析及绑定核对耗时{seconds:.3f}秒；原训练、提交、checkpoint、G8、四项收益及8C-5/V3仍保持关闭。','']
    return '\n'.join(lines)


def main():
    if OUT.exists():raise FileExistsError('one additive read-only registration')
    begin=monotonic();end=begin+600
    pm=PARENT/'delivery_manifest.json';m=read(pm);verify(m['bindings'],m['external']);deadline(end)
    files=[Path(__file__),PROTO,pm]
    entry=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        authorization='用户：按建议顺序推进；优先只读轨迹分析和预算校准',new_solver_calls=0,
        new_forward_or_J_evaluations=0,readonly_seconds=600)
    write_at(OUT,'entry.json',entry)
    try:
        assert read(SOURCE/'decision.json')['status']=='CONVERGENCE_COST_TRIAL_CLOSED'
        write_at(OUT,'controls.json',controls())
        rows=[];all_points={}
        for cost in read(SOURCE/'costs.json')['cells']:
            row,points=analyze_cell(cost,end);rows.append(row);all_points[row['cell']]=points
            print(dict(cell=row['cell'],points=len(points),feasible=row['all_points']['represented_feasible_points'],
                upper_domain=row['all_points']['original_upper_domain_points'],except_upper=row['all_points']['feasible_except_upper_points']),flush=True)
        assert len(rows)==18 and sum(len(v) for v in all_points.values())==3666
        budget=proposal(rows);write_at(OUT,'budget_proposal.json',budget)
        write_at(OUT,'analysis.json',dict(cells=rows,total_existing_points=3666,accepted_iterates_known=False,
            new_solver_calls=0,new_forward_or_J_evaluations=0))
        write_at(OUT,'trial_points.json',all_points)
        verify(entry['bindings'],entry['external']);deadline(end)
        elapsed=monotonic()-begin
        (OUT/'RESULTS.md').write_text(report(rows,budget,elapsed),encoding='utf-8')
        write_at(OUT,'decision.json',dict(status='READ_ONLY_TRAJECTORY_BUDGET_CALIBRATION_CLOSED',reviewed_cells=18,
            reviewed_existing_points=3666,new_solver_calls=0,new_forward_or_J_evaluations=0,
            final_sufficient_budget_known=False,additional_experiment_started=False,seconds=elapsed))
    except Exception as exc:
        write_at(OUT,'failure.json',dict(type=type(exc).__name__,message=str(exc),new_solver_calls=0));raise
    finally:
        files=sorted(p for p in OUT.rglob('*') if p.is_file())
        write_at(OUT,'delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
            external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external'])
    print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()

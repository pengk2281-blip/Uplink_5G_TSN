"""Read-only interpretation of a closed all18 diagnostic trial."""
import json
from collections import Counter
from pathlib import Path
from time import monotonic
import numpy as np
from .mainline_full_coverage_trial_v1.common import ROOT,BASE,RUN,read,sha,verify,write_at,seal,settings,deadline

OUT=BASE/'artifacts/mainline_full_coverage_interpretation_v1'
PROTO=BASE/'docs/MAINLINE_FULL_COVERAGE_INTERPRETATION_V1_PROTOCOL.md'

def labels(plan,setup):
    w,e,h=(setup[k] for k in ('witness','expected','high'))
    n=w+e+h+3;assert n==setup['constraints']
    ids=np.asarray(plan['retained_row_ids'],dtype=np.int64)
    assert len(ids)==plan['represented_rows'] and len(set(ids.tolist()))==len(ids)
    result=[]
    for i in ids:
        assert 0<=i<n
        result.append('witness' if i<w else 'expected_risk' if i<w+e else 'high_risk' if i<w+e+h
            else ('policy_loss','upper_norm','lower_norm')[i-(n-3)])
    return np.asarray(result)

def main():
    if OUT.exists():raise FileExistsError('one read-only interpretation; no overwrite')
    start=monotonic();end=start+600
    parent=RUN/'delivery_manifest.json';m=read(parent);verify(m['bindings'],m['external'])
    decision=read(RUN/'decision.json');assert decision['full_coverage_diagnostic_completed'] and decision['attempted']==18
    assert read(RUN/'diagnostic_review.json')['passed'] and read(RUN/'budget_review.json')['passed']
    constructor=ROOT/'r20_6g_tsn/research/mainline_behavior_repair_trial_v1/constructor.py'
    code=constructor.read_text(encoding='utf-8')
    assert "objective=lambda u:.5*float(np.dot(u-self.start,u-self.start))" in code
    assert "safe=[j for j in legal if r[j]<=r[a]]" in code
    assert "if j not in safe:self.witness.append((k,q,j))" in code
    files=[parent,Path(__file__).resolve(),PROTO]
    entry=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        stage='READ_ONLY_FULL_COVERAGE_INTERPRETATION',new_solver_calls=0,new_policy_or_J_evaluations=0,
        source_trial=RUN.relative_to(ROOT).as_posix(),training_permission=False)
    write_at(OUT,'entry.json',entry)
    ex=read(RUN/'execution.json');budget=read(RUN/'budget_review.json');diag=read(RUN/'diagnostic_review.json')
    assert ex['all_cells_attempted'] and len(set(ex['attempted']))==18
    summary=[];tol=10*settings()['ftol']
    for cell in ex['attempted']:
        deadline(end);b=next(r for r in budget['cells'] if r['cell']==cell)
        d=next(r for r in diag['cells'] if r['cell']==cell)
        row=dict(cell=cell,classification=b['classification'],certificate_status=b['certificate_status'],
            major=d['last_major_iteration'],observed_points=d['observed_distinct_points'],counts=b['counts'])
        path=RUN/'observations'/f'{cell}.jsonl';raw=path.read_bytes() if path.exists() else b''
        records=[json.loads(v) for v in raw.split(b'\n')[:-1]]
        assert len(records)==d['observed_distinct_points']
        if records:
            groups=labels(read(RUN/'representation'/f'{cell}.json'),read(RUN/'setup'/f'{cell}.json'))
            trajectories=[]
            for record in records:
                deadline(end)
                with np.load(RUN/record['array_file'],allow_pickle=False) as z:u=z['u'];v=z['represented']
                assert sha(RUN/record['array_file'])==m['bindings'][(RUN/record['array_file']).relative_to(ROOT).as_posix()]
                assert v.shape==groups.shape and u.shape==(2305,)
                parts={}
                for name in sorted(set(groups.tolist())):
                    a=v[groups==name]
                    parts[name]=dict(rows=len(a),minimum=float(a.min()),negative=int(np.count_nonzero(a<0)),
                        below_solver_allowance=int(np.count_nonzero(a < -tol)))
                trajectories.append(dict(index=record['index'],backend_context=record['backend_context'],
                    groups=parts,objective=record['objective'],policy_loss=record['policy_loss'],
                    u_norm=float(np.sqrt(np.sum(u*u))),trial_position_change=record['trial_position_change']))
            major_counts=Counter(str(r['backend_context']['major_iteration']) if r['backend_context'] else 'initial' for r in records)
            row.update(first=trajectories[0],last=trajectories[-1],distinct_points_by_major=dict(major_counts),
                largest_points_in_one_major=max(major_counts.values()),
                solver_allowance_observed_points=sum(all(q['below_solver_allowance']==0 for q in r['groups'].values()) for r in trajectories),
                strict_observed_feasible_points=d['observed_feasible_points'],
                smallest_returned_alpha=min((r['backend_context']['native_alpha'] for r in records if r['backend_context'] and r['backend_context']['native_alpha'] is not None),default=None))
            write_at(OUT,'trajectories/'+cell+'.json',dict(cell=cell,rows=trajectories,accepted_iterates='UNKNOWN',
                feasibility_allowance=tol,allowance_not_a_final_certificate=True,new_numerical_oracle_calls=0))
        summary.append(row)
    failures=[r for r in summary if r['certificate_status'] not in ('SAFE_CORRECTION','SAFE_PROGRESS')]
    lacking_correction=[r for r in summary if r['certificate_status']!='SAFE_CORRECTION']
    progress=[r for r in summary if r['certificate_status']=='SAFE_PROGRESS']
    write_at(OUT,'analysis.json',dict(passed=True,cells=summary,attempted=18,failed_certificates=len(failures),
        correction_certificates=18-len(lacking_correction),progress_without_correction=len(progress),
        without_correction=len(lacking_correction),
        without_correction_by_seed=dict(Counter(r['cell'].split('_')[1] for r in lacking_correction)),
        without_correction_by_checkpoint=dict(Counter(r['cell'].split('_')[2] for r in lacking_correction)),
        objective_formula='0.5 * ||u - original_normalized_Adam_step||^2',
        witness_scope='prevent choices worse than the original greedy action; no compulsory correction margin',
        implementation_source=constructor.relative_to(ROOT).as_posix(),
        failures_by_seed=dict(Counter(r['cell'].split('_')[1] for r in failures)),
        failures_by_checkpoint=dict(Counter(r['cell'].split('_')[2] for r in failures)),
        failures_by_variant=dict(Counter(r['cell'].split('_')[0] for r in failures)),
        new_solver_calls=0,new_policy_or_J_evaluations=0,allowance_not_a_final_certificate=True,
        accepted_iterate_sequence='UNKNOWN',global_feasibility='UNKNOWN'))
    lines=['# 全覆盖诊断的分组解释','',
        f"**全部18边界已测；SAFE_CORRECTION={18-len(lacking_correction)}，SAFE_PROGRESS={len(progress)}，未取得完整安全证书={len(failures)}。** 本报告只处理封存数组，不运行求解器、模型或梯度。",'',
        f"失败按种子：{dict(Counter(r['cell'].split('_')[1] for r in failures))}；按检查点：{dict(Counter(r['cell'].split('_')[2] for r in failures))}；按方法：{dict(Counter(r['cell'].split('_')[0] for r in failures))}。",'',
        '约束按原冻结行顺序区分为行动见证、期望风险、高风险、策略损失和范数上下界。表中数值为最后一个完整试探点，可能未被接受。风险和见证包含原固定内缩保护，不能直接当作实际部署风险变化。','',
        f"未达到纠错证书的边界共{len(lacking_correction)}个，按检查点：{dict(Counter(r['cell'].split('_')[2] for r in lacking_correction))}。SAFE_PROGRESS只证明原有限安全门槛下风险改善，不能替代离散动作纠错。已经正常收敛的SAFE_PROGRESS不属于预算截断，增加最大迭代数不保证改变同一收敛候选。",'',
        '代码机制：连续求解目标为0.5×||u−原归一化Adam提议||²；行动见证保护相较旧greedy动作更差的选择，没有强制将错误动作改为教师正确动作的约束。因此风险概率改善而离散动作不变，与当前目标设置相容。该解释不证明纠错点一定存在；半径限制及全状态安全约束下的纠错可行性仍需单独验证。','',
        '|边界|停止/返回分类|证书|最后主迭代|不同评价点|最后风险最小值|最后见证最小值|最后参数范数|','|---|---|---|---:|---:|---|---|---|']
    for row in summary:
        groups=row.get('last',{}).get('groups',{})
        risks=[groups[k]['minimum'] for k in ('expected_risk','high_risk') if k in groups]
        risk=f'{min(risks):.6g}' if risks else '未知'
        witness=f"{groups['witness']['minimum']:.6g}" if 'witness' in groups else '未知'
        norm=f"{row['last']['u_norm']:.9g}" if 'last' in row else '未知'
        lines.append(f"|{row['cell']}|{row['classification']}|{row['certificate_status']}|{row['major']}|{row['observed_points']}|{risk}|{witness}|{norm}|")
    lines.extend(['','负值不都表示同一严重程度：风险值接近零可能来自保护边界，范数负松弛则对应试探点越界。报告额外计数低于−10×ftol的行，帮助区分求解器允许量级内的残差；该统计不能放宽原最终安全门槛。','',
        '次数上限触发说明本轮搜索未在冻结预算内得到可认证候选，不能证明问题不可行，也不能证明加倍预算就会收敛。某次主迭代试探点较多支持线搜索成本偏高这一观察；已接受步骤、全局可行性和更大预算所需次数仍未知。',''])
    for row in failures:
        if 'last' not in row:continue
        lines.append(f"{row['cell']}：主迭代{row['major']}，评价点{row['observed_points']}，同一主迭代最多{row['largest_points_in_one_major']}个不同位置，最小已返回alpha={row['smallest_returned_alpha']}，最后相邻位置距离={row['last']['trial_position_change']}；分组最小值与轨迹见对应JSON。\n")
    (OUT/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_at(OUT,'decision.json',dict(status='READ_ONLY_FULL_COVERAGE_INTERPRETATION_PASSED',attempted=18,
        failed_certificates=len(failures),without_correction=len(lacking_correction),
        parent_reliable_correction=decision['reliable_correction_verified'],training_permission=False))
    verify(entry['bindings'],entry['external']);deadline(end);seal(OUT,entry)
    sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external'])
    print(dict(status='READ_ONLY_FULL_COVERAGE_INTERPRETATION_PASSED',attempted=18,failed=len(failures)),flush=True)

if __name__=='__main__':main()

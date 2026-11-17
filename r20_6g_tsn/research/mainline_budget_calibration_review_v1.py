"""Independent exact binary64 norm classification of existing trial positions."""
from pathlib import Path
from time import monotonic
import numpy as np
from .mainline_behavior_repair_timed_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,deadline

PARENT=BASE/'artifacts/mainline_budget_calibration_v1'
SOURCE=BASE/'artifacts/mainline_convergence_cost_trial_v1_1'
OUT=BASE/'artifacts/mainline_budget_calibration_review_v1'
PROTO=BASE/'docs/MAINLINE_BUDGET_CALIBRATION_REVIEW_V1_PROTOCOL.md'


def exact_norm2(u):
    # Every binary64 denominator is a power of two; integer shifts give exact sums.
    ratios=[float(x).as_integer_ratio() for x in u]
    powers=[d.bit_length()-1 for n,d in ratios]
    assert all(d==1<<e for (n,d),e in zip(ratios,powers))
    emax=max(powers)
    numerator=sum((n*n)<<(2*(emax-e)) for (n,d),e in zip(ratios,powers))
    denominator=1<<(2*emax)
    return numerator,denominator


def main():
    if OUT.exists():raise FileExistsError('preserve additive exact review')
    begin=monotonic();end=begin+300
    manifest=PARENT/'delivery_manifest.json';m=read(manifest);verify(m['bindings'],m['external']);deadline(end)
    entry=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in [Path(__file__),PROTO,manifest]}},
        external=m['external'],authorization='按建议顺序推进，现有轨迹精确边界核对',new_solver_calls=0)
    write_at(OUT,'entry.json',entry)
    try:
        for u,inside in [(np.array([1.,0.]),True),(np.array([.5,.5]),True),
                         (np.array([np.nextafter(1.,np.inf)]),False)]:
            n,d=exact_norm2(u);assert (n<=d)==inside
        counterexample=np.array([1.,2.**-27]);n,d=exact_norm2(counterexample)
        assert float(np.sum(counterexample*counterexample))==1 and n>d
        write_at(OUT,'controls.json',dict(passed=True,checks=4,
            floating_reduction_can_hide_exact_overshoot=True,new_solver_calls=0))
        points=read(PARENT/'trial_points.json');rows=read(PARENT/'analysis.json')['cells'];result=[]
        for row in rows:
            cell=row['cell'];inside=[];changed=[];noninitial=[];exact_last=None
            for point in points[cell]:
                deadline(end);index=point['index']
                with np.load(SOURCE/'diagnostic_arrays'/cell/f'point{index:03d}.npz',allow_pickle=False) as z:u=z['u']
                n,d=exact_norm2(u);ok=n<=d
                if ok:inside.append(index)
                if ok!=point['inside_upper_domain']:changed.append(dict(index=index,float_classification=point['inside_upper_domain'],exact_classification=ok))
                if index>1:noninitial.append(n/d)
                exact_last=f'{n}/{d}'
            result.append(dict(cell=cell,kind=row['kind'],parameters=row['parameters'],
                exact_upper_domain_points=len(inside),exact_upper_domain_indices=inside,
                exact_upper_domain_noninitial_points=sum(i>1 for i in inside),
                float_upper_domain_points=row['all_points']['original_upper_domain_points'],
                classification_differences=changed,
                minimum_noninitial_exact_norm2_rounded=min(noninitial),
                last_exact_norm2=exact_last,last_exact_norm2_rounded=n/d,
                strict_represented_feasible_points=row['all_points']['represented_feasible_points'],
                last_group_minima=row['last']['group_minima'],
                all_arrays_bound_by_parent_manifest=True))
        hard=[r for r in result if r['kind']=='ITERATION_CENSORED']
        assert len(hard)==6 and all(r['exact_upper_domain_noninitial_points']==0 for r in hard)
        assert all(r['strict_represented_feasible_points']==0 for r in result)
        write_at(OUT,'exact_review.json',dict(passed=True,cells=result,existing_positions=3666,
            new_solver_calls=0,new_forward_or_J_evaluations=0,
            exact_sum_of_stored_normalized_vector_squares=True,
            final_stored_parameter_certificate_not_replaced=True))
        lines=['# 预算校准结论与精确边界复核','',
            '**18个边界、3666个既有位置完成只读轨迹分析和精确归一化范数复核；新增求解、模型前向和导数评价均为0。** 原实验仍为12/18安全纠错通过，6/18达到100次迭代上限。','',
            '**6个困难点的全部非初始试探向量都超过原归一化范数上界。** 这给出明确的路径诊断证据：既有搜索没有产生半径内的后续试探点，而非仅由评价次数过小造成停止。它不证明原半径下不存在其他可行路径或可行解。','',
            '|困难边界|非初始试探点数|其中精确范数内点数|非初始最小范数平方|末点范数平方|',
            '|---|---:|---:|---:|---:|']
        for r in hard:
            lines.append(f"|{r['cell']}|{r['parameters']-1}|{r['exact_upper_domain_noninitial_points']}|{r['minimum_noninitial_exact_norm2_rounded']:.6g}|{r['last_exact_norm2_rounded']:.6g}|")
        differences=sum(len(r['classification_differences']) for r in result)
        lines+=['',f'原浮点分类与本次精确分类共{differences}处差异，位置明细见exact_review.json。原校准报告的“上半径内点数”是浮点归约观测，应以本补充的精确分类阅读。归一化u的精确范数不等同于最终theta实际存储位移范数；后者仍以原全量证书为准。','',
            '**严格表示约束统计不替代安全证书。** 所有18条轨迹的“全部表示行严格非负点数”均为0，但其中12个候选通过原求解容差、完整代理与最终stored独立安全检查。不能把严格非负点数0解释为18点都不安全，也不能以数值容差容许6点的大范数违规。','',
            '检查点0三个困难点的末点显式纠错余量已为正，期望/高风险约束仍有负行，上范数仍明显违规；检查点3三个困难点的末点纠错与风险余量均仍为负。政策损失末点余量为正。由此应分开研究联合约束与求解路径，不能统一归因于政策目标或迭代次数。','',
            '固定窗口显示：部分点后期的最佳上范数余量改善很小，B5种子7检查点3的试探范数范围则继续恶化。这些是试探点窗口的观察，不是已接受迭代的严格停滞证明；不采用新的自动提前停止规则。','',
            '|用途|预算建议|解释|','|---|---|---|',
            '|诊断参照|保留100/1000/1000及原诊断保护|覆盖已完成；不原样重跑，不自动增加|',
            '|当前方法的成本受限验证候选|20/64/24，求解180秒、阶段300秒|已执行预算与12个成功点实测有依据；不是18点充分预算或部署要求|',
            '|整体可靠纠错的正式预算|暂不确定|先解决6个困难边界，再冻结预算并全量验证|','',
            '预算细节见../mainline_budget_calibration_v1/budget_proposal.json。成功点最多11次迭代、13次参数评价、11次导数评价、57.797秒。没有证据支持为全部边界统一投入更高预算；也没有证据证明更高预算无意义。最终部署时限还需要应用允许的时延和算力目标。','',
            '**当前不启动追加求解。** 优先从现有构造器、原存档和后端记录分析范数域外搜索与约束尺度/可行性；若确需新增数据，先明确因果问题并预先选择一个困难点，不重复12个已通过点。方法变化后仍须重新验证全部18点。','',
            '未保存可绑定的完整求解器状态，也没有已接受迭代标签。不能把末次试探向量当作可恢复的续跑位置；追加完整成本未知不要求无条件重复求解。训练、实际提交、checkpoint、G8和四项收益仍保持关闭。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
        verify(entry['bindings'],entry['external']);deadline(end)
        write_at(OUT,'decision.json',dict(status='EXACT_ARCHIVED_NORM_BUDGET_REVIEW_CLOSED',cells=18,existing_positions=3666,
            hard_noninitial_upper_domain_points=0,new_solver_calls=0,new_forward_or_J_evaluations=0,
            float_classification_differences=differences,additional_experiment_started=False,seconds=monotonic()-begin))
    except Exception as exc:
        write_at(OUT,'failure.json',dict(type=type(exc).__name__,message=str(exc)));raise
    finally:
        files=sorted(p for p in OUT.rglob('*') if p.is_file())
        write_at(OUT,'delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
            external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external'])
    print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()

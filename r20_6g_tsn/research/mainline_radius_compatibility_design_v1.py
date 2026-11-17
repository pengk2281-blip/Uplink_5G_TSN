"""Bind the concrete next diagnostic design without running a solver."""
from pathlib import Path
from time import monotonic
from fractions import Fraction as F
import math,json
from .mainline_safe_witness_trial_v1.common import ROOT,BASE,RUN,read,sha,verify,write_at,seal,deadline,settings

OUT=BASE/'artifacts/mainline_radius_compatibility_design_v1'
PARENT=BASE/'artifacts/mainline_observation_order_audit_v1'
SCAN=BASE/'artifacts/mainline_joint_conflict_diagnostic_v1'
PROOF=BASE/'artifacts/mainline_pair_curvature_bound_v1'
PROTO=BASE/'docs/MAINLINE_RADIUS_COMPATIBILITY_DESIGN_V1.md'
CELLS=['B4_seed7_cp3','B5_seed42_cp3','B5_seed7_cp3']


def main():
    if OUT.exists():raise FileExistsError('one design-only registration')
    begin=monotonic();end=begin+300;m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['fixed_original_goals_order_blocked']==0
    files=[Path(__file__),PROTO,PARENT/'delivery_manifest.json']
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        stage='DESIGN_ONLY_NOT_NUMERIC_EXECUTION',new_solver_or_model_or_derivative_calls=0,original_acceptance_changed=False)
    write_at(OUT,'entry.json',e)
    try:
        scan=read(SCAN/'analysis.json')['cells'];candidate=read(SCAN/'all_optimal_candidates.json');cases=[];pairs=0
        for cell in CELLS:
            deadline(end)
            by={(r['global_index'],r['q']):r for r in candidate[cell]}
            # Complete the exact check that the earlier bound used only the
            # preregistered worst linear pair, not a result-selected pair.
            for line in (PROOF/'bounds'/f'{cell}.jsonl').read_text(encoding='utf-8').splitlines():
                r=json.loads(line);old=by[r['global_index'],r['q']]
                wanted=max(old['pair_bounds'],key=lambda p:(float('inf') if p['effective_rho'] is None else p['effective_rho'],-p['action']))
                assert r['j']==wanted['action'];pairs+=1
            old=next(r for r in scan if r['cell']==cell);rho=old['old_target_effective_rho'];k=2**math.ceil(math.log2(max(1.,rho)))
            assert k in [2,4,8]
            plan=read(RUN/'representation'/f'{cell}.json');radius=plan['norm_reserve']['radius'];q=F(plan['norm_reserve']['exact_delta_squared'])
            cases.append(dict(cell=cell,old_first_order_demand=rho,diagnostic_upper_factor=k,
                original_nominal_upper_radius=radius,diagnostic_nominal_upper_radius=k*radius,
                exact_original_lower_squared=str(q/400),exact_original_upper_squared=str(q),exact_diagnostic_upper_squared=str(k*k*q),
                normalized_original_lower_squared=.0025/(k*k),fixed_original_target=plan['joint_correction']['target'],
                initializer='original cached restoration u divided by k; same physical theta',
                objective_reference='original Adam delta, not scaled delta',original_certificate_radius_not_changed=True))
        assert [r['diagnostic_upper_factor'] for r in cases]==[2,4,8] and pairs==4135
        cfg=settings();write_at(OUT,'proposal.json',dict(status='DESIGN_ONLY_NOT_EXECUTED',cases=cases,
            per_cell_shared_caps=[cfg['maxiter'],cfg['max_parameter_evaluations'],cfg['max_jacobian_evaluations']],
            scalar_objective_cap=1000,original_scientific_settings=cfg,
            required_preflight=['normalized domain forwarding','original physical norm lower bound retained','same initial physical theta bitwise',
                'distance objective references original Adam','original norm certificate rejects outside original radius','non-norm guards retained','shared counters retained'],
            original_acceptance_changed=False,numeric_executed=False,training_permission=False,new_solver_or_model_or_derivative_calls=0))
        write_at(OUT,'preregistered_pair_selection_review.json',dict(passed=True,pairs=4135,worst_old_linear_pair_choice_verified=True,new_numeric_calls=0))
        lines=['# 下一轮位移范围兼容性诊断设计','',
            '**尚未执行新数值试验，原通过标准不变。** 将诊断上限扩展与迭代预算明确分开，检查其他原保护能否同时成立。','',
            '|边界|原单对一阶需求|诊断上限因子|原名义上半径|诊断名义上半径|','|---|---:|---:|---:|---:|']
        for r in cases:lines.append(f"|{r['cell']}|{r['old_first_order_demand']:.9g}|{r['diagnostic_upper_factor']}|{r['original_nominal_upper_radius']:.9g}|{r['diagnostic_nominal_upper_radius']:.9g}|")
        lines+=['','因子是按冻结公式从现有一阶需求得到的诊断上限，不是最小可行半径或成功保证。保留原物理下限、原Adam提议及矩状态、原目标/风险/损失/H约束；每点一次，共享200/1000/1000，不多起点，不裁剪最终参数。','',
            '即使其他保护全部通过，只要超原范数，原证书仍拒绝；不得将诊断可行性改称原安全纠错通过。数值执行前必须完成独立预检。4135项原曲率记录的最难单对选择另已逐项复核，未事后挑选边。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(e['bindings'],e['external']);deadline(end)
        write_at(OUT,'decision.json',dict(status='RADIUS_COMPATIBILITY_DESIGN_CLOSED_NOT_EXECUTED',cases=3,factors=[2,4,8],
            original_acceptance_changed=False,new_solver_or_model_or_derivative_calls=0,numeric_executed=False,seconds=monotonic()-begin))
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),old_records_preserved=True));raise
    finally:seal(OUT,e)
    sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external']);print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()

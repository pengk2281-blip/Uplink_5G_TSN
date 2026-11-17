"""Paired finite certificates and exact norm rejection, no numerical search."""
from pathlib import Path
from fractions import Fraction as F
from time import monotonic
import numpy as np
from .mainline_joint_correction_trial_v1_1.common import ROOT,BASE,RUN,read,sha,verify,write_at,seal,deadline,cells
from .mainline_behavior_repair_design_v1.gate_spec import displacement_safe

OUT=BASE/'artifacts/mainline_joint_correction_interpretation_v1'
OLD=BASE/'artifacts/mainline_full_coverage_trial_v1'
PROTO=BASE/'docs/MAINLINE_JOINT_CORRECTION_INTERPRETATION_V1_PROTOCOL.md'


def main():
    if OUT.exists():raise FileExistsError('one interpretation, no overwrite')
    end=monotonic()+600;p=RUN/'delivery_manifest.json';m=read(p);verify(m['bindings'],m['external'])
    d=read(RUN/'decision.json');assert d['status']=='JOINT_CORRECTION_TRIAL_CLOSED' and d['attempted']==18
    entry=dict(bindings={**m['bindings'],**{f.relative_to(ROOT).as_posix():sha(f) for f in [p,PROTO,Path(__file__).resolve()]}},external=m['external'],
               stage='READ_ONLY_JOINT_CORRECTION_INTERPRETATION',new_model_J_or_solver_calls=0,training_permission=False)
    write_at(OUT,'entry.json',entry)
    now=read(RUN/'budget_review.json');before=read(OLD/'budget_review.json');rows=[];norms=[]
    for cell in cells():
        deadline(end);a=next(r for r in before['cells'] if r['cell']==cell);b=next(r for r in now['cells'] if r['cell']==cell)
        sel=read(RUN/'selection'/f'{cell}.json')['plan']['target']
        row=dict(cell=cell,old_status=a['certificate_status'],new_status=b['certificate_status'],classification=b['classification'],
                 selected_state=sel['global_index'],minimum_max_single_pair_linear_requirement=sel['score'],
                 fixed_witness_conservative=True,nonlinear_feasibility='UNKNOWN')
        if (RUN/'cells'/f'{cell}.json').exists():
            r=read(RUN/'cells'/f'{cell}.json');f=r['finite']
            row['corrected']=None if f is None else f['counts']['corrected'];row['entry_errors']=None if f is None else f['entry_errors']
        if b['certificate_status']=='REJECT_FULL_PROXY':
            with np.load(RUN/'screen'/f'{cell}.npz',allow_pickle=False) as z:vector=z['full_proxy'];u=z['raw_final_x']
            with np.load(RUN/'signed_runtime'/f'{cell}.npz',allow_pickle=False) as z:cached_u=z['cached_u']
            assert np.array_equal(u,cached_u) and read(RUN/'signed_runtime'/f'{cell}.json')['cache_is_final_x']
            with np.load(RUN/'signed'/f'{cell}.npz',allow_pickle=False) as z:theta=z['stored_parameters'];signed=z['full_signed']
            with np.load(BASE/'artifacts/mainline_boundary_attribution_v1/bundles'/f'{cell}.npz',allow_pickle=False) as z:old=z['theta_before'];delta=z['delta_predicted']
            ids=np.flatnonzero(vector<0).tolist();assert ids==[len(vector)-2]
            assert np.flatnonzero(signed<0).tolist()==ids
            actual=sum(((F(float(a))-F(float(b)))**2 for a,b in zip(theta,old)),F())
            original=sum((F(float(v))**2 for v in delta),F())
            check=displacement_safe(old.tolist(),theta.tolist(),delta.tolist());assert not check and actual>original
            # Different reduction: expand (theta_after-theta_before)^2 before summing.
            expanded=sum((F(float(a))**2+F(float(b))**2-2*F(float(a))*F(float(b)) for a,b in zip(theta,old)),F())
            assert expanded==actual
            norms.append(dict(cell=cell,only_negative_row='upper_norm',normalized_u_norm=float(np.linalg.norm(u)),
                              upper_norm_slack=float(vector[-2]),actual_squared_norm_excess=str(actual-original),
                              actual_to_original_squared_norm_ratio=str(actual/original),exact_original_norm_safe=False,
                              risk_and_target_signed_rows_nonnegative=True,accepted_certificate=False,
                              no_candidate_upgrade=True))
        rows.append(row)
    converted=[r for r in rows if r['old_status']=='SAFE_PROGRESS' and r['new_status']=='SAFE_CORRECTION']
    radius=[r for r in rows if r['cell'].endswith('cp3') and r['classification']=='PARAMETER_EVALUATION_CAP']
    assert len(converted)==3 and len(norms)==2 and len(radius)==3
    write_at(OUT,'analysis.json',dict(passed=True,cells=rows,norm_rejections=norms,progress_to_correction=converted,
                                    middle_checkpoint_count_limits=radius,old_correction=7,new_correction=10,
                                    old_finite_safe=15,new_finite_safe=10,old_results_not_merged=True,
                                    nonlinear_global_feasibility='UNKNOWN',new_model_J_or_solver_calls=0))
    lines=['# 联合目标的作用与剩余阻碍','',
           '**全18边界已测并独立封存，安全纠错由此前7/18变为本轮10/18；整体可靠纠错仍未通过。** 两轮独立登记，结果不合并。更严格目标下，有限安全覆盖由15/18变为10/18：缺少候选不代表已接纳了不安全更新。','',
           '**新增正证据是三个原零纠错边界取得安全纠错。** B4 seed42/19 checkpoint3和B6 seed7 checkpoint3各纠正1个原错误；原全部贪心、理想/二进制风险、H/mask、policy/value目标及精确范数条件通过。它证明这些有限边界存在原半径内的联合安全纠错点，不证明全部错误消除、其他边界可行或连续闭环可靠。','',
           '|边界|原证书|本轮证书|本轮纠错|原位置线性需求|','|---|---|---|---:|---:|']
    for r in rows:lines.append(f"|{r['cell']}|{r['old_status']}|{r['new_status']}|{r.get('corrected') if r.get('corrected') is not None else '无证书'}|{r['minimum_max_single_pair_linear_requirement']:.6g}|")
    lines.extend(['','剩余八个未通过边界分三类：','',
                  '- 检查点0种子19：B4/B6达到20次迭代，B5耗尽64次参数评价。没有候选；预算敏感性仍需另行验证。',
                  '- 检查点3的B4种子7、B5种子42/7：耗尽64次评价。其最小固定见证单对线性位移需求约1.582、2.058、4.101，超过原半径1。只增加次数不一定解决；该结果只排除对应原位置线性近似，不证明非线性不可行。',
                  '- 检查点3的B5种子19、B6种子42：raw solver成功，但完整代理仅范数上界为负，精确预测参数范数也确实超界，正确拒绝。此类失败与时间或次数耗尽不同。',''])
    for r in norms:lines.append(f"{r['cell']}：归一化位移{r['normalized_u_norm']:.16g}，上界松弛{r['upper_norm_slack']:.9g}；两套Fraction平方范数表达式一致，原上界不通过。\n")
    lines.extend(['','下一步优先修复求解器容忍与严格范数验收之间的差异：在求解内对范数上界预留余量，保持最终Fraction门槛，再做合成与实际有限验证。三个中期次数停止点应先检查原半径下的非线性可行性；三个初始种子19点另作预算敏感性。不要将所有失败统一归因为超时，也不按结果放宽验收。','',
                  '首登记v1的计数初始化错误已单独封存；v1.1从第一份状态声明两项新计数，原解码器不改。9项传递控制、30项入口控制及实际18边界日志核对通过，求解不重复。训练、40位置窗口、live提交、模型保存、环境重放、新O和held-out开发仍关闭。',''])
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    write_at(OUT,'decision.json',dict(status='READ_ONLY_JOINT_INTERPRETATION_PASSED',attempted=18,
                                    correction=10,new_zero_correction_boundaries_repaired=3,norm_rejections=2,
                                    reliable_correction_verified=False,training_permission=False))
    verify(entry['bindings'],entry['external']);deadline(end);seal(OUT,entry)
    v=read(OUT/'delivery_manifest.json');verify(v['bindings'],v['external']);print('READ_ONLY_JOINT_INTERPRETATION_PASSED',flush=True)


if __name__=='__main__':main()

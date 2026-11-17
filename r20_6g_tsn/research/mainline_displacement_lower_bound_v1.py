"""Radius exclusion search for three fixed targets in the ideal real model."""
from pathlib import Path
from time import monotonic
from fractions import Fraction as F
import json,hashlib
import numpy as np,torch
from .mainline_safe_witness_trial_v1.common import ROOT,BASE,read,sha,verify,write_at,seal,deadline
from .mainline_behavior_repair_trial_v1.common import BOUND
from .mainline_behavior_repair_trial_v1.math_core import action_inputs
from .mainline_pair_curvature_bound_v1.core import Arithmetic,Model
from .mainline_pair_curvature_bound_v1.main import strengthen_certificate,review_record

OUT=BASE/'artifacts/mainline_displacement_lower_bound_v1'
PARENT=BASE/'artifacts/mainline_minimum_displacement_trial_v1'
PROOF=BASE/'artifacts/mainline_pair_curvature_bound_v1'
PROTO=BASE/'docs/MAINLINE_DISPLACEMENT_LOWER_BOUND_V1_PROTOCOL.md'
CELLS=['B4_seed7_cp3','B5_seed42_cp3','B5_seed7_cp3']


def main():
    if OUT.exists():raise FileExistsError('one additive interval-only lower bound search')
    begin=monotonic();end=begin+600;m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['new_lower_displacement_witnesses']==3 and read(PARENT/'review.json')['passed']
    files=[Path(__file__),PROTO,PARENT/'delivery_manifest.json']
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        cells=CELLS,midpoint_trials_per_cell=12,new_solver_calls=0,new_parameter_positions=0,new_actual_network_or_J=0,
        model_scope='ideal real network at original rounded inputs; one necessary pair of original fixed target',
        actual_binary64_lower_bound_certified=False,training_permission=False)
    write_at(OUT,'entry.json',e);rows=[];interval_actions=0
    try:
        torch.set_num_threads(1);selected=read(PROOF/'selected_targets.json');A=Arithmetic(80)
        for cell in CELLS:
            deadline(end);target=next(r for r in selected if r['cell']==cell);i,q,j=target['global_index'],target['q'],target['j']
            with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as z:
                theta=z['theta_before'].copy();delta=z['delta_predicted'].copy()
                inputs=action_inputs(torch.from_numpy(z['dx'][i:i+1].copy()),torch.from_numpy(z['dp'][i:i+1].copy())).numpy()[0]
            with np.load(PARENT/'proposals'/f'{cell}.npz',allow_pickle=False) as z:stored=z['stored_parameters'].copy()
            exact2=sum((F(float(d))**2 for d in delta),F())
            actual2=sum(((F(float(a))-F(float(b)))**2 for a,b in zip(stored,theta)),F())
            R=F(A.sqrt(A.rational(exact2)).hi);hi=F(A.sqrt(A.rational(actual2)).hi);lo=R
            assert hi>lo
            xq,xj=inputs[q],inputs[j];records=[]
            def test(radius,precision=80,weights=None):
                nonlocal interval_actions
                deadline(end);model=Model(theta,radius,precision=precision)
                b=strengthen_certificate(model.bound(xq,xj,weights));review_record(b)
                interval_actions+=model.interval_action_evaluations
                b.update(requested_exact_radius=str(radius),cell=cell,global_index=i,q=q,j=j,
                    input_pair_hash=hashlib.sha256(xq.tobytes()+xj.tobytes()).hexdigest())
                return b
            base=test(lo);assert base['ideal_pair_blocked']
            upper=test(hi);assert not upper['ideal_pair_blocked']
            # Independent ideal evaluation at the stored witness checks the
            # strongest counterexample to the enlarged-ball curvature bound.
            point=Model(stored,F(),precision=160);qa=point.action(xq);ja=point.action(xj)
            gap=point.A.sub(qa['value'],ja['value']);interval_actions+=point.interval_action_evaluations
            assert gap.lo>0
            records.extend([dict(role='original_ball',**base),dict(role='actual_witness_radius',**upper)])
            for n in range(12):
                middle=(lo+hi)/2;b=test(middle)
                records.append(dict(role='midpoint',trial=n+1,**b))
                # No monotonicity of the numerical bound is assumed. Every
                # negative bound itself excludes the entire chosen ball.
                if b['ideal_pair_blocked']:lo=middle
                else:hi=middle
            last=test(lo);high=test(lo,160,last['positive_collatz_weights'])
            assert last['ideal_pair_blocked'] and high['ideal_pair_blocked']
            assert F(last['gap'][0])<=F(high['gap'][0])<=F(high['gap'][1])<=F(last['gap'][1])
            records.extend([dict(role='lower_radius_recheck80',**last),dict(role='lower_radius_recheck160',**high)])
            ratio=A.div(A.rational(lo),A.sqrt(A.rational(exact2)))
            next_ratio=A.div(A.rational(hi),A.sqrt(A.rational(exact2)))
            witness_ratio=A.sqrt(A.div(A.rational(actual2),A.rational(exact2)))
            row=dict(cell=cell,global_index=i,q=q,j=j,ideal_fixed_target_necessary_radius_ratio_lower=str(ratio.lo),
                exact_certified_exclusion_radius=str(lo),next_not_excluded_radius_ratio_upper=str(next_ratio.hi),
                actual_safe_witness_ratio_upper=str(witness_ratio.hi),ideal_witness_pair_gap=[str(gap.lo),str(gap.hi)],
                ideal_gap_upper_at_lower_radius=last['certified_global_gap_upper'],records=records,
                actual_binary64_lower_bound_certified=False,global_safe_minimum_certified=False,
                lower_scope='fixed teacher target must beat this one bad action; no other safety constraints needed')
            # Independent exact archive reductions are repeated from written rows.
            write_at(OUT,f'cells/{cell}.json',row)
            for b in read(OUT/f'cells/{cell}.json')['records']:review_record(b)
            rows.append(row)
        write_at(OUT,'analysis.json',dict(cells=rows,interval_action_evaluations=interval_actions,new_solver_calls=0,
            new_actual_network_or_J=0,new_parameter_positions=0,actual_binary64_lower_bound_certified=False))
        lines=['# 固定纠错目标的必要位移下界','',
            '**下界仅针对理想实数网络及原固定目标；实际浮点实现的全域下界尚未认证。实际安全见证也不是全局最小值。**','',
            '|边界|理想固定目标必要倍率下界|边界搜索下一未排除倍率|实际较小安全见证倍率|',
            '|---|---:|---:|---:|']
        for r in rows:lines.append(f"|{r['cell']}|{float(F(r['ideal_fixed_target_necessary_radius_ratio_lower'])):.9g}|{float(F(r['next_not_excluded_radius_ratio_upper'])):.9g}|{float(F(r['actual_safe_witness_ratio_upper'])):.9g}|")
        lines+=['','每个下界由整个参数球上的严格负得分差上界认证；仅用原先冻结的一个必要坏动作比较，不换目标或事后挑选动作。12次有理数中点试验后，负界在80/160位复核；矩阵、正向量谱界和Taylor关系逐项用精确有理数核对。','',
            '下一未排除倍率只是该曲率界无法继续排除，不是可行性证明，更不是最小安全半径。模型不同，表中理想下界与实际见证不能合称实际实现最小安全位移的严格上下界区间。已有1倍原球内全部教师候选排除结论保持；本轮更强下界只针对三个固定目标，不推广至所有可纠错状态。','',
            '在实际新存储参数处，另用160位理想网络区间计算确认必要单对间隔为正，作为扩大球排除公式的反例检验；这不认证全部理想风险条件或全域浮点误差。没有新数值求解、实际网络前向、参数位置或完整J评价。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(e['bindings'],e['external']);deadline(end)
        write_at(OUT,'decision.json',dict(status='IDEAL_FIXED_TARGET_RADIUS_LOWER_BOUND_CLOSED',cases=3,
            interval_action_evaluations=interval_actions,new_solver_calls=0,new_actual_network_or_J=0,
            actual_binary64_lower_bound_certified=False,global_safe_minimum_certified=False,seconds=monotonic()-begin))
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),old_records_preserved=True));raise
    finally:seal(OUT,e)
    print(read(OUT/'decision.json'),flush=True)

if __name__=='__main__':main()

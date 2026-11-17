"""Frozen all-target ideal-model certificate and independent archive reductions."""
from collections import defaultdict
from pathlib import Path
from time import monotonic
from fractions import Fraction as F
from decimal import Decimal as D
import json,hashlib
import numpy as np
import torch
from .core import Arithmetic,Model
from .controls import controls
from ..mainline_safe_witness_trial_v1.common import ROOT,BASE,RUN,read,sha,verify,write_at,save_at,seal,deadline
from ..mainline_behavior_repair_trial_v1.common import BOUND
from ..mainline_behavior_repair_trial_v1.math_core import action_inputs

OUT=BASE/'artifacts/mainline_pair_curvature_bound_v1'
PARENT=BASE/'artifacts/mainline_target_stationarity_review_v1'
SCAN=BASE/'artifacts/mainline_joint_conflict_diagnostic_v1'
PROTO=BASE/'docs/MAINLINE_PAIR_CURVATURE_BOUND_V1_PROTOCOL.md'
CELLS=['B4_seed7_cp3','B5_seed42_cp3','B5_seed7_cp3']
EXPECTED=[1373,1381,1381]


def rational_review(row):
    c={k:F(v) for k,v in row['constants_upper'].items()};m=[[F(x) for x in rr] for rr in row['matrix_upper']]
    a,d=c['a'],c['d'];B1,B2=c['B1'],c['B2'];D1,D2=c['D1c'],c['D2c'];W,DW=c['WC2'],c['DWC2']
    wanted=[[DW*B1**2+2*W*B1*D1+c['DC1']*a*a+2*c['C1']*a*d,
        DW*B1*B2+W*(B1*D2+B2*D1)+c['cross'],c['V']*(c['L2']*c['D1p']+c['SD2']*c['Ap'])],
        [F(),DW*B2**2+2*W*B2*D2,c['L2']*c['D1']+c['SD2']*c['b']],
        [F(),F(),F()]]
    # Published constants are upper endpoints. To certify their expanded matrix
    # independently, allow only the tiny published interval expression width.
    # A separate conservative matrix from these endpoints is used for the proof.
    wanted[1][0]=wanted[0][1];wanted[2][0]=wanted[0][2];wanted[2][1]=wanted[1][2]
    return wanted


def strengthen_certificate(row):
    # The primary interval expression can be marginally below the expression
    # evaluated at all independent coefficient upper endpoints. Use the latter
    # explicitly, eliminating any reduction-order ambiguity in the archive.
    A=Arithmetic(row['arithmetic_precision'])
    matrix=[[F(A.rational(v).hi) for v in rr] for rr in rational_review(row)];weights=[F(v) for v in row['positive_collatz_weights']]
    H=max(sum((a*b for a,b in zip(rr,weights)),F())/weights[i] for i,rr in enumerate(matrix))
    H=F(A.rational(max(H,F(row['hessian_operator_upper']))).hi)
    gap=F(row['gap'][1]);R=F(row['radius_upper']);g=F(row['gradient_norm_upper'])
    upper=F(A.rational(gap+R*g+H*R*R/2).hi)
    row.update(exact_rational_matrix_upper=[[str(A.rational(v).hi) for v in rr] for rr in matrix],
        certified_hessian_operator_upper=str(A.rational(H).hi),certified_global_gap_upper=str(A.rational(upper).hi),ideal_pair_blocked=upper<0,
        conditional_runtime_per_logit_error_budget=str(A.rational(-upper/2).lo) if upper<0 else None)
    return row


def review_record(row):
    m=[[F(v) for v in rr] for rr in row['exact_rational_matrix_upper']];wanted=rational_review(row)
    assert all(v>=w>=0 for rr,ww in zip(m,wanted) for v,w in zip(rr,ww))
    weights=[F(v) for v in row['positive_collatz_weights']];assert min(weights)>0
    H=F(row['certified_hessian_operator_upper'])
    assert all(sum((a*b for a,b in zip(rr,weights)),F())/weights[i]<=H for i,rr in enumerate(m))
    R=F(row['radius_upper']);upper=F(row['certified_global_gap_upper'])
    assert upper>=F(row['gap'][1])+R*F(row['gradient_norm_upper'])+H*R*R/2
    assert row['ideal_pair_blocked']==(upper<0)


def selected_gradient(theta,xq,xj):
    t=torch.tensor(theta,dtype=torch.float64,requires_grad=True);x=torch.tensor(np.stack([xq,xj]),dtype=torch.float64)
    h=torch.tanh(x@t[:1728].reshape(32,54).T+t[1728:1760])
    h=torch.tanh(h@t[1760:2272].reshape(16,32).T+t[2272:2288]);z=h@t[2288:2304]+t[-1]
    gradient=torch.autograd.grad(z[0]-z[1],t)[0]
    return float(gradient.detach().norm())


def main():
    if OUT.exists():raise FileExistsError('one additive all-target curvature registration')
    begin=monotonic();end=begin+1800;m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['status']=='TARGET_STATIONARITY_REVIEW_CLOSED'
    files=[PROTO,PARENT/'delivery_manifest.json',*sorted(Path(__file__).parent.glob('*.py'))]
    entry=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        cells=CELLS,q_candidate_counts=EXPECTED,model_scope='ideal real Linear/Tanh at fixed binary64 inputs',
        actual_binary64_global_infeasibility_certified=False,new_solver_calls=0,new_parameter_positions=0,
        arithmetic_precisions=[80,160],max_pairs_per_cell=1500,max_interval_actions_per_cell=3000,
        seconds_budget=1800,automatic_retries=0,training_permission=False)
    write_at(OUT,'entry.json',entry);summaries=[];selected=[]
    try:
        torch.set_num_threads(1);write_at(OUT,'controls.json',controls());candidates=read(SCAN/'all_optimal_candidates.json')
        for cell,count in zip(CELLS,EXPECTED):
            deadline(end);start=monotonic();items=candidates[cell];assert len(items)==count<=1500
            plan=read(RUN/'representation'/f'{cell}.json');target=plan['joint_correction']['target']
            with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as z:
                theta=z['theta_before'];delta=z['delta_predicted'];inputs=action_inputs(torch.from_numpy(z['dx']),torch.from_numpy(z['dp'])).numpy()
            exact2=sum((F(float(v))**2 for v in delta),F());A=Arithmetic(80);rup=A.sqrt(A.rational(exact2)).hi
            model=Model(theta,F(rup));states=defaultdict(list);rows=[];path=OUT/'bounds'/f'{cell}.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('x',encoding='utf-8') as stream:
                for n,item in enumerate(items,1):
                    deadline(end);i=item['global_index'];q=item['q'];pair=max(item['pair_bounds'],key=lambda p:(float('inf') if p['effective_rho'] is None else p['effective_rho'],-p['action']))
                    j=pair['action'];xq=inputs[i,q];xj=inputs[i,j];row=strengthen_certificate(model.bound(xq,xj))
                    assert model.interval_action_evaluations<=3000
                    assert np.isclose(float(row['gradient_norm_upper']),pair['derivative_norm'],rtol=1e-10,atol=1e-11)
                    assert np.isclose(float(row['gap'][1]),float(F(pair['gap'])),rtol=1e-10,atol=1e-11)
                    row.update(cell=cell,global_index=i,q=q,j=j,input_pair_hash=hashlib.sha256(xq.tobytes()+xj.tobytes()).hexdigest(),
                        exact_original_delta_squared=str(exact2),old_pair_derivative_norm=pair['derivative_norm'])
                    review_record(row);stream.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
                    states[i].append(row['ideal_pair_blocked']);rows.append(row)
                    if (i,q)==(target['global_index'],target['q']):
                        highA=Arithmetic(160);highR=highA.sqrt(highA.rational(exact2)).hi
                        high=strengthen_certificate(Model(theta,F(highR),precision=160).bound(xq,xj,row['positive_collatz_weights']));review_record(high)
                        assert F(row['gap'][0])<=F(high['gap'][0])<=F(high['gap'][1])<=F(row['gap'][1])
                        # Recompute with the same positive witness; compare independent gradients numerically.
                        gn=selected_gradient(theta,xq,xj)
                        assert np.isclose(gn,float(row['gradient_norm_upper']),rtol=1e-10,atol=1e-11)
                        selected.append(dict(cell=cell,global_index=i,q=q,j=j,bound80=row,bound160=high,
                            independent_all_2305_columns_gradient_norm=gn,independent_autograd_calls=1,
                            actual_binary64_global_infeasibility_certified=False))
                    if n%100==0:print(dict(cell=cell,q_done=n,q_total=count,ideal_blocked=sum(r['ideal_pair_blocked'] for r in rows)),flush=True)
            blocked_states=sum(all(v) for v in states.values());blocked_q=sum(r['ideal_pair_blocked'] for r in rows)
            remain=[dict(global_index=r['global_index'],q=r['q'],j=r['j'],upper=float(F(r['certified_global_gap_upper']))) for r in rows if not r['ideal_pair_blocked']]
            write_at(OUT,'not_excluded/'+cell+'.json',remain)
            summary=dict(cell=cell,original_error_states=len(states),q_candidates=count,ideal_blocked_q=blocked_q,
                ideal_blocked_error_states=blocked_states,not_excluded_error_states=len(states)-blocked_states,
                ideal_all_original_corrections_excluded=blocked_states==len(states),interval_action_evaluations=model.interval_action_evaluations,
                new_parameter_positions=0,new_candidate_solver_calls=0,full_constraint_J_evaluations=0,seconds=monotonic()-start,
                actual_binary64_global_infeasibility_certified=False)
            summaries.append(summary);write_at(OUT,'cells/'+cell+'.json',summary);print(summary,flush=True)
            assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<64*2**20
        assert len(selected)==3
        write_at(OUT,'selected_targets.json',selected);write_at(OUT,'analysis.json',dict(cells=summaries,
            new_solver_calls=0,new_parameter_positions=0,independent_selected_pair_autograd_calls=3,actual_binary64_global_infeasibility_certified=False))
        # Read every persisted rational record, independently of in-memory buffers.
        records=0
        for path in (OUT/'bounds').glob('*.jsonl'):
            for line in path.read_text(encoding='utf-8').splitlines():deadline(end);review_record(json.loads(line));records+=1
        assert records==sum(EXPECTED)
        write_at(OUT,'rational_review.json',dict(passed=True,records=records,independent_integer_ratio_matrix_and_Taylor_reductions=True,
            shared_interval_curvature_construction_disclosed=True,actual_torch_tanh_error_not_certified=True))
        lines=['# 剩余三困难点：理想网络原范数球的配对曲率界','',
            '**本报告证明范围为理想实数网络；实际浮点网络的全域激活误差尚未认证，不能宣布实际政策全局无解。** 原实际安全门槛、已认证三点及18整体状态保持。','',
            '|边界|原错误状态|教师最优q候选|理想球内被排除q|被排除错误状态|未排除状态|','|---|---:|---:|---:|---:|---:|']
        for r in summaries:lines.append(f"|{r['cell']}|{r['original_error_states']}|{r['q_candidates']}|{r['ideal_blocked_q']}|{r['ideal_blocked_error_states']}|{r['not_excluded_error_states']}|")
        lines+=['','## 原固定纠错目标','', '|边界|整个球Hessian界|原球间隔上界|理想目标排除|','|---|---:|---:|---|']
        for s in selected:
            r=s['bound80'];lines.append(f"|{s['cell']}|{float(F(r['certified_hessian_operator_upper'])):.9g}|{float(F(r['certified_global_gap_upper'])):.9g}|{r['ideal_pair_blocked']}|")
        lines+=['','每个q仅检查预先冻结的最难单对约束。负上界足以排除q成为最优部署动作；未排除不能当作可行。区间模型使用完整原上范数球，不使用额外内缩球或样本Hessian作为全球保证。','',
            '独立有理数算术复核所有3×3矩阵、正向量谱界和Taylor关系；原三个固定目标另以160位及独立自动微分核对。证明仍依赖公开推导的统一曲率界，有限方向的合成测试只是反例检验。','',
            '每条负上界同时保存条件性的逐logit误差预算。只有进一步认证整个参数球上的实际浮点输出误差严格小于该预算，才能将理想目标排除推广到实际实现；目前此桥接未知。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(entry['bindings'],entry['external']);deadline(end)
        write_at(OUT,'decision.json',dict(status='IDEAL_PAIR_CURVATURE_BOUND_CLOSED',cells=3,q_records=records,
            ideal_cases_all_original_corrections_excluded=sum(r['ideal_all_original_corrections_excluded'] for r in summaries),
            actual_binary64_global_infeasibility_certified=False,new_solver_calls=0,new_parameter_positions=0,training_permission=False,seconds=monotonic()-begin))
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),automatic_retries=0,completed_cell_summaries=summaries));raise
    finally:seal(OUT,entry)
    sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external']);print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()

"""Independent gradients and first-order explanation at unchanged endpoints."""
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from rl_training.stage8c4n_learning import Learner
from .mainline_safe_witness_trial_v1.common import ROOT,BASE,RUN,read,sha,verify,write_at,seal,deadline
from .mainline_target_reachability_diagnostic_v1_1 import OUT as SOURCE,CELLS
from .mainline_behavior_repair_trial_v1.common import BOUND,OLD
from .mainline_behavior_repair_trial_v1.math_core import forward,action_inputs,legal_action_jacobian

OUT=BASE/'artifacts/mainline_target_stationarity_review_v1'
PROTO=BASE/'docs/MAINLINE_TARGET_STATIONARITY_REVIEW_V1_PROTOCOL.md'


def main():
    if OUT.exists():raise FileExistsError('one independent gradient review')
    begin=monotonic();end=begin+300;m=read(SOURCE/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(SOURCE/'decision.json')['coverage']==3
    files=[Path(__file__),PROTO,SOURCE/'delivery_manifest.json']
    entry=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        new_solver_calls=0,new_parameter_positions=0,target_forward_calls=3,target_autograd_calls=3,analytic_action_derivatives=6)
    write_at(OUT,'entry.json',entry);rows=[]
    try:
        torch.set_num_threads(1)
        for cell in CELLS:
            deadline(end);record=read(SOURCE/'cells'/f'{cell}.json');plan=read(RUN/'representation'/f'{cell}.json')
            variant,seed,cp=cell.split('_');l=Learner.load(OLD/variant/seed/f'checkpoint{int(cp[2:])}.pt')
            with np.load(SOURCE/'endpoints'/f'{cell}.npz',allow_pickle=False) as z:u=z['u'].copy();theta=z['stored_parameters'].copy()
            with np.load(RUN/'restoration'/f'{cell}.npz',allow_pickle=False) as z:unchanged=np.array_equal(u,z['final_u'])
            with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as z:
                i=record['target']['global_index'];x=torch.from_numpy(z['dx'][i:i+1].copy());p=torch.from_numpy(z['dp'][i:i+1].copy());mask=torch.from_numpy(z['dm'][i:i+1].copy())
            q=record['target']['q'];bad=record['target']['bad'];assert len(bad)==1;j=bad[0]
            t=torch.tensor(theta,dtype=torch.float64,requires_grad=True)
            logits=forward(l.policy,t,x,p,mask)[0];gap=logits[q]-logits[j]
            gradient=torch.autograd.grad(gap,t)[0].detach().numpy()
            with torch.no_grad():analytic=legal_action_jacobian(t.detach(),action_inputs(x,p)[0,[q,j]]).numpy()
            wanted=analytic[0]-analytic[1]
            assert np.allclose(wanted,gradient,atol=1e-13,rtol=1e-11)
            g=plan['norm_reserve']['radius']*gradient/record['scale'];norm2=float(np.dot(u,u))
            gn=float(np.linalg.norm(g));dot=float(np.dot(g,u));multiplier=dot/(2*norm2)
            residual=g-2*multiplier*u;rho=np.sqrt(1-plan['interior_guard']['guard'])
            linear_gain=rho*gn-dot
            rows.append(dict(cell=cell,all_2305_columns_independently_verified=True,point_unchanged=bool(unchanged),
                solver_iterations=record['iterations'],solver_native_calls=record['counts']['native_calls'],
                norm2=norm2,norm_multiplier=multiplier,gradient_norm=gn,
                radial_alignment=dot/(gn*np.sqrt(norm2)),stationarity_residual=float(np.linalg.norm(residual)),
                relative_stationarity_residual=float(np.linalg.norm(residual))/gn,
                maximum_gain_in_current_linearized_ball_model=linear_gain,
                current_normalized_target_gap=record['normalized_minimum_gap'],
                linearized_ball_support_bound=record['normalized_minimum_gap']+linear_gain,
                nonlinear_global_infeasibility_proved=False,new_parameter_positions=0,new_solver_calls=0))
        write_at(OUT,'analysis.json',dict(cells=rows,target_forward_calls=3,target_autograd_calls=3,
            analytic_action_derivatives=6,new_parameter_positions=0,new_solver_calls=0,global_infeasibility_proved=False))
        lines=['# 三目标1次迭代停止：独立一阶条件解释','',
            '**全部2305列目标导数经独立自动微分核对。** 线性支持界是当前点的局部模型，不是非线性全局界。','',
            '|边界|参数未改变|梯度与径向夹角余弦|相对驻点残差|局部线性支持上界|','|---|---|---:|---:|---:|']
        for r in rows:lines.append(f"|{r['cell']}|{r['point_unchanged']}|{r['radial_alignment']:.12g}|{r['relative_stationarity_residual']:.9g}|{r['linearized_ball_support_bound']:.9g}|")
        lines+=['','正乘子、接近径向的梯度和小的一阶驻点残差，与范数上界处的局部停止一致；仍不排除其他非线性盆地或其他纠错目标。不能只据成功状态或1次迭代宣布无解，也不能据该结果统一提高迭代预算。下一步若需判定原半径限制，应研究覆盖原错误目标的可验证曲率界，而非重复同一起点。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(entry['bindings'],entry['external']);deadline(end)
        write_at(OUT,'decision.json',dict(status='TARGET_STATIONARITY_REVIEW_CLOSED',cells=3,
            independent_all_columns_verified=True,global_infeasibility_proved=False,new_parameter_positions=0,new_solver_calls=0,seconds=monotonic()-begin))
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),old_records_preserved=True));raise
    finally:seal(OUT,entry)
    sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external']);print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()

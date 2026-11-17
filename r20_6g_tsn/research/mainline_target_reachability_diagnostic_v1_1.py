"""One relaxed target-only diagnostic for each remaining original hard cell."""
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from scipy.optimize import minimize
import scipy.optimize._slsqp_py as driver
from rl_training.stage8c4n_learning import Learner
from .mainline_safe_witness_trial_v1.common import ROOT,BASE,RUN,read,sha,verify,write_at,save_at,seal,deadline
from .mainline_behavior_repair_trial_v1.common import BOUND,OLD
from .mainline_behavior_repair_trial_v1.math_core import forward,flat,action_inputs,legal_action_jacobian
from .mainline_behavior_repair_trial_v1.worker import initial_counts
from .mainline_behavior_contract_review_20261008.common import load_metadata
from .mainline_behavior_repair_design_v1.gate_spec import displacement_safe
from .mainline_explicit_correction_target_audit_v1.spec import state,margins
from .mainline_zero_guard_adapter_v1.backend import kernel,check

OUT=BASE/'artifacts/mainline_target_reachability_diagnostic_v1_1'
PARENT=BASE/'artifacts/mainline_endpoint_gate_repair_v1'
PROTO=BASE/'docs/MAINLINE_TARGET_REACHABILITY_DIAGNOSTIC_V1_1_PROTOCOL.md'
CELLS=['B4_seed7_cp3','B5_seed42_cp3','B5_seed7_cp3']


def controls(native):
    theta=torch.linspace(-.1,.1,2305,dtype=torch.float64,requires_grad=True)
    x=torch.linspace(-1.,1.,108,dtype=torch.float64).reshape(2,54)
    a=torch.tanh(x@theta[:1728].reshape(32,54).T+theta[1728:1760])
    b=torch.tanh(a@theta[1760:2272].reshape(16,32).T+theta[2272:2288])
    outputs=b@theta[2288:2304]+theta[-1]
    j=torch.stack([torch.autograd.grad(v,theta,retain_graph=True)[0] for v in outputs])
    assert torch.allclose(j,legal_action_jacobian(theta.detach(),x),atol=1e-13,rtol=1e-12)
    cases=[]
    for target in [.2,2.]:
        def fun(z):return np.array([z[0]-target-z[-1],1-2e-8-np.dot(z[:2],z[:2]),np.dot(z[:2],z[:2])-.0025])
        def jac(z):return np.array([[1.,0.,-1.],[-2*z[0],-2*z[1],0.],[2*z[0],2*z[1],0.]])
        z=np.array([.4,.2,.1])
        for k in range(3):
            d=np.zeros(3);d[k]=1e-6
            assert np.allclose((fun(z+d)-fun(z-d))/(2e-6),jac(z)[:,k],atol=1e-9,rtol=1e-7)
        with patch.object(driver,'slsqp',native):
            result=minimize(lambda z:-float(z[-1]),np.array([.5,0.,.5-target]),jac=lambda z:np.array([0.,0.,-1.]),
                method='SLSQP',bounds=[(-np.sqrt(1-2e-8),np.sqrt(1-2e-8))]*2+[(None,None)],constraints=[dict(type='ineq',fun=fun,jac=jac)],options=dict(maxiter=200,ftol=1e-9,disp=False))
        write_at(OUT,'synthetic_case_'+str(target)+'.json',dict(success=bool(result.success),status=int(result.status),message=str(result.message),x=result.x.tolist(),constraints=fun(result.x).tolist(),iterations=int(result.nit),expected=np.sqrt(1-2e-8)-target))
        assert result.success and abs(result.x[-1]-(np.sqrt(1-2e-8)-target))<1e-7
        cases.append(dict(target=target,iterations=int(result.nit),maximum_gap=float(result.x[-1]),known_global_linear_answer_verified=True))
    return dict(passed=True,all_2305_network_derivative_columns_verified=True,augmented_columns_verified=3,linear_cases=cases,
        synthetic_autograd_calls=2,research_executed=False)


class TargetProblem:
    def __init__(self,cell,l,a,meta,target,radius,guard,margin,end):
        self.cell=cell;self.l=l;self.a=a;self.target=target;self.i=target['global_index'];self.radius=radius
        self.guard=guard;self.margin=margin;self.end=end;self.theta=a['theta_before'];self.counts=initial_counts()
        self.counts.update(objective_calls=0,native_calls=0);self.cache={};self.jcache={};self.seen=set()
        self.x=torch.from_numpy(a['dx'][self.i:self.i+1].copy());self.p=torch.from_numpy(a['dp'][self.i:self.i+1].copy());self.mask=torch.from_numpy(a['dm'][self.i:self.i+1].copy())
        self.legal=[j for j,ok in enumerate(meta[self.i]['mask']) if ok]
        self.inputs=action_inputs(self.x,self.p)[0,self.legal]
        u=np.zeros(2305);z=self.values(u)[1];jj=self.derivatives(u)
        q=target['q'];bad=target['bad'];self.scale=max([margin]+[abs(float(z[q]-z[j])) for j in bad]+[radius*float(np.linalg.norm(jj[q]-jj[j])) for j in bad])
        assert self.scale>0 and np.isfinite(self.scale)

    def values(self,u):
        deadline(self.end);key=np.asarray(u,dtype=np.float64).tobytes()
        if key in self.cache:return self.cache[key]
        if key not in self.seen:
            if self.counts['parameter_evaluations']>=1000:raise TimeoutError('target parameter cap')
            self.seen.add(key);self.counts['parameter_evaluations']+=1
        theta=torch.tensor(self.theta+self.radius*np.asarray(u),dtype=torch.float64)
        with torch.no_grad():z=forward(self.l.policy,theta,self.x,self.p,self.mask,self.counts).numpy()[0]
        self.cache={key:(theta,z)};return theta,z

    def derivatives(self,u):
        deadline(self.end);key=np.asarray(u,dtype=np.float64).tobytes()
        if key in self.jcache:return self.jcache[key]
        if self.counts['jacobian_evaluations']>=1000:raise TimeoutError('target derivative cap')
        self.counts['jacobian_evaluations']+=1;theta,_=self.values(u)
        with torch.no_grad():j=legal_action_jacobian(theta,self.inputs).numpy()
        self.counts['analytic_jacobian_legal_actions']+=len(self.legal)
        out={k:v for k,v in zip(self.legal,j)};self.jcache={key:out};return out

    def gaps(self,u):
        _,z=self.values(u);q=self.target['q']
        return np.array([(float(z[q]-z[j])-self.margin)/self.scale for j in self.target['bad']])

    def constraints(self,z):
        u=z[:-1];norm=float(np.dot(u,u));return np.r_[self.gaps(u)-z[-1],1-self.guard-norm,norm-.0025]

    def jacobian(self,z):
        u=z[:-1];j=self.derivatives(u);q=self.target['q'];bad=self.target['bad']
        out=np.zeros((len(bad)+2,2306))
        for k,b in enumerate(bad):out[k,:-1]=self.radius*(j[q]-j[b])/self.scale;out[k,-1]=-1.
        out[-2,:-1]=-2*u;out[-1,:-1]=2*u;return out

    def objective(self,z):
        deadline(self.end)
        if self.counts['objective_calls']>=1000:raise TimeoutError('target objective cap')
        self.counts['objective_calls']+=1;return -float(z[-1])

    def solve(self,u,native):
        start=np.r_[u,float(self.gaps(u).min())];gradient=np.zeros(2306);gradient[-1]=-1.
        def call(*a,**kw):
            deadline(self.end);self.counts['native_calls']+=1;return native(*a,**kw)
        self.counts['solver_calls']+=1
        with patch.object(driver,'slsqp',call):
            return minimize(self.objective,start,jac=lambda z:gradient,method='SLSQP',bounds=[(-np.sqrt(1-self.guard),np.sqrt(1-self.guard))]*2305+[(None,None)],constraints=[dict(type='ineq',fun=self.constraints,jac=self.jacobian)],
                options=dict(maxiter=200,ftol=1e-9,disp=False))


def main():
    if OUT.exists():raise FileExistsError('one target-only diagnostic registration')
    begin=monotonic();end=begin+900;m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(PARENT/'decision.json')['remaining']==CELLS
    prior=BASE/'artifacts/mainline_target_reachability_diagnostic_v1/delivery_manifest.json'
    failed=read(prior);verify(failed['bindings'],failed['external'])
    assert not (prior.parent/'cells').exists()
    files=[Path(__file__),PROTO,PARENT/'delivery_manifest.json',prior]
    entry=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        cells=CELLS,per_cell_caps=[200,1000,1000],cell_seconds=240,time_budget_enforcement='cooperative at callback/native entry boundaries',
        native_block_hard_interrupt=False,training_permission=False,automatic_retries=0)
    write_at(OUT,'entry.json',entry);rows=[]
    try:
        torch.set_num_threads(1);native=kernel();check(native,full_files=True);write_at(OUT,'controls.json',controls(native));meta,_=load_metadata()
        for cell in CELLS:
            deadline(end);start=monotonic();variant,seed,cp=cell.split('_');l=Learner.load(OLD/variant/seed/f'checkpoint{int(cp[2:])}.pt')
            with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in ['theta_before','delta_predicted','dx','dp','dm','logits_before']}
            assert np.array_equal(flat(l.policy).numpy(),a['theta_before'])
            plan=read(RUN/'representation'/f'{cell}.json');target=plan['joint_correction']['target']
            with np.load(RUN/'restoration'/f'{cell}.npz',allow_pickle=False) as z:u=z['final_u'].copy()
            obj=TargetProblem(cell,l,a,meta,target,plan['norm_reserve']['radius'],plan['interior_guard']['guard'],
                plan['joint_correction']['positive_margin']+plan['interior_guard']['guard'],min(end,start+240))
            raw=obj.solve(u,native);final=raw.x[:-1].copy();theta,_=obj.values(final)
            with torch.no_grad():logits=forward(l.policy,theta,torch.from_numpy(a['dx']),torch.from_numpy(a['dp']),torch.from_numpy(a['dm']),obj.counts).numpy()
            proof=margins(logits[target['global_index']],target,plan['joint_correction']['positive_margin'])
            norm=displacement_safe(a['theta_before'].tolist(),theta.numpy().tolist(),a['delta_predicted'].tolist())
            target_ok=proof['satisfied'] and state(logits[target['global_index']],meta[target['global_index']])['regret']=='0'
            row=dict(cell=cell,solver_success=bool(raw.success),solver_status=int(raw.status),message=str(raw.message),iterations=int(raw.nit),
                scale=obj.scale,normalized_minimum_gap=float(obj.gaps(final).min()),auxiliary=float(raw.x[-1]),
                actual_stored_target_pass=bool(target_ok),exact_stored_norm_safe=bool(norm),target=target,target_proof=proof,
                target_reachable_witness_found=bool(target_ok and norm),counts=obj.counts,seconds=monotonic()-start,
                safe_correction_certified=False,global_infeasibility_proved=False,all_other_safety_constraints_omitted_only_for_diagnosis=True)
            save_at(OUT,'endpoints/'+cell+'.npz',dict(u=final,stored_parameters=theta.numpy(),logits=logits))
            write_at(OUT,'cells/'+cell+'.json',row);rows.append(row);print(cell,row['target_reachable_witness_found'],row['iterations'],row['normalized_minimum_gap'],flush=True)
        write_at(OUT,'analysis.json',dict(cells=rows,full_original_safety_not_certified=True,no_live_commit=True))
        write_at(OUT,'decision.json',dict(status='TARGET_REACHABILITY_DIAGNOSTIC_CLOSED',coverage=3,
            target_witnesses_found=sum(r['target_reachable_witness_found'] for r in rows),global_infeasibility_proved=False,
            safe_correction_certified=0,training_permission=False,seconds=monotonic()-begin))
        lines=['# 剩余三困难点：目标单独可达性诊断','',
            '**本轮省略其他安全约束，仅研究固定纠错目标与原范数范围。诊断结果不得当作安全纠错。**','',
            '|边界|迭代|参数/J|实际目标间隔满足|精确范数|归一化最小间隔|','|---|---:|---:|---|---|---:|']
        for r in rows:lines.append(f"|{r['cell']}|{r['iterations']}|{r['counts']['parameter_evaluations']}/{r['counts']['jacobian_evaluations']}|{r['actual_stored_target_pass']}|{r['exact_stored_norm_safe']}|{r['normalized_minimum_gap']:.9g}|")
        lines+=['','在局部优化后仍为负的间隔只说明本次没有找到该目标的可达点，不能证明全局无解；正间隔与精确范数同时满足则构成该目标的一个可达性见证，随后仍需研究联合风险及原完整证书。原半径、模型及实际安全标准未放宽。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(entry['bindings'],entry['external']);deadline(end)
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),automatic_retries=0));raise
    finally:seal(OUT,entry)
    sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external']);print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()

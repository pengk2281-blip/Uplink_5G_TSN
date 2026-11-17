"""Independent exact reductions, derivative columns, and conditional FP error."""
from pathlib import Path
from time import monotonic
from fractions import Fraction as F
import hashlib,json
import numpy as np
import torch
from .mainline_pair_curvature_bound_v1.core import Arithmetic,Model
from .mainline_pair_curvature_bound_v1.main import OUT as SOURCE,CELLS
from .mainline_pair_curvature_bound_v1.controls import split_torch
from .mainline_safe_witness_trial_v1.common import ROOT,BASE,RUN,read,sha,verify,write_at,seal,deadline
from .mainline_behavior_repair_trial_v1.common import BOUND
from .mainline_behavior_repair_trial_v1.math_core import action_inputs
from .mainline_behavior_contract_review_20261008.common import load_metadata

OUT=BASE/'artifacts/mainline_pair_curvature_review_v1'
PROTO=BASE/'docs/MAINLINE_PAIR_CURVATURE_REVIEW_V1_PROTOCOL.md'
HEAD=Path(torch.__file__).parent/'include/ATen'
HEADERS=[HEAD/'Config.h',HEAD/'cpu/vml.h',HEAD/'cpu/vec/vec256/vec256_double.h']


def exact_check(r):
    c={k:F(v) for k,v in r['constants_upper'].items()};m=[[F(v) for v in row] for row in r['exact_rational_matrix_upper']]
    a,d=c['a'],c['d'];b1,b2=c['B1'],c['B2'];d1,d2=c['D1c'],c['D2c'];wc,dwc=c['WC2'],c['DWC2']
    expected=[[(dwc*b1+2*wc*d1)*b1+(c['DC1']*a+2*c['C1']*d)*a,
        (dwc*b2+wc*d2)*b1+wc*b2*d1+c['cross'],c['V']*(c['L2']*c['D1p']+c['SD2']*c['Ap'])],
        [F(),(dwc*b2+2*wc*d2)*b2,c['L2']*c['D1']+c['SD2']*c['b']], [F(),F(),F()]]
    expected[1][0]=expected[0][1];expected[2][0]=expected[0][2];expected[2][1]=expected[1][2]
    assert all(v>=w>=0 for row,wrow in zip(m,expected) for v,w in zip(row,wrow))
    weights=list(map(F,r['positive_collatz_weights']));assert all(v>0 for v in weights)
    H=F(r['certified_hessian_operator_upper']);assert all(sum((v*w for v,w in zip(row,weights)),F())<=H*weights[i] for i,row in enumerate(m))
    radius=F(r['radius_upper']);assert radius*radius>=F(r['exact_original_delta_squared'])
    upper=F(r['certified_global_gap_upper'])
    assert upper>=F(r['gap'][1])+radius*F(r['gradient_norm_upper'])+H*radius**2/2
    assert (upper<0)==r['ideal_pair_blocked']
    if upper<0:assert F(r['conditional_runtime_per_logit_error_budget'])<=-upper/2


def components(model,xq,xj):
    A=model.A;q=model.action(xq);j=model.action(xj)
    out=[]
    for aq,aj in zip(q['d1'],j['d1']):out.extend(A.sub(A.mul(aq,bq),A.mul(aj,bj)) for bq,bj in zip(q['x'],j['x']))
    out.extend(A.sub(a,b) for a,b in zip(q['d1'],j['d1']))
    for aq,aj in zip(q['d2'],j['d2']):out.extend(A.sub(A.mul(aq,bq),A.mul(aj,bj)) for bq,bj in zip(q['h1'],j['h1']))
    out.extend(A.sub(a,b) for a,b in zip(q['d2'],j['d2']));out.extend(A.sub(a,b) for a,b in zip(q['h2'],j['h2']));out.append(A.zero)
    assert len(out)==2305;return out


def mixed_controls():
    base=np.linspace(-.3,.4,17);xq=np.array([1.,.2,-.4]);xj=np.array([-.2,.3,.1]);rng=np.random.default_rng(20261013);cases=[]
    for name in ['regular','zero_output_weight','saturated','identical_inputs']:
        theta=base.copy();right=xj.copy()
        if name=='zero_output_weight':theta[14:16]=0
        if name=='saturated':theta[6:8]+=12
        if name=='identical_inputs':right=xq.copy()
        bound=Model(theta,F(1,5),nx=3,n1=2,n2=2).bound(xq,right);H=float(F(bound['hessian_operator_upper']));top=float(F(bound['global_gap_upper']))
        def f(t):
            w1,b1,w2,b2,w3,b3=split_torch(t);x=torch.tensor(np.stack([xq,right]),dtype=torch.float64)
            h=torch.tanh(x@w1.T+b1);h=torch.tanh(h@w2.T+b2);z=h@w3+b3;return z[0]-z[1]
        observed=[]
        for scale in [.25,.5,.9,1.]:
            for _ in range(5):
                d=rng.normal(size=17);d/=np.linalg.norm(d);t=torch.tensor(theta+.2*scale*d,dtype=torch.float64,requires_grad=True)
                hh=torch.autograd.functional.hessian(f,t).numpy();value=float(np.max(np.abs(np.linalg.eigvalsh(hh))))
                assert value<=H+1e-11 and float(f(t).detach())<=top+1e-11;observed.append(value)
        cases.append(dict(case=name,checks=20,observed_hessian_max=max(observed),uniform_H_upper=H))
    return dict(passed=True,cases=cases,synthetic_full_Hessian_calls=80,falsification_only_not_global_proof=True)


def conditional_error(theta,radius,X):
    A=Arithmetic(80);R=A.rational(radius);eps=A.rational(F(1,2**40));u=F(1,2**53);tiny=A.rational(F(1,2**1022))
    def gamma(n):return A.rational(n*u/(1-n*u))
    w1=theta[:1728].reshape(32,54);w2=theta[1760:2272].reshape(16,32);w3=theta[2288:2304]
    def norm(v):return A.norm([A.point(float(x)) for x in np.asarray(v).ravel()])
    W1=A.add(A.max_upper([norm(row) for row in w1]),R);W2row=A.add(A.max_upper([norm(row) for row in w2]),R)
    W2=A.add(norm(w2),R);W3=A.add(norm(w3),R)
    b1=A.add(A.max_upper([A.absolute(A.point(float(v))) for v in theta[1728:1760]]),R)
    b2=A.add(A.max_upper([A.absolute(A.point(float(v))) for v in theta[2272:2288]]),R)
    b3=A.add(A.absolute(A.point(float(theta[-1]))),R);X=A.rational(X)
    s1=A.sqrt(A.point(32));s2=A.sqrt(A.point(16));one=A.one
    def linear(n,W,x,b):
        standard=A.mul(gamma(2*n+2),A.add(A.mul(W,x),b))
        # Broad additive allowance for possible flush/denormal effects.
        denormal=A.mul(A.point(4*n+4),A.mul(tiny,A.add(A.add(one,W),x)))
        return A.add(standard,denormal)
    e1=A.mul(s1,A.add(linear(54,W1,X,b1),eps))
    h1=A.mul(s1,A.add(one,eps));h2=A.mul(s2,A.add(one,eps))
    e2=A.add(A.mul(W2,e1),A.mul(s2,A.add(linear(32,W2row,h1,b2),eps)))
    e3=A.add(A.mul(W3,e2),linear(16,W3,h2,b3))
    return dict(tanh_absolute_error_assumption=str(eps.hi),per_logit_global_error_upper=str(e3.hi),
        assumptions=['IEEE binary64 basic-operation error model','fixed rounded 54-dimensional inputs','all activation kernels satisfy the declared error'],
        actual_activation_dispatch_certified=False)


def main():
    if OUT.exists():raise FileExistsError('one independent curvature review')
    begin=monotonic();end=begin+600;m=read(SOURCE/'delivery_manifest.json');verify(m['bindings'],m['external'])
    assert read(SOURCE/'decision.json')['q_records']==4135
    files=[Path(__file__),PROTO,SOURCE/'delivery_manifest.json']
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external={**m['external'],**{str(p.resolve()):sha(p) for p in HEADERS}},
        actual_binary64_global_infeasibility_certified=False,new_solver_calls=0,new_parameter_positions=0)
    write_at(OUT,'entry.json',e);summaries=[];derivatives=[]
    try:
        torch.set_num_threads(1);write_at(OUT,'mixed_controls.json',mixed_controls());meta,_=load_metadata();selected=read(SOURCE/'selected_targets.json')
        for cell in CELLS:
            deadline(end)
            with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as z:
                theta=z['theta_before'];delta=z['delta_predicted'];before=z['logits_before'];inputs=action_inputs(torch.from_numpy(z['dx']),torch.from_numpy(z['dp'])).numpy()
            wanted=set();by_state={}
            for i,mm in enumerate(meta):
                legal=[j for j,ok in enumerate(mm['mask']) if ok];g=[F(v) for v in mm['guidance']];top=max(g[j] for j in legal)
                a=min(legal,key=lambda j:(-float(before[i,j]),mm['deadlines'].get(mm['actions'][j],10**30),mm['actions'][j]))
                if g[a]<top:
                    good=[j for j in legal if g[j]==top];wanted.update((i,q) for q in good);by_state[i]=good
            rows=[json.loads(line) for line in (SOURCE/'bounds'/f'{cell}.jsonl').read_text(encoding='utf-8').splitlines()]
            assert {(r['global_index'],r['q']) for r in rows}==wanted and len(rows)==len(wanted)
            exact2=sum((F(float(v))**2 for v in delta),F());budgets=[]
            for r in rows:
                deadline(end);exact_check(r);i,q,j=r['global_index'],r['q'],r['j'];mm=meta[i]
                assert mm['mask'][j] and F(mm['guidance'][j])<F(mm['guidance'][q])
                assert hashlib.sha256(inputs[i,q].tobytes()+inputs[i,j].tobytes()).hexdigest()==r['input_pair_hash']
                assert F(r['exact_original_delta_squared'])==exact2;assert r['ideal_pair_blocked'];budgets.append(F(r['conditional_runtime_per_logit_error_budget']))
            s=next(v for v in selected if v['cell']==cell);r=s['bound80'];i,q,j=s['global_index'],s['q'],s['j']
            model=Model(theta,F(r['radius_upper']),precision=160);intervals=components(model,inputs[i,q],inputs[i,j])
            t=torch.tensor(theta,dtype=torch.float64,requires_grad=True);x=torch.tensor(inputs[i,[q,j]],dtype=torch.float64)
            h=torch.tanh(x@t[:1728].reshape(32,54).T+t[1728:1760]);h=torch.tanh(h@t[1760:2272].reshape(16,32).T+t[2272:2288]);z=h@t[2288:2304]+t[-1]
            gradient=torch.autograd.grad(z[0]-z[1],t)[0].detach().numpy();reference=np.array([float(v.hi) for v in intervals])
            assert np.allclose(reference,gradient,rtol=1e-10,atol=1e-12)
            derivatives.append(dict(cell=cell,columns_verified=2305,max_abs_numeric_difference=float(np.max(np.abs(reference-gradient))),
                independent_pair_autograd_calls=1,interval_precision=160))
            radius=max(F(r['radius_upper']) for r in rows);X=max(F(r['constants_upper']['a']) for r in rows)
            error=conditional_error(theta,radius,X);budget=min(budgets);assert F(error['per_logit_global_error_upper'])<budget
            summaries.append(dict(cell=cell,states_independently_covered=len(by_state),q_independently_covered=len(wanted),
                ideal_original_error_correction_excluded=True,required_uniform_per_logit_error_budget=str(budget),
                conditional_error_model=error,conditional_bridge_fits_budget=True,actual_binary64_global_infeasibility_certified=False))
        vml=HEADERS[1].read_text(encoding='utf-8');vec=HEADERS[2].read_text(encoding='utf-8')
        assert 'IMPLEMENT_VML_MKL(tanh, Tanh)' in vml and 'VML_HA | VML_FTZDAZ_OFF | VML_ERRMODE_IGNORE' in vml
        assert 'Sleef_tanhd4_u10' in vec
        write_at(OUT,'runtime_provenance.json',dict(torch_version=torch.__version__,CPU_capability=torch.backends.cpu.get_cpu_capability(),
            build_config=torch.__config__.show(),headers_verified=True,MKL_HA_specialization_present=True,SLEEF_u10_vector_interface_present=True,
            complete_compiled_activation_dispatch_verified=False,scalar_fallback_error_contract_verified=False,
            source_urls=['https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-vector-math-performance-accuracy-data/2021-1/overview.html',
                'https://github.com/shibatch/sleef/blob/master/docs/purec.xhtml','https://docs.pytorch.org/docs/2.14/notes/numerical_accuracy.html']))
        write_at(OUT,'analysis.json',dict(cells=summaries,derivative_column_checks=derivatives,
            independent_real_pair_network_evaluations=3,independent_real_pair_autograd_calls=3,
            no_new_parameter_positions=True,new_solver_calls=0,actual_binary64_global_infeasibility_certified=False))
        lines=['# 三困难点曲率证明独立核对与浮点桥接','',
            '**4135个教师最优动作覆盖、输入与有理数界逐项核对通过；三固定目标全部2305列导数数值核对通过。** 理想网络中原错误状态全部不能在原范数球内被纠正。','',
            '|边界|错误状态|最优q候选|实际桥接所需逐logit误差预算|条件性误差传播界|','|---|---:|---:|---:|---:|']
        for r in summaries:lines.append(f"|{r['cell']}|{r['states_independently_covered']}|{r['q_independently_covered']}|{float(F(r['required_uniform_per_logit_error_budget'])):.9g}|{float(F(r['conditional_error_model']['per_logit_global_error_upper'])):.9g}|")
        lines+=['','条件性传播界采用每次Tanh绝对误差不超过2^-40及binary64基本运算模型；不是有限采样得到的全域误差证明。本机头文件同时存在MKL HA特化和SLEEF u10接口，AVX2能力本身不能指定实际派发与标量回退，故实际浮点全域不可达仍未认证。','',
            '额外80次小模型混合方向完整Hessian反例检查通过，包含零末层权重、饱和隐层与相同输入；这些有限检查不替代统一曲率推导。','',
            '结果表明，继续原样增加迭代并不能消除理想模型中的单次位移范围冲突。后续应审查“每次必须离散纠错”与“总位移不超过原单次Adam位移”的兼容性，研究保留风险与目标保护的半径或有限步诊断；原实际范数门槛、本轮通过状态、18/G8与训练权限不修改。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(e['bindings'],e['external']);deadline(end)
        write_at(OUT,'decision.json',dict(status='IDEAL_CURVATURE_AND_CONDITIONAL_BRIDGE_REVIEW_CLOSED',cells=3,q_records=4135,
            independent_q_coverage=True,independent_rational_reductions=True,real_derivative_columns_verified=3*2305,
            actual_binary64_global_infeasibility_certified=False,new_solver_calls=0,new_parameter_positions=0,training_permission=False,seconds=monotonic()-begin))
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),old_results_preserved=True,automatic_retries=0));raise
    finally:seal(OUT,e)
    sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external']);print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()

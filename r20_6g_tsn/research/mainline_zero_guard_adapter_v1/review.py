"""Different fixtures, independent graph/gradient/endpoints and transaction audit."""
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from .common import *
from .backend import kernel,check,counters
from .constructor import GuardedConstructor
from ..mainline_behavior_repair_trial_v1 import worker,constructor as original
from ..mainline_behavior_repair_trial_v1.transaction import digest,snapshot
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_behavior_repair_stream_v1.review import independent_fixture
from ..mainline_constraint_representation_adapter_v1.review import annotate_own,own_map
from ..mainline_signed_risk_adapter_v1 import review as independent
from ..mainline_interior_guard_v1.review import own

def denied(*a,**k):raise AssertionError('no compiled solver, checkpoint, training or live publication in review')

def main():
    cfg=read(PLAN);begin=monotonic();end=begin+cfg['review_seconds'];torch.set_num_threads(1)
    e=read(OUT/'entry.json');pm=read(OUT/'primary_manifest.json');verify(pm['bindings'],pm['external'])
    p=read(OUT/'implementation_checks.json');assert p['passed'];names=[];records=[];maximum=0.
    assert {(v['variant'],v['head']) for v in p['cases']}=={(v,h) for v in cfg['variants'] for h in cfg['head_modes']}
    for case in p['cases']:
        for point in case['points']:
            limits(end)
            with np.load(OUT/point['file'],allow_pickle=False) as z:
                arrays={k:z[k] for k in z.files};assert {k:digest(v) for k,v in arrays.items()}==point['hashes']
                for a,b in (('original_values','guarded_original_values'),('original_J','guarded_original_J')):
                    assert arrays[a].tobytes()==arrays[b].tobytes()
                for key in ('signed','signed_J','represented','represented_J','theta','logits','weights','coefficients'):
                    assert arrays['original_'+key].tobytes()==arrays['guarded_'+key].tobytes()
                out,eta=own(arrays['guarded_signed'][arrays['indices']],arrays['interior_ids'],settings()['ftol'])
                assert out.tobytes()==arrays['guarded_represented'].tobytes() and eta==point['guard']
                assert arrays['guarded_represented_J'].tobytes()==arrays['guarded_signed_J'][arrays['indices']].tobytes()
                assert arrays['guarded_original_J'].shape==(point['full_rows'],2305)
            names.extend(point['file']+'_'+k for k in ('all_arrays_bitwise_bound','Fraction_interior_endpoint','all2305_projection_columns'))
    rng=torch.random.get_rng_state().clone()
    with patch('torch.load',side_effect=denied),patch('torch.save',side_effect=denied),\
         patch.object(torch.optim.Adam,'step',side_effect=denied),patch.object(worker.Learner,'update',side_effect=denied),\
         patch.object(original,'minimize',side_effect=denied):
        for variant in cfg['variants']:
            l,b,m,t,d,z,loss=independent_fixture(variant,cfg['independent_head'],read(ROOT/cfg['learning_config']))
            annotate_own(b,m);before=snapshot(l).fingerprint()
            obj=GuardedConstructor(l,b,m,t,d,z,loss,settings(),worker.initial_counts(),end,
                observer=Recorder(MemorySink()),cell=variant+'_seed42_cp0',proxy_source_hash=e['bindings'][PROXY_PATH],synthetic_only=True)
            full,ids,relations=own_map(m,z)
            assert obj.m==full and obj.ids.tolist()==ids and obj.plan['relations']==relations
            points=[torch.tensor(obj.start.copy()),torch.tensor(obj.start.copy())*.5];points[1][100]=.007
            errors=[]
            for i,u in enumerate(points):
                limits(end);fn=lambda x:independent.graph(l,b,m,t,obj.radius,x,loss,z)
                ref=fn(u).detach();rJ=torch.autograd.functional.jacobian(fn,u)
                actual=torch.tensor(obj.signed_values(u.numpy())['vector'].copy())
                aJ=torch.tensor(obj.signed_J(u.numpy(),obj.jacobian).copy())
                assert torch.allclose(ref,actual,atol=cfg['independent_derivative_atol'],rtol=cfg['independent_derivative_rtol'])
                assert torch.allclose(rJ,aJ,atol=cfg['independent_derivative_atol'],rtol=cfg['independent_derivative_rtol'])
                error=float(torch.max(torch.abs(rJ-aJ)));maximum=max(maximum,error);errors.append(error)
                independent.check_endpoint(obj,u.numpy(),names,variant+str(i))
                represented=obj.represented_values(u.numpy(),lambda x:obj.values(x)['constraints'])
                directed,eta=own(obj.signed_cache['vector'][obj.ids],obj.interior_ids,settings()['ftol'])
                assert directed.tobytes()==represented.tobytes() and eta==obj.interior_guard
                names.extend(variant+'_point'+str(i)+'_'+k for k in ('independent_full_graph','all2305_autograd_columns','independent_guard'))
            assert snapshot(l).fingerprint()==before and obj.native.calls==obj.native_calls_before
            names.extend(variant+'_'+k for k in ('own_layout','whole_live_payload_preserved','zero_native_calls'))
            records.append(dict(variant=variant,states=len(m),points=2,parameter_columns=2305,J_errors=errors))
        with patch.object(independent,'OUT',OUT):
            for mode in cfg['context_modes']:
                independent.review_context(mode,names)
        assert torch.equal(rng,torch.random.get_rng_state())
    assert all(v['driver']['strict_candidate_reached_in_driver'] for v in p['contexts'])
    assert [v['mode'] for v in p['contexts']]==cfg['context_modes']
    check(kernel(),full_files=True);assert kernel().calls==0 and all(v==0 for v in counters(kernel()).values())
    names.extend(('candidate_factory_reached_all_five_branches','zero_compiled_calls_and_diagnostic_mutations','global_Torch_RNG_preserved'))
    verify(e['bindings'],e['external']);limits(end)
    write_at(OUT,'review.json',dict(passed=True,checks=len(names),names=names,cases=records,
        max_independent_autograd_absolute_error=maximum,seconds=monotonic()-begin,
        independent_fixture_graph_autograd_and_endpoints=True,controlled_transaction_audit_inherited=True,
        new_native_calls=0,research_data_or_solver_calls=0))
    write_at(OUT,'decision.json',dict(status='ZERO_GUARD_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED',
        prospective_constructor_integrated=True,all_parent_final_gates_retained=True,
        real_research_registered=False,real_research_backend_calls=0,stable_real_cost_benefit='UNKNOWN',
        real_fast_path_coverage='UNKNOWN',complete18_boundary_reliable_correction='UNKNOWN',
        old_trials_resumed=False,training_permission=False,window_permission=False,
        G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
    lines=['# 受保护后端接入：完整合成预检','',
        '**同一候选后端已接入独立构造器，完整合成预检与独立复核通过；研究求解尚未登记。**','',
        f'六个B4/B5/B6×zero/nonzero合成输入、12个固定点的原代理值/J、有符号风险值/J、全状态logits/weights/coefficients及内部差分逐位保持。全部2305列核对，固定基线表和余量不变。主检查{p["checks"]}项，独立检查{len(names)}项；独立三种方法另用四状态输入与六点自动微分，最大导数差{maximum:.3e}。','',
        '五个模拟分支全部实际到达候选工厂：不收敛、旧完整代理拒绝、有符号风险拒绝、实际参数证书及异常传播。求解器success只允许进入安全门控；拒绝分支没有候选发布。受控pass只验证四状态证书调用，不代表原7680状态的安全纠错证书。异常传播后临时接口恢复，初始化后的learner完整快照保持；未声称进程强制终止后的内存可恢复。','',
        '接口分支脚本与事务标量复核继承封存实现，独立性主要来自不同fixture、functional_call/自动微分、标量风险区间与Fraction内部差分，不宣称另写全部驱动。无compiled数值调用，既有八个小SLSQP完整对照按父证据继承，不重跑。','',
        '候选DLL与实际OpenBLAS模块、32参数/36指针ABI显式绑定。旧batched仅是父Adapter API标签，实际compute_variant=guarded_zero_tail，DLL不同且已公开。原模块工厂与singleton保持；作用域退出后原接口恢复。生产加载未改变浮点环境，未复位guard计数。原缓存/源状态/ABI/函数与loader记录篡改控制均拒绝。','',
        '本轮研究checkpoint、研究前向/J/参数点/求解、训练、发布/checkpoint、环境重放、新O查询及held-out语义开发读取均0。原120/300/5400秒、完整零违规证书、内部余量、原VQ/H/O/RL/Adam及旧No-Go保持。4N历史绑定例外继续披露，不能说所有历史绑定一致。','',
        '下一步只能另行登记一次原18边界、原预算、原顺序有限验证。真实快速路径覆盖、总成本、seed19是否解除超时、共同可行性与全范围可靠纠错仍未知。旧停止试验不续跑；接入通过不等于学习收益或闭环SLA收益，训练/40位置窗口、8C-5/V3关闭。G8_original=false，G8_claims_closure=true。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(OUT,e);m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print(dict(review_passed=True,checks=len(names),max_J_error=maximum,bindings=len(m['bindings'])),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as exc:write_at(OUT,'review_failure.json',dict(error=repr(exc),no_retry=True));raise

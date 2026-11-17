"""Different fixtures and graph/autograd; reuse explicit frozen audit primitives."""
from copy import deepcopy
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from .common import *
from .constructor import MarshalConstructor
from ..mainline_zero_guard_adapter_v1.backend import kernel,check,counters
from ..mainline_behavior_repair_trial_v1 import worker,constructor as original
from ..mainline_behavior_repair_trial_v1.transaction import digest,snapshot
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_behavior_repair_stream_v1.review import independent_fixture
from ..mainline_constraint_representation_adapter_v1.review import annotate_own,own_map
from ..mainline_signed_risk_adapter_v1 import review as independent
from ..mainline_interior_guard_v1.review import own
from ..mainline_binding_guard_repair_v1_1.constructor import full_fields,tree_digest


def denied(*a,**k):raise AssertionError('no compiled solver, checkpoint, training or live publication in review')


def main():
    cfg=read(PLAN);begin=monotonic();end=begin+cfg['review_seconds'];torch.set_num_threads(1)
    e=read(OUT/'entry.json');pm=read(OUT/'primary_manifest.json');verify(pm['bindings'],pm['external'])
    p=read(OUT/'implementation_checks.json');assert p['passed'];names=[];records=[];maximum=0.
    assert {(v['variant'],v['head']) for v in p['cases']}=={(v,h) for v in cfg['variants'] for h in cfg['head_modes']}
    for case in p['cases']:
        assert case['full_basis_builtin_equivalent'] and len(case['marshal_provenance_controls'])==8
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
            obj=MarshalConstructor(l,b,m,t,d,z,loss,settings(),worker.initial_counts(),end,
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
            assert obj.source_binding==obj.basis_hash()==tree_digest(full_fields(obj))
            names.append(variant+'_independent_fixture_original_basis_digest')
            # Different controls from the primary: recorded ABI/prefix/root and method ordering.
            for field,value in [('ABI',{**obj.marshal_record['ABI'],'long_shift':15}),('prefix_hex','00'),('complete_root',False)]:
                saved=deepcopy(obj.marshal_record);count=obj.marshal_serializations;obj.marshal_record[field]=value
                try:
                    try:obj.bound()
                    except ValueError:pass
                    else:raise AssertionError('independent marshal record mutation admitted: '+field)
                    assert count==obj.marshal_serializations
                finally:obj.marshal_record=saved
                obj.bound();names.append(variant+'_independent_'+field+'_rejected_before_writer')
            saved=obj.marshal_methods;count=obj.marshal_serializations;obj.marshal_methods=tuple(reversed(saved))
            try:
                try:obj.bound()
                except ValueError:pass
                else:raise AssertionError('reordered native methods admitted')
                assert count==obj.marshal_serializations
            finally:obj.marshal_methods=saved
            obj.bound();names.append(variant+'_independent_method_order_rejected_before_writer')
            assert snapshot(l).fingerprint()==before and obj.native.calls==obj.native_calls_before
            names.extend(variant+'_'+k for k in ('own_layout','whole_live_payload_preserved','zero_native_numeric_calls'))
            records.append(dict(variant=variant,states=len(m),points=2,parameter_columns=2305,J_errors=errors,
                original_basis_digest=True,marshal_record=deepcopy(obj.marshal_record)))
        with patch.object(independent,'OUT',OUT):
            for mode in cfg['context_modes']:independent.review_context(mode,names)
        assert torch.equal(rng,torch.random.get_rng_state())
    assert all(v['driver']['strict_candidate_reached_in_driver'] and v['driver']['marshal_constructor_reached']
               and v['driver']['exact_original_basis_digest'] for v in p['contexts'])
    assert [v['mode'] for v in p['contexts']]==cfg['context_modes']
    check(kernel(),full_files=True);assert kernel().calls==0 and all(v==0 for v in counters(kernel()).values())
    names.extend(('candidate_and_marshal_factory_reached_five_branches','zero_compiled_numeric_calls_and_diagnostic_mutations','global_Torch_RNG_preserved'))
    verify(e['bindings'],e['external']);limits(end)
    write_at(OUT,'review.json',dict(passed=True,checks=len(names),names=names,cases=records,
        max_independent_autograd_absolute_error=maximum,seconds=monotonic()-begin,
        independent_fixture_graph_autograd_and_endpoints=True,controlled_transaction_audit_inherited=True,
        benchmark_not_repeated=True,new_compiler_attempts=0,new_native_numeric_calls=0,research_data_or_solver_calls=0))
    write_at(OUT,'decision.json',dict(status='MARSHAL_GUARD_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED',
        prospective_constructor_integrated=True,original_binding_digest_preserved=True,all_parent_final_gates_retained=True,
        finite_original18_trial_registration_allowed=True,real_research_registered=False,real_research_backend_calls=0,
        stable_real_cost_benefit='UNKNOWN',real_timeout_resolution='UNKNOWN',complete18_boundary_reliable_correction='UNKNOWN',
        old_trials_resumed=False,training_permission=False,window_permission=False,
        G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
    lines=['# 完整marshal2容量候选：构造器传递链接入','',
        '**ABI保护→完整二进制绑定→受保护构造器→五分支事务入口已接通，完整合成预检和独立复核通过。真实18边界求解尚未登记。**','',
        f'六个B4/B5/B6×zero/nonzero九状态合成输入、12点的原代理值/J、有符号风险值/J、全状态logits/weights/coefficients及内部差分逐位保持。全部2305列、固定表、余量和缓存计数核对。主检查{p["checks"]}项，独立检查{len(names)}项；另用四状态输入六点自动微分，最大导数差{maximum:.3e}。','',
        '独立MarshalConstructor继承封存受保护零尾部后端，只替换完整根对象序列化。原22字段、marshal2字节及SHA256前缀拼接保留，全部六输入的builtin完整字节/摘要和不同三输入的原摘要核对。每次绑定前检查17项ABI、原生方法身份、实际路径和计划记录，生命周期前后核对二进制/源码。六输入各八个篡改控制及独立12个不同控制拒绝且未调用writer；旧缓存/源状态/函数/ABI和loader控制保留。','',
        '五个模拟分支全部实际创建新MarshalConstructor，并经完整序列化保留原basis摘要。不收敛、旧完整代理拒绝、有符号风险拒绝、实际存储参数证书和异常传播保持。受控pass只验证四状态证书，不代表原7680状态安全纠错。异常退出恢复临时接口，初始化后的learner完整快照与全局Torch RNG保持，不宣称强制终止后的内存恢复。','',
        '主回调控制复用封存185项实现，参考为CachedInteriorConstructor；独立图/自动微分/事务标量审查沿用封存实现并用不同fixture，不宣称全部驱动另写。零尾部后端不改；compiled数值调用0，旧八个小SLSQP对照继承不重跑。全局marshal、原构造器、SciPy和原SHA摘要函数不改，新编译0次。','',
        '父固定两规模完整绑定中位数0.101435→0.068964秒、0.189060→0.110084秒，降幅32.01%/41.77%，双基线≤0.90门槛已独立复核。本轮不重复成本测量；新增ABI/身份检查及真实总求解成本未知。父临时可追踪序列化峰值约128MiB，较45.616/88.781MiB升高，可能更早OOM；不等于真实RSS，不提高原2GiB预算。','',
        '研究checkpoint、研究前向/J/参数点/求解、训练、live发布、模型保存、环境重放、新O及held-out语义开发读取均0。原120/300/5400秒、20*ftol内部余量、完整严格零违规、VQ/H/O/RL/Adam、全部旧No-Go及4N历史绑定例外保持。','',
        '下一步为另行登记原18边界、原顺序、原预算有限验证。旧停止试验不续跑；seed19超时解除、整体可行性及全范围可靠纠错仍未知，研究进度仍2/18。合成接通不等于学习或闭环SLA收益；训练/窗口、8C-5/V3关闭，G8_original=false、G8_claims_closure=true。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(OUT,e);m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print(dict(review_passed=True,checks=len(names),max_J_error=maximum,bindings=len(m['bindings'])),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as exc:write_at(OUT,'review_failure.json',dict(error=repr(exc),no_retry=True));raise

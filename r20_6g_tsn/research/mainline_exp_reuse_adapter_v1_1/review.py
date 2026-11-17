"""Different fixtures and graph/autograd; reuse explicit frozen audit primitives."""
from copy import deepcopy
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from .common import *
from .constructor import ExpReuseConstructor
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
        assert case['full_plan_JSON_digest_roundtrip']
        assert case['full_basis_builtin_equivalent'] and len(case['marshal_provenance_controls'])==8
        c=case['exp_counts'];assert c['requests']==c['calls']+c['hits'] and c['hits']>0 and case['ephemeral_only']
        names.append(case['variant']+'_'+case['head']+'_exp_count_record')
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
            obj=ExpReuseConstructor(l,b,m,t,d,z,loss,settings(),worker.initial_counts(),end,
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
            import json
            decoded=json.loads(json.dumps(obj.plan,allow_nan=False))
            assert decoded==obj.plan and digest(decoded)==obj.plan_hash
            oldtype=deepcopy(decoded);oldtype['exp_reuse']['precision']=(80,160)
            assert digest(oldtype)!=obj.plan_hash
            names.extend(variant+'_'+s for s in ('independent_complete_JSON_digest_roundtrip','tuple_type_loss_counterexample_rejected'))
            assert obj.exp_counts['evaluations']==obj.signed_counts['signed_value_calls']
            assert obj.exp_counts['requests']==obj.exp_counts['calls']+obj.exp_counts['hits']
            assert not obj.exp_record['persistent_memos'] and obj.exp_counts['hits']>0
            saved=deepcopy(obj.plan['exp_reuse']);obj.plan['exp_reuse']['operand_full_decimal_tuple']=False
            try:
                try:obj.bound()
                except ValueError:pass
                else:raise AssertionError('independent exp plan mutation admitted')
            finally:obj.plan['exp_reuse']=saved
            obj.bound();names.extend(variant+'_'+s for s in ('independent_exp_accounting','independent_exp_plan_mutation_reject'))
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
    write_at(OUT,'decision.json',dict(status='EXP_REUSE_JSON_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED',
        prospective_constructor_integrated=True,original_binding_digest_preserved=True,all_parent_final_gates_retained=True,
        finite_original18_trial_registration_allowed=False,future_trial_requires_new_compute_evidence=True,
        real_research_registered=False,real_research_backend_calls=0,
        stable_real_cost_benefit='UNKNOWN',real_timeout_resolution='UNKNOWN',complete18_boundary_reliable_correction='UNKNOWN',
        old_trials_resumed=False,training_permission=False,window_permission=False,
        G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
    lines=['# 同参指数复用：JSON稳定计划与完整事务接入','',
        f'**主检查{p["checks"]}项、独立检查{len(names)}项通过，后续真实有限验证尚未登记；本轮不重跑同数值算法的研究试验。**','',
        f'B4/B5/B6×zero/nonzero六个九状态输入、12点，原值/J、完整有符号风险值/J、全部2305列、theta/logits/weights/系数均逐位一致。独立不同四状态输入六点自动微分，最大差{maximum:.3e}。原基线表、内部余量、原工作计数和严格门槛保持。','',
        '同参指数memo只在当前评价局部存在，返回后仅保留计数。不存在跨状态、跨参数点指数缓存。函数身份、源码、计划记录及篡改拒绝核对；完整22字段marshal2、17项ABI、全量绑定及父受保护零尾部后端保持。五个模拟事务分支实际创建新构造器，拒绝、pass、异常和全局接口恢复保持。','',
        '父合成两规模风险与系数计算中位数下降约21%，不代表真实总求解提速。主回调及独立图/自动微分沿用封存审查原语，明确披露复用。无研究checkpoint、研究求解、训练、live提交、模型保存、环境、新O及held-out开发读取；未重跑旧No-Go。','',
        '已修复完整plan的JSON往返与类型敏感摘要。未来研究登记须保留此门槛，并依据新的计算候选另行登记；本轮不重跑已停止数值算法。整体可靠纠错仍未知；此前独立登记2/18证书不能补齐新登记。训练/窗口、8C-5/V3关闭。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(OUT,e);m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print(dict(review_passed=True,checks=len(names),max_J_error=maximum,bindings=len(m['bindings'])),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as exc:write_at(OUT,'review_failure.json',dict(error=repr(exc),no_retry=True));raise

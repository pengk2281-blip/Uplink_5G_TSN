"""Independent endpoint/row/J audit, with an independent synthetic fixture."""
from fractions import Fraction as F
from time import monotonic
from unittest.mock import patch
import math
import numpy as np
import torch
from .common import *
from .constructor import InteriorConstructor
from ..mainline_behavior_repair_stream_v1.review import independent_fixture
from ..mainline_constraint_representation_adapter_v1.review import annotate_own
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_signed_risk_adapter_v1.bridge import original
from ..mainline_behavior_contract_review_20261008.common import load_metadata

def own(vector,ids,ftol):
    exact=F.from_float(ftol)*20;eta=float(exact)
    while F.from_float(eta)<exact:eta=math.nextafter(eta,math.inf)
    a=vector.copy()
    for k in ids:
        # This oracle uses exact Fraction subtraction and selects the primary
        # one-ULP lower endpoint without calling its numerical helper.
        q=F.from_float(float(vector[k]))-F.from_float(eta)
        rounded=float(q);a[k]=math.nextafter(rounded,-math.inf)
        assert F.from_float(float(a[k]))<=q
    return a,eta

def forbidden(*args,**kw):raise AssertionError('research access forbidden during independent preflight')

def main():
    start=monotonic();cfg=read(PLAN);end=start+cfg['review_seconds'];e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    p=read(OUT/'checks.json');assert p['passed'];names=[];torch.set_num_threads(1);rng=torch.random.get_rng_state().clone()
    try:
        for case in p['cases']:
            resources(end)
            with np.load(OUT/case['file'],allow_pickle=False) as a:
                v=a['base'];actual=a['guarded'];ids=a['indices'];j=a['baseJ'];gj=a['guardedJ']
                expected,eta=own(v,ids,settings()['ftol'])
                assert actual.tobytes()==expected.tobytes() and eta==case['guard']
                assert j.tobytes()==gj.tobytes() and j.shape==(len(v),2305)
                assert case['plan']['conservative_subset_not_equivalent_feasible_set']
                assert case['plan']['final_old_and_signed_and_stored_gates_unchanged']
                originalids=case['plan']['original_full_ids'];assert originalids==sorted(originalids)
            names.extend(case['file']+'_'+k for k in ('exact_Fraction_endpoint','all2305_J_bitwise','conservative_scope_and_final_gates'))
        # Fixtures built independently of the primary make function.
        with patch('torch.load',side_effect=forbidden),patch('torch.save',side_effect=forbidden),patch.object(torch.optim.Adam,'step',side_effect=forbidden),patch.object(worker.Learner,'update',side_effect=forbidden):
            for variant in ('B4','B5','B6'):
                l,b,m,t,d,z,loss=independent_fixture(variant,'nonzero',read(ROOT/cfg['learning_config']));annotate_own(b,m)
                before=snapshot(l).fingerprint();obj=InteriorConstructor(l,b,m,t,d,z,loss,settings(),worker.initial_counts(),end,
                    observer=Recorder(MemorySink()),cell=variant+'_seed42_cp0',proxy_source_hash=e['bindings'][original.PROXY_PATH],synthetic_only=True)
                u=obj.start.copy();full=obj.signed_values(u)['vector'];base=full[obj.ids];actual=obj.represented_values(u,lambda x:obj.values(x)['constraints'])
                out,eta=own(base,obj.interior_ids,settings()['ftol'])
                assert out.tobytes()==actual.tobytes() and eta==obj.interior_guard
                j=obj.represented_J(u,obj.jacobian);assert j.tobytes()==obj.signed_J(u,obj.jacobian)[obj.ids].tobytes()
                assert snapshot(l).fingerprint()==before and obj.native.calls==obj.native_calls_before
                names.extend(variant+'_'+k for k in ('independent_fixture_endpoint','independent_fixture_full2305_J_inherited','unchanged_live_zero_backend'))
        # Exact argument for the largest native allowance, and its counterexample.
        acc=F.from_float(settings()['ftol']);native_tau=F.from_float(10*settings()['ftol'])
        eta=F.from_float(float(20*acc))
        if eta<20*acc:eta=F.from_float(math.nextafter(float(eta),math.inf))
        assert eta>=2*native_tau
        for c in (F(-1,10**16),F(0),native_tau/2):
            assert eta-c>native_tau
        # Positive old c may still be conservatively rejected: not equivalent.
        assert native_tau<eta and F(0)<native_tau<eta
        names.extend(('largest_relaxed_allowance_not_only_acc','negative_zero_or_too_small_cannot_native_converge',
            'valid_old_equalities_may_be_excluded','callback_fact_not_stored_certificate'))
        meta,_=load_metadata();aliases=0;same=0
        for i,m in enumerate(meta):
            if i%64==0:deadline(end)
            legal=[j for j,v in enumerate(m['mask']) if v]
            keys=[tuple(float(x) for x in m['features'][j]) for j in legal]
            same+=len(legal)>1 and len(set(keys))==1
            buckets={}
            for j,key in zip(legal,keys):buckets.setdefault(key,[]).append(F(m['guidance'][j]))
            aliases+=sum(len(values)*(len(values)-1)//2-sum(v*(v-1)//2 for v in __import__('collections').Counter(values).values()) for values in buckets.values())
        original_audit=read(OUT/'observation_audit.json')
        assert aliases==len(original_audit['same_state_equal_action_features_with_distinct_G'])==0
        assert same==original_audit['all_legal_features_identical_states']
        assert torch.equal(rng,torch.random.get_rng_state());names.extend(('independent7680_feature_alias_audit','RNG_unchanged'))
        resources(end);verify(e['bindings'],e['external'])
        write_at(OUT,'review.json',dict(passed=True,checks=len(names),names=names,seconds=monotonic()-start,
            independent_Fraction_shift_and_fixture=True,inherited_signed_J_not_independently_redifferentiated=True,
            no_research_solver_or_network_checkpoint_reads=True))
        write_at(OUT,'decision.json',dict(status='INTERIOR_GUARD_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED',
            primary_checks=p['checks'],review_checks=len(names),guard=20*settings()['ftol'],
            implementation_verified=True,reliable_correction_verified=False,global_interior_feasibility='UNKNOWN',
            old_trial_resumed=False,training_permission=False,window_permission=False,G8_original=False,
            G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
        lines=['# 求解内部安全余量：实现与复核结果','',
            '**修复已实现并通过接入检查；尚未登记研究求解，不能宣称可靠纠错通过。**','',
            f'主检查{p["checks"]}项，独立复核{len(names)}项。B4/B5/B6×零/非零读出×两个固定合成点，共12单元；全部2305参数列的J与冻结signed_J逐位相同。另用3个独立合成fixture核对。J基础公式沿用父实现，未再次独立微分。','',
            '定位结果：当前18个最终点存在15次真实greedy退化，关键二进制期望风险增加62次、高风险概率增加51次。77个负排序行中52行未伴随greedy退化。不能把所有代理拒绝当成实际动作失败，也不能因此删除保护。','',
            '原Fortran常规成功容忍是ftol，另有10×ftol的宽松成功分支。原完整证书要求零违规，两者不一致。新接口只在represented排序/风险行减去固定20×ftol（约2e-8）并向下取界。该公式由原最大容忍的两倍推导，不是从研究结果拟合，也没有改变最终门槛。','',
            '若同一callback的总违规小于原最大成功容忍，移入内部的原callback行必为正。这是有条件的数值推导：并不保证求解收敛、有共同内部可行点、实际部署输出等价或闭环SLA改善。全旧代理、有符号全量及实际stored理想/二进制/greedy证书继续负责拒绝。','',
            '该修复保守排除某些原合法等号点，可能使当前共享参数问题无解。不得降低余量补救失败；未记录原内部退出路径，不能证明18个旧点全部由某一分支造成。','',
            f'7680条同状态合法动作的输入别名反例核对：相同features而teacher G不同的动作对{aliases}；全部合法features相同状态{same}个，其G相同。这不证明跨状态、跨历史的完全可辨识性。','',
            '研究solver/编译调用/checkpoint读取/训练更新/环境重放/新O查询/held-out语义开发读取均0。原policy、Adam、loss/reward、R20内核及所有旧证据不改。下一步仅可独立登记原18边界的一次同预算验证；旧登记不得恢复。','']
        with (OUT/'RESULTS.md').open('x',encoding='utf-8') as stream:stream.write('\n'.join(lines))
        seal(OUT,e)
        final=read(OUT/'delivery_manifest.json');verify(final['bindings'],final['external'])
        print(dict(passed=True,primary=p['checks'],independent=len(names),bindings=len(final['bindings']),research_registered=False),flush=True)
    except BaseException as exc:
        write_at(OUT,'review_failure.json',dict(error=repr(exc),seconds=monotonic()-start,no_retry=True));raise

if __name__=='__main__':main()

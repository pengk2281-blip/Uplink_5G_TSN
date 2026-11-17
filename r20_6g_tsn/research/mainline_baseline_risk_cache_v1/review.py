"""Separate scalar interval implementation, using already sealed logit points."""
from time import monotonic
from unittest.mock import patch
from fractions import Fraction as F
import hashlib
import numpy as np
import torch
from .common import *
from .constructor import CachedInteriorConstructor
from ..mainline_signed_risk_trial_v1.oracle import layout,signed_vector,lower_bound
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_behavior_repair_stream_v1.review import independent_fixture
from ..mainline_constraint_representation_adapter_v1.review import annotate_own
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_signed_risk_adapter_v1.bridge import original
from ..mainline_interior_guard_v1.review import own

def forbidden(*a,**kw):raise AssertionError('research checkpoint/solve/update/save forbidden')

def main():
    begin=monotonic();cfg=read(PLAN);end=begin+cfg['review_seconds'];e=read(OUT/'entry.json');verify(e['bindings'],e['external'])
    p=read(OUT/'checks.json');assert p['passed'];names=[];answers=[];torch.set_num_threads(1);rng=torch.random.get_rng_state().clone()
    try:
        for case in p['fixtures']:
            resources(end)
            with np.load(OUT/case['file'],allow_pickle=False) as a:
                assert a['full'].tobytes()==a['reference'].tobytes()
                assert a['J'].shape[1]==2305 and a['J'].tobytes()==a['parentJ'].tobytes()
            names.extend(case['file']+'_'+k for k in ('full_value_bytes','all2305_J_bytes'))
        for case in p['controls']:
            m=dict(mask=case['mask'],guidance=case['g']);ref=lower_bound(case['old'],case['new'],m)
            for kind in ('expected','high'):
                a=case['result'][kind];b=ref[kind]
                assert a['value']==b['value'] and a['status']==b['status'] and a['precision']==b['precision']
                assert a['nonincrease_gate']==(F(a['value'])>=0)
            names.append(case['name']+'_independent_interval_direction_and_value')
        with patch('torch.load',side_effect=forbidden),patch('torch.save',side_effect=forbidden),patch.object(torch.optim.Adam,'step',side_effect=forbidden),patch.object(worker.Learner,'update',side_effect=forbidden):
            for variant in ('B4','B5','B6'):
                resources(end)
                l,b,m,t,d,z,loss=independent_fixture(variant,'nonzero',read(ROOT/cfg['learning_config']));annotate_own(b,m);snap=snapshot(l).fingerprint()
                obj=CachedInteriorConstructor(l,b,m,t,d,z,loss,settings(),worker.initial_counts(),end,observer=Recorder(MemorySink()),
                    cell=variant+'_seed42_cp0',proxy_source_hash=e['bindings'][original.PROXY_PATH],synthetic_only=True)
                u=obj.start.copy();a=obj.signed_values(u);r,counts=signed_vector(obj.values(u)['constraints'],layout(m,z),m,z,a['logits'],lambda:resources(end))
                assert a['vector'].tobytes()==r.tobytes()
                shifted=obj.represented_values(u,lambda q:obj.values(q)['constraints']);wanted,eta=own(r[obj.ids],obj.interior_ids,settings()['ftol'])
                assert wanted.tobytes()==shifted.tobytes() and eta==obj.interior_guard
                j=obj.represented_J(u,obj.jacobian);assert j.tobytes()==obj.signed_J(u,obj.jacobian)[obj.ids].tobytes()
                assert snapshot(l).fingerprint()==snap and obj.native.calls==obj.native_calls_before
                names.extend(variant+'_'+k for k in ('independent_fixture_scalar_risk','exact_shift_unchanged','inherited_J_unchanged','live_unchanged_no_backend'))
            meta,_=load_metadata()
            for (folder,cell),primary in zip(points(),p['sealed_points']):
                resources(end)
                assert primary['point']==folder.name+'/'+cell
                with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as a:old=a['logits_before'].copy()
                with np.load(folder/'signed'/f'{cell}.npz',allow_pickle=False) as a:new=a['logits'].copy();full=a['full_signed'].copy()
                out,counts=signed_vector(full,layout(meta,old),meta,old,new,lambda:resources(end))
                assert out.tobytes()==full.tobytes() and counts['rows']==primary['risk_rows']
                assert hashlib.sha256(out.tobytes()).hexdigest()==primary['full_hash']
                answers.append(dict(point=primary['point'],risk_rows=counts['rows'],directions=counts['directions'],full_bytes_verified=True))
                names.append(primary['point']+'_independent_all_risk_rows')
        assert len(answers)==20 and sum(a['risk_rows'] for a in answers)==56460
        assert torch.equal(rng,torch.random.get_rng_state());names.append('RNG_unchanged')
        resources(end);verify(e['bindings'],e['external'])
        write_at(OUT,'review.json',dict(passed=True,checks=len(names),names=names,sealed_points=answers,seconds=monotonic()-begin,
            independent_scalar_intervals=True,shared_Decimal_exp=True,inherited_J_not_independently_redifferentiated=True,
            new_research_forward_calls=0,new_research_parameter_points=0,new_solver_calls=0,training_updates=0))
        write_at(OUT,'decision.json',dict(status='BASELINE_RISK_CACHE_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED',
            implementation_equivalence_verified=True,primary_checks=p['checks'],review_checks=len(names),sealed_points=20,risk_rows=56460,
            reliable_correction_verified=False,solver_time_benefit='UNKNOWN',global_interior_feasibility='UNKNOWN',
            old_trial_resumed=False,training_permission=False,window_permission=False,G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
        uncached=sum(a['uncached_seconds'] for a in p['sealed_points']);cached=sum(a['cached_seconds'] for a in p['sealed_points']);prepare=sum(a['prepare_seconds'] for a in p['sealed_points'])
        lines=['# 固定基线风险区间复用：等价性结果','',
            '**计算修复通过实现核对；尚未登记新的有限求解，不能宣称可靠纠错已打通。**','',
            f'主检查{p["checks"]}项、独立复核{len(names)}项。全部20个封存点的56460个风险行逐位一致；端点详情、状态和精度选择与原实现相同。B4/B5/B6×两类读出×两个合成点的全量值、系数、全部2305列J保持，另有3个独立fixture。研究J未重新独立微分，共享Decimal.exp如实披露。','',
            f'20点固定顺序单次计时合计：旧计算{uncached:.3f}秒，复用计算{cached:.3f}秒，基线准备{prepare:.3f}秒。准备不是免费，计入后续cell/总预算。此对照不是重复测量，不能宣称稳定提速或保证seed19不超时。','',
            '只复用冻结的baseline外向区间；candidate全量前向、采样权重、风险导数、输入/模型/缓存完整性检查、up(20*ftol)与全部最终门槛均保持。未删排序或风险保护，未降低margin，未改目标/架构/Adam/VQ/H/O。','',
            '独立审查没有发现同输入反向排序或风险底限直接冲突，但没有保存的seed19停止点/J仍未知。未检出这些直接冲突不等于存在共同可行点。','',
            '下一步只可独立登记原18边界一次同预算验证，原停止登记保持关闭。当前训练/窗口/8C-5/V3关闭；G8_original=false、G8_claims_closure=true。可靠更新、闭环SLA、学习、摊销及RL独立必要性均尚未建立。历史4N绑定例外继续保留，不宣称全部历史一致。','']
        with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
        seal(OUT,e);m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
        print(dict(passed=True,primary=p['checks'],independent=len(names),bindings=len(m['bindings'])),flush=True)
    except BaseException as exc:
        write_at(OUT,'review_failure.json',dict(error=repr(exc),seconds=monotonic()-begin,no_retry=True));raise

if __name__=='__main__':main()

"""Synthetic arithmetic equivalence and actual old/new cap boundaries."""
import ast
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from .common import *
from .constructor import HighBudgetConstructor
from .runtime import context
from . import bridge
from .counters import initial_counts
from .norm_review import verify_proof
from ..mainline_norm_reserve_trial_v1.constructor import NormReserveConstructor
from ..mainline_constraint_representation_adapter_v1.fixtures import make
from ..mainline_behavior_repair_trial_v1 import worker,constructor as original
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_full_coverage_trial_v1.supervision import reason


def denied(*a,**k):raise AssertionError('no research/solver in budget controls')


def main(e):
    end=monotonic()+240;torch.set_num_threads(1);names=[];cases=[]
    oldcfg=read(BASE/'configs/mainline_full_coverage_scientific_v1.json');newcfg=settings()
    old=ast.parse((BASE/'research/mainline_behavior_repair_trial_v1/review.py').read_text(encoding='utf-8'))
    new=ast.parse((Path(__file__).parent/'candidate_review.py').read_text(encoding='utf-8'))
    functions=lambda tree:{n.name:ast.dump(n,include_attributes=False) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name!='main'}
    assert functions(old)==functions(new);names.append('all_certificate_math_and_setup_functions_AST_identical')
    with patch('torch.load',side_effect=denied),patch('torch.save',side_effect=denied),patch.object(original,'minimize',side_effect=denied):
        for variant in ('B4','B5','B6'):
            for head in ('zero','nonzero'):
                l,b,m,t,d,z,loss=make(variant,head,read(BASE/'configs/stage8c4n.json'),9)
                kw=dict(observer=Recorder(MemorySink()),cell=variant+'_seed42_cp0',synthetic_only=True,proxy_source_hash=e['bindings'][PROXY])
                ref=NormReserveConstructor(l,b,m,t,d,z,loss,oldcfg,initial_counts(),end,**kw)
                kw['observer']=Recorder(MemorySink())
                obj=HighBudgetConstructor(l,b,m,t,d,z,loss,newcfg,initial_counts(),end,**kw)
                verify_proof(t.numpy(),d.numpy(),obj.plan['norm_reserve'],newcfg['ftol'])
                assert obj.cfg==newcfg and obj.plan['norm_reserve']==ref.plan['norm_reserve']
                for factor in (1.,.5,1.+1e-11):
                    u=ref.start.copy()*factor
                    pairs=[(ref.values(u)['constraints'],obj.values(u)['constraints']),
                        (ref.jacobian(u),obj.jacobian(u)),(ref.signed_values(u)['vector'],obj.signed_values(u)['vector']),
                        (ref.represented_values(u,lambda x:ref.values(x)['constraints']),obj.represented_values(u,lambda x:obj.values(x)['constraints'])),
                        (ref.represented_J(u,ref.jacobian),obj.represented_J(u,obj.jacobian))]
                    for a,c in pairs:assert a.tobytes()==c.tobytes()
                    names.extend(variant+head+str(factor)+'_'+v for v in ('all_proxy_values_bitwise','all2305_proxy_J_bitwise',
                        'all_signed_values_bitwise','represented_values_bitwise','represented_J_bitwise'))
                cases.append(dict(variant=variant,head=head,old_caps=[20,64,24],new_caps=[100,1000,1000],norm_guard_unchanged=True))
        # These declared synthetic counters emulate the old cap, without spending
        # unneeded64/24 evaluations or resetting real research counters.
        ref.counts['parameter_evaluations']=64;obj.counts['parameter_evaluations']=64
        u=ref.start.copy()*.7
        try:ref.values(u)
        except TimeoutError as ex:assert str(ex)=='parameter evaluation cap'
        else:raise AssertionError('old cap control failed')
        obj.values(u);assert obj.counts['parameter_evaluations']==65
        names.extend(('old_parameter64_rejects','new_parameter65_is_admitted'))
        ref.counts['jacobian_evaluations']=24;obj.counts['jacobian_evaluations']=24
        try:ref.jacobian(u)
        except TimeoutError as ex:assert str(ex)=='Jacobian evaluation cap'
        else:raise AssertionError('old J cap control failed')
        obj.jacobian(u);assert obj.counts['jacobian_evaluations']==25
        names.extend(('old_J24_rejects','new_J25_is_admitted'))
        obj.counts['parameter_evaluations']=1000
        try:obj.values(ref.start.copy()*.6)
        except TimeoutError as ex:assert str(ex)=='parameter evaluation cap'
        else:raise AssertionError('registered new parameter cap bypassed')
        obj.counts['jacobian_evaluations']=1000
        try:obj.jacobian(ref.start.copy()*.6)
        except TimeoutError as ex:assert str(ex)=='Jacobian evaluation cap'
        else:raise AssertionError('registered new J cap bypassed')
        names.extend(('new_parameter1000_still_rejects','new_J1000_still_rejects'))
        l,b,m,t,d,z,loss=make('B4','nonzero',read(BASE/'configs/stage8c4n.json'),9)
        before=snapshot(l).fingerprint();factory=worker.Constructor
        with context(RUN/'synthetic_factory','B4_seed42_cp0',e,synthetic_only=True) as holder:
            obj=worker.Constructor(l,b,m,t,d,z,loss,newcfg,initial_counts(),end)
            assert type(obj) is HighBudgetConstructor and holder['constructor'] is obj and obj.cfg==newcfg
        assert worker.Constructor is factory and snapshot(l).fingerprint()==before
        names.extend(('real_production_factory_and_cfg_forwarded','factory_restored_and_learner_unchanged'))
    class Reader:
        def expired(self,now,seconds):return now>=seconds
    assert reason(181.,0.,7500,0,0,Reader(),oldcfg)=='HARD_SOLVER_TIME_LIMIT'
    assert reason(181.,0.,7500,0,0,Reader(),newcfg) is None
    assert reason(7200.,0.,7500,0,0,Reader(),newcfg)=='HARD_SOLVER_TIME_LIMIT'
    names.extend(('old_watchdog180_blocks','new_watchdog_passes181','new_watchdog7200_protects'))
    from .candidate_review import main as candidate_main
    assert "cfg['max_parameter_evaluations']" in __import__('inspect').getsource(candidate_main)
    names.append('independent_review_uses_registered_caps')
    write_at(RUN,'budget_checks.json',dict(passed=True,checks=len(names),names=names,cases=cases,
        research_executed=False,synthetic_counter_emulation_only=True,final_gates_unchanged=True))

from time import monotonic
from unittest.mock import patch
import numpy as np
import torch
from .common import *
from . import bridge,runtime
from ..mainline_constraint_representation_adapter_v1.fixtures import make
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_baseline_risk_cache_v1.constructor import CachedInteriorConstructor as InteriorConstructor
from ..mainline_signed_risk_adapter_v1.bridge import original
from ..mainline_interior_guard_v1.review import own

def forbidden(*a,**kw):raise AssertionError('research execution forbidden in entrance check')

def main():
    start=monotonic();cfg=configuration();end=start+cfg['preflight_seconds'];e=read(PREP/'entry.json');names=[]
    with patch('torch.load',side_effect=forbidden),patch('torch.save',side_effect=forbidden),patch.object(torch.optim.Adam,'step',side_effect=forbidden),patch.object(worker.Learner,'update',side_effect=forbidden):
        for variant in ('B4','B5','B6'):
            l,b,m,t,d,z,loss=make(variant,'nonzero',read(BASE/'configs/stage8c4n.json'),9);snap=snapshot(l).fingerprint()
            obj=InteriorConstructor(l,b,m,t,d,z,loss,settings(),worker.initial_counts(),end,observer=Recorder(MemorySink()),cell=variant+'_seed42_cp0',
                proxy_source_hash=e['bindings'][original.PROXY_PATH],synthetic_only=True)
            u=obj.start.copy();callback=obj.represented_values(u,lambda q:obj.values(q)['constraints']);obj.represented_J(u,obj.jacobian)
            rec={};arrays={}
            with patch.object(runtime,'write_at',lambda out,n,v:rec.update({n:v})),patch.object(runtime,'save_at',lambda out,n,v:arrays.update({n:v})):
                runtime.archive_interior(PREP,obj.cell,obj)
                runtime.archive_baseline(PREP,obj.cell,obj)
            record=rec['interior_runtime/'+obj.cell+'.json'];a=arrays['interior_runtime/'+obj.cell+'.npz']
            expected,eta=own(a['unshifted'],a['indices'],settings()['ftol'])
            assert callback.tobytes()==a['guarded'].tobytes()==expected.tobytes() and eta==record['plan']['guard']
            assert record['cache_matches_signed_cache'] and not record['cache_is_final_x'] and record['new_calculations']==0
            baseline=rec['baseline_runtime/'+obj.cell+'.json']
            assert baseline['table_hash']==obj.baseline_table.hash and baseline['new_calculations']==0
            assert baseline['preparation_seconds']==obj.baseline_preparation_seconds
            names.append(variant+'_baseline_preparation_archived_no_new_calculation')
            obj.final_x=u.copy()
            with patch.object(runtime,'write_at',lambda out,n,v:rec.update({n:v})),patch.object(runtime,'save_at',lambda out,n,v:arrays.update({n:v})):
                runtime.archive_interior(PREP,obj.cell,obj)
            assert rec['interior_runtime/'+obj.cell+'.json']['cache_is_final_x']
            assert snapshot(l).fingerprint()==snap and obj.native.calls==obj.native_calls_before
            names.extend(variant+'_'+k for k in ('archived_inward_Fraction_endpoint','cache_exact_point_binding','missing_final_not_claimed_final',
                'explicit_final_match','zero_archive_calculation','unchanged_live_no_backend'))
        for badcell in ('B4_seed1_cp0','B4_seed42_cp6'):
            try:bridge.admission(PREP,badcell,e,True)
            except ValueError:pass
            else:raise AssertionError('outside scope admitted')
            names.append('unregistered_'+badcell)
        bridge.admission(PREP,cells()[0],e,True);names.append('synthetic_only_scope_allowed')
        try:bridge.admission(RUN,cells()[0],e,False)
        except PermissionError:pass
        else:raise AssertionError('unregistered research admitted')
        names.append('research_before_registration_denied')
        try:bridge.admission(PREP,cells()[0],{**e,'stage':'RESEARCH'},True)
        except PermissionError:pass
        else:raise AssertionError('forged synthetic stage admitted')
        names.append('forged_stage_denied')
    verify(e['bindings'],e['external']);deadline(end)
    write_at(PREP,'checks.json',dict(passed=True,checks=len(names),names=names,seconds=monotonic()-start,
        baseline_preflight_checks_inherited=True,research_executed=False,research_checkpoint_reads=0,research_solver_calls=0))
    write_at(PREP,'decision.json',dict(status='BASELINE_CACHE_FINITE_ENTRANCE_PASSED',checks=len(names),training_permission=False,research_registered=False))
    seal(PREP,e);print(dict(passed=True,checks=len(names),research_executed=False),flush=True)

if __name__=='__main__':main()

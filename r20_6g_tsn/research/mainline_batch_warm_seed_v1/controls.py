from dataclasses import replace
from time import monotonic
from unittest.mock import patch
import numpy as np
from .common import *
from .seed import capture,direction,seed_scope,payload
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_current_origin_chain_v1_2.controls import fixture
from ..mainline_batch_window_v1.window import BatchWindow,BatchOrigin
from ..mainline_continuous_full18_v1_1.counts import initial_counts
from ..mainline_continuous_full18_v1_1 import domain as original

def main():
    if PREP.exists() or OUT.exists():raise FileExistsError('one warm seed preflight')
    e=registration();write_at(PREP,'entry.json',e);names=[]
    try:
        l,b,m,p=fixture(warm=True);w=BatchWindow(l);w.open_batch(b);c=initial_counts()
        o=BatchOrigin(w,b,m,p,c,generation=0,source_kind='synthetic')
        step=o.evaluate(o.packet['theta_before']+.5*o.packet['Adam_delta'],claim=o.token,out=PREP,name='synthetic-seed-source',end=monotonic()+120)
        def reject(fn,label):
            try:fn()
            except (ValueError,AssertionError):names.append(label)
            else:raise AssertionError('counterexample accepted: '+label)
        reject(lambda:capture(o,step,dict(adopted=False)),'unadopted_source_rejected')
        after=o.advance_shadow(step);d=capture(o,step,dict(adopted=True,after_snapshot_hash=after));names.append('genuine_adopted_direction_captured')
        q=BatchOrigin(w,b,m,p,c,generation=1,source_kind='synthetic');v=direction(q,d)
        assert np.array_equal(v,step.payload['policy_after']-o.packet['theta_before']);names.append('current_endpoint_and_parent_checked')
        for field,value,label in [('epoch',99,'cross_batch_rejected'),('generation',99,'wrong_generation_rejected'),('after_snapshot','wrong','wrong_snapshot_rejected')]:
            altered=replace(d,**{field:value});altered=replace(altered,binding=digest(payload(altered)))
            reject(lambda:direction(q,altered),label)
        altered=replace(d,before=d.before+1e-8);reject(lambda:direction(q,altered),'direction_tamper_rejected')
        cold=original.interior_start;adam=q.packet['Adam_delta']/float(np.linalg.norm(q.packet['Adam_delta']))
        # Use torch's radius, matching the physical constructor exactly.
        import torch
        adam=q.packet['Adam_delta']/float(torch.tensor(q.packet['Adam_delta']).norm())
        with seed_scope(q,d,PREP/'synthetic-seed'):
            seed=original.interior_start(adam,1e-8)
            assert np.array_equal(seed,cold(v,1e-8));names.append('canonical_original_interior_norm_preserved')
            reject(lambda:original.interior_start(adam,1e-8),'second_initialization_rejected')
        assert original.interior_start is cold;names.append('initialization_function_restored')
        assert np.array_equal(q.packet['Adam_delta'],adam*float(torch.tensor(q.packet['Adam_delta']).norm())) or np.allclose(q.packet['Adam_delta'],adam*float(torch.tensor(q.packet['Adam_delta']).norm()),rtol=1e-15,atol=0)
        names.append('original_Adam_not_replaced')
        with seed_scope(q,None,PREP/'synthetic-first'):
            assert original.interior_start is cold
        names.append('batch_first_step_keeps_current_Adam')
        w.validate_live();write_at(PREP,'checks.json',dict(passed=True,names=names,checks=len(names),counts=c,inherited_checks=28))
        verify(e['bindings'],e['external']);write_at(PREP,'decision.json',dict(passed=True,status='DETERMINISTIC_WARM_SEED_PREFLIGHT_PASSED',checks=len(names)))
    except BaseException as exc:write_at(PREP,'failure.json',dict(error=repr(exc)));raise
    finally:seal(PREP,e)
    print(read(PREP/'decision.json'),flush=True)

if __name__=='__main__':main()

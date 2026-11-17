from time import monotonic
from unittest.mock import patch
import numpy as np
from .common import *
from ..mainline_batch_window_v1_3 import review as original
from ..mainline_continuous_full18_v1_1.review import arrays
from ..mainline_safe_witness_trial_v1.method import interior_start

def main():
    begin=monotonic();e=entry()
    with patch.object(original,'OUT',OUT),patch.object(original,'entry',entry):original.main()
    checked=[]
    for cell in read(OUT/'execution.json')['completed']:
        result=read(OUT/f'cells/{cell}.json')
        for b in result['batches']:
            base=OUT/'windows'/cell/f"batch{b['epoch']:02d}/origins"/cell;prior=None
            for role in b['path_attempted']:
                leaf=base/role;s=read(leaf/'seed_selection.json');plan=read(leaf/'solver/plan.json');basis=arrays(leaf/'solver/basis.npz')
                o=arrays(leaf/'origin.npz');p=arrays(leaf/f'proposals/{cell}.npz');r=read(leaf/'record.json');adopt=read(leaf/'adoption.json')
                if prior is None:
                    assert s['kind']=='CURRENT_ADAM' and plan['continuous_initialization']['kind']=='CURRENT_ADAM'
                    assert not (leaf/'seed_source.npz').exists()
                else:
                    po,pp,pr,pa=prior;assert pa['adopted'];assert s['kind']==plan['continuous_initialization']['kind']=='PREVIOUS_ACCEPTED_SAME_BATCH_DIRECTION'
                    assert s['previous_step_hash']==pr['step_fingerprint']==r['parent_step_hash']
                    assert s['previous_generation']==pr['generation'] and s['current_generation']==r['generation']==pr['generation']+1
                    assert s['epoch']==b['epoch'] and s['token']==read(leaf/'batch_binding.json')['token']
                    src=arrays(leaf/'seed_source.npz');assert np.array_equal(src['previous_before'],po['theta_before'])
                    assert np.array_equal(src['previous_after'],pp['stored_parameters']) and np.array_equal(o['theta_before'],pp['stored_parameters'])
                    v=pp['stored_parameters']-po['theta_before'];assert np.array_equal(v,src['direction'])
                    seed=interior_start(v,s['guard']);assert np.array_equal(seed,src['seed']) and np.array_equal(seed,basis['seed'])
                    checked.append(dict(cell=cell,epoch=b['epoch'],role=role,same_batch_adopted_direction_and_actual_initial_point_verified=True))
                if adopt['adopted']:prior=(o,p,r,adopt)
    verify(e['bindings'],e['external']);write_at(OUT,'seed_review.json',dict(passed=True,checks=checked,new_forwards=0,new_solver_calls=0,seconds=monotonic()-begin))
    print(dict(warm_seed_review_passed=True,warm_steps=len(checked)),flush=True)

if __name__=='__main__':main()

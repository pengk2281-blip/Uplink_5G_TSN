"""Read-only recovery of certificates completed before the append failure."""
import sys,shutil
from fractions import Fraction as F
from time import monotonic
import numpy as np
from .common import *
from ..mainline_explicit_correction_target_audit_v1.spec import state,margins
from ..mainline_behavior_contract_review_20261008.common import load_metadata

from .counts import initial_counts
from ..mainline_behavior_repair_append_log_v1.transport import AppendOnlySink
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder

def main(cell):
    assert cell==CELLS[0];begin=monotonic();new_counts=initial_counts()
    sink=AppendOnlySink(cell,OUT,65536);observer=Recorder(sink);observer.external_phase('preparation',new_counts)
    e=entry()
    failure=read(FAILED/'cell_failures'/f'{cell}.json')
    assert 'FileExistsError' in failure['error'] and failure['counts']['shadow_origin_advances']==0
    err=(FAILED/'logs'/f'{cell}.err.log').read_text(encoding='utf-8')
    assert 'unsafe or non-progress step cannot advance origin' in err and "write_at(leaf,'record.json',record);break" in err
    for role in ['replay','path01']:
        old=FAILED/'origins'/cell/role;new=OUT/'origins'/cell/role
        shutil.copytree(old,new)
        for p in old.rglob('*'):
            if p.is_file():assert sha(p)==sha(new/p.relative_to(old))
    for name in [f'bootstrap/{cell}.npz',f'rejudgments/{cell}.json']:
        target=OUT/name;target.parent.mkdir(parents=True,exist_ok=True)
        assert not target.exists();shutil.copyfile(FAILED/name,target);assert sha(target)==sha(FAILED/name)
    leaf=OUT/'origins'/cell/'path01';record=read(leaf/'record.json')
    assert record['status']=='UNSAFE' and record['finite']['counts']['binary_expected_increase']>0
    with np.load(leaf/'origin.npz',allow_pickle=False) as z:theta=z['theta_before'].copy();before=z['theta_before'].copy()
    with np.load(MINIMUM/'proposals'/f'{cell}.npz',allow_pickle=False) as z:target=z['stored_parameters'].copy()
    with np.load(leaf/'proposals'/f'{cell}.npz',allow_pickle=False) as z:
        candidate=z['stored_parameters'].copy();logits=z['logits_before'].copy()
    expected=np.array([float(F(float(v))+F(1,16)*(F(float(t))-F(float(v)))) for v,t in zip(theta,target)])
    assert np.array_equal(expected,candidate)
    write_at(leaf,'adoption.json',dict(adopted=False,after_snapshot_hash=record['before_snapshot_hash'],
        rejection='unsafe or non-progress step cannot advance origin',recovered_after_append_failure=True,
        source_record_hash=sha(FAILED/'origins'/cell/'path01/record.json'),
        unchanged_state_evidence='current-origin verified before evaluate/advance; unsafe branch raises before any parameter or moment mutation; traceback reaches snapshot equality then failed append'))
    meta,_=load_metadata();rep=read(MINIMUM/'representation'/f'{cell}.json')['joint_correction'];t=rep['target']
    proof=margins(logits[t['global_index']],t,rep['positive_margin'])
    target_ok=bool(proof['satisfied'] and state(logits[t['global_index']],meta[t['global_index']])['regret']=='0')
    root=record['before_snapshot_hash'];supervised=read(FAILED/'supervision'/f'{cell}.json')
    result=dict(cell=cell,rejudgment_complete=True,stale_origin_rejected=read(OUT/'rejudgments'/f'{cell}.json')['stale_origin_rejected'],
        replay_status=read(OUT/'origins'/cell/'replay/record.json')['status'],path_attempted=['path01'],path_adopted=[],
        path_complete=False,path_stop='UNSAFE',unexecuted_suffix=15,final_fixed_target_pass=target_ok,cumulative=None,
        counts=failure['counts'],actual_live_hash_before=root,actual_live_hash_after=root,
        actual_live_hash_after_inferred_from_verified_unsafe_rejection=True,original_worker_normal_return=False,
        source_teacher_and_batch_frozen=True,original_single_step_acceptance_changed=False,
        recovered_existing_certificates=True,new_primary_forward_calls=0,new_primary_autograd_calls=0,
        recovery_seconds=monotonic()-begin,original_supervised_seconds=supervised['seconds'],
        original_counts_lower_bounds=True,seconds=supervised['seconds'])
    write_at(OUT,f'cells/{cell}.json',result)
    observer.external_phase('complete',new_counts);write_at(OUT,f'timing/{cell}.json',observer.summary());sink.close()
    print(dict(cell=cell,recovered_certificates=2,new_primary_forwards=0),flush=True)

if __name__=='__main__':main(sys.argv[1])

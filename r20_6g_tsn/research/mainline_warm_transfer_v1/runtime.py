import sys,gc
from time import monotonic
from unittest.mock import patch
import numpy as np,torch
from .common import *
from ..mainline_batch_window_v1.window import BatchWindow,BatchOrigin
from .batch import build
from ..mainline_batch_window_v1_3.target import select
from ..mainline_batch_warm_seed_v1.seed import capture
from ..mainline_batch_warm_seed_v1.adapter import solve_and_advance
from functools import partial
from ..mainline_continuous_full18_v1_1.counts import initial_counts
from ..mainline_continuous_full18_v1_1 import runtime as previous
from ..mainline_safe_witness_trial_v1.base_review import arrays_for
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_behavior_repair_append_log_v1.transport import AppendOnlySink
from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder

def save_batch(leaf,cell,b,origin,provenance,anchor):
    arrays={k:v.detach().numpy() if isinstance(v,torch.Tensor) else np.asarray(v) for k,v in b.items()}
    arrays.update(theta_before=origin.packet['theta_before'],delta_predicted=origin.packet['Adam_delta'],
                  logits_before=origin.packet['logits_before'],gradient=origin.packet['gradient'],clipped_gradient=origin.packet['clipped_gradient'])
    save_at(leaf,f'selection_source/bundles/{cell}.npz',arrays)
    with patch.object(previous,'OUT',leaf):previous.bootstrap(origin,cell)
    if anchor is not None:save_at(leaf,'oldlogp_anchor.npz',dict(theta=anchor))
    write_at(leaf,'batch.json',dict(provenance,token=origin.window_token,generation=origin.generation,
                                  origin_token=origin.token,parent_step_hash=origin.packet['parent_step_hash']))

def main(cell):
    e=entry();assert cell in CELLS;begin=monotonic();end=begin+settings()['cell_seconds'];torch.set_num_threads(1)
    counts=initial_counts();sink=AppendOnlySink(cell,OUT,65536);observer=GuardRecorder(sink);observer.external_phase('preparation',counts)
    results=[];validation=[];frame=None
    try:
        with patch.object(worker.Learner,'update',previous.blocked),patch.object(torch.optim.Adam,'step',previous.blocked),\
             patch.object(torch,'save',previous.blocked),patch.object(worker,'publish',previous.blocked):
            meta,pairs=load_metadata();live,original,source,_=arrays_for(cell)
            counts['policy_forward_batches']+=2;counts['policy_forward_states']+=len(original['ids'])+len(original['second'] if cell.startswith('B5') else original['idx'])
            root=snapshot(live).fingerprint();window=BatchWindow(live)
            observer.external_phase('solver',counts);frame=observer.begin('solver')
            for epoch in EPOCHS:
                deadline(end);leaf=OUT/'windows'/cell/f'batch{epoch:02d}'
                b,provenance,anchor=build(window.shadow,original,epoch,counts);window.open_batch(b)
                kind='original_checkpoint' if window.generation==0 else 'certified_shadow_successor'
                origin=observer.call('batch_origin_capture',BatchOrigin,window,b,meta,pairs,counts,generation=window.generation,source_kind=kind)
                start=origin;start_generation=window.generation;save_batch(leaf,cell,b,origin,provenance,anchor)
                if epoch==0:assert np.array_equal(origin.packet['theta_before'],source['theta_before'])
                goal,selection,plan=observer.call('batch_target_selection',select,origin,observer=observer,cell=cell,end=end)
                if goal is None:
                    held=window.hold(origin);write_at(leaf,'hold.json',held);validation.append(dict(origin.validation_counts))
                    result=dict(epoch=epoch,status='NO_ERROR_HOLD',success=True,path_attempted=[],path_adopted=[],
                                start_generation=start_generation,end_generation=window.generation,counts_after=dict(counts))
                    write_at(leaf,'result.json',result);results.append(result);continue
                write_at(leaf,f'targets/{cell}.json',goal);write_at(leaf,f'selection/{cell}.json',selection)
                write_at(leaf,f'representation/{cell}.json',plan)
                write_at(leaf,'execution.json',dict(attempted=[cell],completed=[cell]))
                target=goal['target'];attempts=[];adopted=[];stop=None;last=None;reached=False;prior=None
                for n in range(1,MAX_STEPS-window.generation+1):
                    if counts['continuous_iterations']>=200:stop='SHARED_WINDOW_ITERATION_CAP';break
                    if n>1:origin=observer.call('batch_origin_capture',BatchOrigin,window,b,meta,pairs,counts,generation=window.generation,source_kind='certified_shadow_successor')
                    step_leaf=leaf/'origins'/cell/f'path{n:02d}'
                    try:
                        with patch.object(previous,'solve_and_advance',partial(solve_and_advance,prior=prior)):
                            step,record=previous.public_step(origin,target,step_leaf,cell,observer,end)
                    except TimeoutError as exc:
                        stop='REGISTERED_SHARED_WINDOW_CAP: '+str(exc);validation.append(dict(origin.validation_counts))
                        write_at(step_leaf,'budget_stop.json',dict(reason=stop,counts=dict(counts),candidate_certified=False))
                        assert snapshot(window.shadow).fingerprint()==origin.before_hash;break
                    attempts.append(f'path{n:02d}');validation.append(dict(origin.validation_counts))
                    write_at(step_leaf,'batch_binding.json',dict(epoch=epoch,token=origin.window_token,batch_hash=provenance['hash']))
                    if record['adopted']:
                        adopted.append(f'path{n:02d}');last=step.payload;prior=capture(origin,step,record)
                        reached=previous.terminal(last['logits_after'],target,goal['original_terminal_positive_margin'],meta)
                    else:stop=record['status'] if record['status'] not in ('SAFE_PROGRESS','SAFE_CORRECTION') else 'STRUCTURAL_OR_PROGRESS_GATE_FAILED'
                    print(dict(cell=cell,batch=epoch,step=n,status=record['status'],adopted=record['adopted'],goal=reached,iterations=counts['continuous_iterations']),flush=True)
                    gc.collect()
                    if not record['adopted'] or reached:break
                if not reached and stop is None:stop='SHARED_WINDOW_16_STEP_CAP'
                total=None;total_ok=False
                if adopted:
                    with patch.object(previous,'OUT',leaf):total,total_ok=previous.cumulative(start,window,last,cell,b,meta,pairs,counts,end)
                success=bool(reached and total_ok and adopted)
                if success:window.finish_correction(origin,target,goal['original_terminal_positive_margin'])
                else:window.abort(stop or 'CUMULATIVE_BATCH_PROTECTION_FAILED')
                result=dict(epoch=epoch,status='CORRECTED' if success else 'STOPPED',success=success,path_attempted=attempts,path_adopted=adopted,
                            stop=stop,cumulative=total,cumulative_non_norm_pass=total_ok,fixed_target_pass=reached,
                            start_generation=start_generation,end_generation=window.generation,counts_after=dict(counts))
                write_at(leaf,'result.json',result);results.append(result)
                if not success:break
            observer.end(frame);frame=None;observer.external_phase('certificate',counts)
            window.validate_live();assert snapshot(live).fingerprint()==root
            result=dict(cell=cell,batches=results,completed_batches=len(results),window_success=len(results)==len(EPOCHS) and all(r['success'] for r in results),
                events=window.events,final_generation=window.generation,counts=counts,actual_live_hash_before=root,actual_live_hash_after=snapshot(live).fingerprint(),
                unexecuted_batches=len(EPOCHS)-len(results),validation_counts={k:sum(v[k] for v in validation) for k in ['legacy_packet_calls','fast_packet_calls','fast_packet_bytes']},
                historical_replay_only=True,training_permission=False,seconds=monotonic()-begin)
            from ..mainline_behavior_repair_trial_v1.math_core import flat
            from ..mainline_current_origin_chain_v1_2.runtime import opt_arrays
            final=opt_arrays(window.shadow.policy,window.shadow.opt);final['theta']=flat(window.shadow.policy).numpy().copy()
            value=opt_arrays(window.shadow.value,window.shadow.vopt)
            final.update(value_theta=flat(window.shadow.value).numpy().copy(),value_m=value['m'],value_v=value['v'],value_steps=value['steps'])
            save_at(OUT,f'final/{cell}.npz',final)
            write_at(OUT,f'cells/{cell}.json',result);observer.external_phase('complete',counts)
            write_at(OUT,f'timing/{cell}.json',observer.summary());print(dict(cell=cell,window_success=result['window_success']),flush=True)
    except BaseException as exc:
        write_at(OUT,f'cell_failures/{cell}.json',dict(error=repr(exc),counts=counts,retries=0));raise
    finally:sink.close()

if __name__=='__main__':main(sys.argv[1])

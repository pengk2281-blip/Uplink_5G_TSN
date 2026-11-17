from copy import deepcopy
from time import monotonic
from unittest.mock import patch
import numpy as np,torch
from .common import *
from .window import BatchWindow,BatchOrigin
from .target import select
from ..mainline_current_origin_chain_v1_2.controls import fixture
from ..mainline_current_origin_chain_v1_2.origin import ShadowSession,Step
from ..mainline_fast_current_origin_v1.origin import FastIssuedOrigin
from ..mainline_continuous_full18_v1_1.adapter import solve_and_advance
from ..mainline_continuous_full18_v1_1.counts import initial_counts
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_behavior_repair_timed_trial_v1.telemetry import MemorySink
from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder

def controls():
    torch.set_num_threads(1);names=[]
    def reject(fn,text):
        try:fn()
        except (ValueError,TypeError) as exc:assert text in str(exc),(text,str(exc))
        else:raise AssertionError('counterexample accepted: '+text)
    l,b,m,pairs=fixture();counts=initial_counts()
    legacy=ShadowSession(l);old=FastIssuedOrigin(legacy,b,m,pairs,counts,generation=0,source_kind='synthetic')
    different=deepcopy(b);different['ids']=different['ids'][1:].clone()
    newer=FastIssuedOrigin(legacy,different,m,pairs,counts,generation=0,source_kind='synthetic')
    old.verify();assert old.token!=newer.token
    write_at(PREP,'legacy_batch_observation.json',dict(old_origin_still_valid=True,same_parameter_generation=0,
        different_batch_tokens=True,scope='local origin semantics; no historical wrong adoption alleged'))
    names.append('legacy_local_semantics_do_not_invalidate_prior_batch')
    window=BatchWindow(l);window.open_batch(b)
    o=BatchOrigin(window,b,m,pairs,counts,generation=0,source_kind='synthetic')
    reject(lambda:window.open_batch(different),'prior batch unfinished');names.append('unfinished_batch_switch_rejected')
    saved=window.batch['dw'].clone();window.batch['dw'][0]+=1
    reject(o.verify,'active batch changed');window.batch['dw']=saved;names.append('active_batch_mutation_rejected')
    reject(lambda:BatchOrigin(window,different,m,pairs,counts,generation=0,source_kind='synthetic'),'differs from active batch')
    names.append('different_batch_origin_rejected')
    changed=deepcopy(m);changed[0]['guidance']=['0','1']
    reject(lambda:BatchOrigin(window,b,changed,pairs,counts,generation=0,source_kind='synthetic'),'teacher protection scope changed')
    names.append('teacher_scope_change_rejected')
    observer=GuardRecorder(MemorySink());observer.external_phase('preparation',counts)
    goal,_,_=select(o,observer=observer,cell='B5_seed123_cp0',end=monotonic()+180,synthetic_only=True)
    reject(lambda:select(o,observer=observer,cell='B5_seed123_cp0',end=monotonic()+180,synthetic_only=True),'already selected')
    names.append('one_target_selection_per_batch')
    reject(lambda:window.finish_correction(o,goal['target'],goal['original_terminal_positive_margin']),'no certified adoption')
    reject(lambda:window.hold(o),'with current errors');names.append('unfinished_correction_and_false_no_error_hold_rejected')
    original_adopt=o.advance_shadow
    def checked_adopt(step):
        reject(lambda:original_adopt(Step(deepcopy(step.payload),step.fingerprint)),'not issued')
        try:original_adopt(step,fault_after='policy')
        except RuntimeError as exc:assert 'synthetic shadow adoption fault' in str(exc)
        else:raise AssertionError('injected adoption fault absent')
        assert snapshot(window.shadow).fingerprint()==o.before_hash and window.generation==0 and not o.consumed
        return original_adopt(step)
    observer.external_phase('solver',counts);frame=observer.begin('solver')
    with patch.object(o,'advance_shadow',checked_adopt):
        step,record=solve_and_advance(o,goal['target'],out=PREP/'native',cell='B5_seed123_cp0',observer=observer,
                                      end=monotonic()+180,synthetic_only=True)
    observer.end(frame);observer.external_phase('certificate',counts)
    assert record['adopted'] and record['status']=='SAFE_CORRECTION'
    window.finish_correction(o,goal['target'],goal['original_terminal_positive_margin'])
    names+=['current_issued_native_correction','repacked_step_rejected','fault_restores_parameters_and_moments']
    window.open_batch(different)
    successor=BatchOrigin(window,different,m,pairs,counts,generation=1,source_kind='synthetic')
    reject(lambda:successor.require_before(o.token),'stale certificate comparison origin')
    names.append('old_origin_token_rejected_after_batch_switch')
    assert all(np.array_equal(successor.l.opt.state[p]['exp_avg'].numpy(),s['exp_avg'].numpy()) for p,s in zip(successor.l.policy.parameters(),o.packet['Adam_states']))
    names.append('Adam_moments_continue_across_batch_switch')
    # This fixture now has no teacher error. Keeping still is a valid identity
    # action, not a zero-displacement correction certificate or an Adam step.
    before=snapshot(window.shadow).fingerprint();prior=dict(counts)
    held=window.hold(successor)
    assert held['corrected']==0 and held['solver_calls']==0 and window.generation==1
    assert before==snapshot(window.shadow).fingerprint() and counts==prior
    write_at(PREP,'no_error_hold.json',held);names.append('no_error_hold_identity_including_optimizer_and_generation')
    reject(successor.verify,'stale or closed batch epoch');names.append('closed_hold_invalidates_unused_origin_without_parameter_change')
    window.open_batch(b)
    next_origin=BatchOrigin(window,b,m,pairs,counts,generation=1,source_kind='synthetic')
    reject(successor.verify,'stale or closed batch epoch');names.append('old_batch_epoch_rejected_with_same_parameter_generation')
    assert next_origin.counts is counts and counts['continuous_iterations']>0 and counts['continuous_iterations']<200
    names.append('shared_solver_cost_not_reset_on_batch_switch')
    window.abort('synthetic rejection');reject(lambda:window.open_batch(b),'window aborted')
    names.append('aborted_window_cannot_continue')
    window.validate_live();observer.external_phase('complete',counts)
    return dict(passed=True,checks=len(names),names=names,counts=counts,real_teacher_no_error_coverage=False,new_real_solver_calls=0)

def main():
    if PREP.exists() or OUT.exists():raise FileExistsError('one batch-window preflight')
    e=registration();write_at(PREP,'entry.json',e)
    try:
        r=controls();write_at(PREP,'checks.json',r);verify(e['bindings'],e['external'])
        write_at(PREP,'decision.json',dict(passed=True,status='BATCH_WINDOW_PREFLIGHT_PASSED',checks=r['checks']))
    except BaseException as exc:write_at(PREP,'failure.json',dict(error=repr(exc)));raise
    finally:seal(PREP,e)
    print(read(PREP/'decision.json'),flush=True)

if __name__=='__main__':main()

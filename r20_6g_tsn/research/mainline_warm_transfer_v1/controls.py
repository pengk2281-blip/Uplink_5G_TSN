from copy import deepcopy
from time import monotonic
from unittest.mock import patch
import numpy as np,torch
from .common import *
from .batch import build
from .report import summarize,equal_prefix
from ..mainline_current_origin_chain_v1_2.controls import fixture
from ..mainline_batch_window_v1.window import BatchWindow,BatchOrigin
from ..mainline_batch_window_v1_3.target import select
from ..mainline_continuous_full18_v1_1.counts import initial_counts
from ..mainline_behavior_repair_timed_trial_v1.telemetry import MemorySink
from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder
from ..mainline_behavior_repair_append_log_v1.transport import StatusReader

def checks():
    names=[];l,b,m,p=fixture(warm=True);c=initial_counts()
    b['idx']=torch.tensor([0,1]);b['ids']=torch.tensor([1,0]);b['second']=torch.tensor([0,1])
    batches=[build(l,b,i,c)[0] for i in EPOCHS]
    for k in ('idx','ids','second'):
        assert torch.equal(batches[1][k],b[k][1::2]) and torch.equal(batches[2][k],b[k][0::2])
        merged=torch.empty_like(b[k]);merged[1::2]=batches[1][k];merged[0::2]=batches[2][k];assert torch.equal(merged,b[k])
    names+=['three_batch_membership_exact','odd_even_positions_partition_original','original_indices_unchanged']
    for x in batches:
        for k in ('dx','dp','dm','dt','dw'):assert torch.equal(x[k],b[k])
    names.append('underlying_teacher_arrays_unchanged')
    # Same policy class, synthetic B4 builder branch; no actual learner update.
    old=deepcopy(b);old.update(x=b['dx'].clone(),p=b['dp'].clone(),mask=b['dm'].clone(),action=torch.zeros(2,dtype=torch.int64),
                             oldlogp=torch.full((2,),17.,dtype=torch.float64),adv=torch.tensor([1.,-1.]),targetv=torch.zeros(2))
    l.variant='B4'
    third,prov,anchor=build(l,old,2,c);i=third['idx']
    with torch.no_grad():z=l.policy(third['x'][i],third['p'][i],third['mask'][i]).numpy()
    maximum=z.max(1);logden=maximum+np.log(np.exp(z-maximum[:,None]).sum(1));expected=z[np.arange(len(i)),third['action'][i].numpy()]-logden
    assert np.allclose(expected,third['oldlogp'][i].numpy(),rtol=1e-12,atol=1e-12)
    assert torch.equal(third['oldlogp'][1::2],old['oldlogp'][1::2]) and prov['oldlogp_reanchored']
    assert torch.equal(third['adv'],old['adv']) and torch.equal(third['targetv'],old['targetv'])
    names+=['third_B4_batch_oldlogp_independently_checked','third_batch_unselected_oldlogp_retained','historical_advantages_targets_not_relabeled_as_new']
    try:build(l,old,3,c)
    except ValueError:names.append('fourth_batch_rejected')
    else:raise AssertionError('unregistered fourth epoch accepted')
    l,b,m,p=fixture(warm=True);w=BatchWindow(l);noerror=deepcopy(m)
    for x in noerror:x['guidance']=['1','1']
    tokens=[];last=None
    for epoch in EPOCHS:
        if last is not None:
            try:last.verify()
            except ValueError:pass
            else:raise AssertionError('closed batch origin accepted')
        w.open_batch(b);o=BatchOrigin(w,b,noerror,p,c,generation=0,source_kind='synthetic');tokens.append(o.window_token)
        assert w.hold(o)['before']==w.events[-1]['after'];last=o
    assert len(set(tokens))==3 and w.generation==0
    names+=['three_hold_epochs_have_distinct_tokens','old_origin_invalid_without_parameter_change','three_holds_do_not_advance_Adam_or_parameters']
    c=initial_counts();sink=MemorySink();observer=GuardRecorder(sink);observer.external_phase('preparation',c);locals=[]
    l,b,m,p=fixture(warm=True)
    for epoch in EPOCHS:
        w=BatchWindow(l);w.open_batch(b);o=BatchOrigin(w,b,m,p,c,generation=0,source_kind='synthetic')
        _,ev,_=observer.call('target_selection',select,o,observer=observer,cell='B5_seed123_cp0',end=monotonic()+120,synthetic_only=True)
        locals.append(ev['counts']['target_selection_analytic_actions']);assert observer.counts is c
    assert c['target_selection_derivative_passes']==3 and c['target_selection_analytic_actions']==sum(locals)
    observer.external_phase('complete',c);reader=StatusReader(PREP/'unused')
    for n,s in enumerate(sink.states,1):reader.accept(dict(state_sequence=n,state=s))
    names+=['three_scans_counters_accumulate','three_scans_preserve_recorder_identity','three_scan_journal_original_reader_passed']
    fake=dict(cell='B4_seed123_cp3',batches=[dict(success=True,path_adopted=['path01']) for _ in EPOCHS],window_success=True,
              counts=dict(continuous_iterations=6,parameter_evaluations=8,jacobian_evaluations=6))
    stages=[dict(stage='restoration',iterations=1),dict(stage='target_progress',iterations=1)]*3
    assert summarize(fake,stages)['window_success'];assert equal_prefix(np.array([1.,2.]),np.array([1.,2.]))
    assert not equal_prefix(np.array([1.,2.]),np.array([1.,3.]))
    names+=['summary_success_branch_array_import_executed','unequal_prefix_detected']
    bad=deepcopy(fake);bad['batches'][-1]['success']=False;bad['window_success']=False;assert not summarize(bad,stages)['window_success']
    short=deepcopy(fake);short['batches']=short['batches'][:2];short['window_success']=False;assert not summarize(short,stages)['window_success']
    names+=['failed_batch_not_reported_success','unexecuted_third_batch_not_reported_success']
    try:summarize(fake,stages[:-1])
    except ValueError:names.append('iteration_sum_mismatch_rejected')
    else:raise AssertionError('wrong cost sum accepted')
    return dict(passed=True,checks=len(names),names=names,new_scientific_solver_calls=0,synthetic_counts=c)

def main():
    if PREP.exists() or OUT.exists():raise FileExistsError('one prospective transfer preflight')
    e=registration();write_at(PREP,'entry.json',e)
    try:
        torch.set_num_threads(1);r=checks();write_at(PREP,'checks.json',r);verify(e['bindings'],e['external'])
        write_at(PREP,'decision.json',dict(passed=True,status='THREE_BATCH_TRANSFER_PREFLIGHT_PASSED',checks=r['checks']))
    except BaseException as exc:write_at(PREP,'failure.json',dict(error=repr(exc)));raise
    finally:seal(PREP,e)
    print(read(PREP/'decision.json'),flush=True)

if __name__=='__main__':main()

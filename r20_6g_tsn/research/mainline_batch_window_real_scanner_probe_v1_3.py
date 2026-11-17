"""Existing real second-batch snapshot, only origin capture and target scanning."""
from pathlib import Path
from time import monotonic
import numpy as np,torch
from .mainline_batch_window_v1_3.common import ROOT,BASE,PREP,read,sha,verify,write_at,save_at,seal,settings
from .mainline_batch_window_v1_3.target import select
from .mainline_batch_window_v1.window import BatchWindow,BatchOrigin
from .mainline_continuous_full18_v1_1.review import arrays
from .mainline_safe_witness_trial_v1 import candidate_review as reference
from .mainline_behavior_repair_trial_v1.math_core import install_prediction
from .mainline_behavior_contract_review_20261008.common import load_metadata
from .mainline_behavior_repair_timed_trial_v1.telemetry import MemorySink
from .mainline_zero_guard_trial_v1.telemetry import GuardRecorder
from .mainline_behavior_repair_append_log_v1.transport import StatusReader
OUT=BASE/'artifacts/mainline_batch_window_real_scanner_probe_v1_3'
SOURCE=BASE/'artifacts/mainline_batch_window_v1_2'
CELL='B4_seed42_cp3'

def states(module,a,prefix=''):
    out=[];at=0
    for index,p in enumerate(module.parameters()):
        size=p.numel();out.append(dict(step=torch.tensor(float(a[prefix+'step_predicted'][index]),dtype=torch.float32),
            exp_avg=torch.tensor(a[prefix+'m_predicted'][at:at+size]).reshape(p.shape),
            exp_avg_sq=torch.tensor(a[prefix+'v_predicted'][at:at+size]).reshape(p.shape)));at+=size
    assert at==len(a[prefix+'m_predicted']);return out

def main():
    if OUT.exists():raise FileExistsError('one existing-position real-scanner probe')
    begin=monotonic();m=read(PREP/'delivery_manifest.json');source=read(SOURCE/'delivery_manifest.json')
    bindings=dict(m['bindings'])
    for k,h in source['bindings'].items():
        if k in bindings:assert bindings[k]==h
        bindings[k]=h
    for p in [Path(__file__),PREP/'delivery_manifest.json',SOURCE/'delivery_manifest.json']:
        bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    e=dict(bindings=bindings,external=m['external'],new_solver_calls=0,new_parameter_positions=0,
        current_origin_source='hypothetical reconstruction of already certified archived endpoint',training_permission=False)
    verify(e['bindings'],e['external']);write_at(OUT,'entry.json',e);torch.set_num_threads(1)
    try:
        leaf=SOURCE/'windows'/CELL;first=leaf/'batch00/origins'/CELL/'path01'
        a=arrays(first/'origin.npz');proposal=arrays(first/f'proposals/{CELL}.npz')
        second=arrays(leaf/f'batch01/selection_source/bundles/{CELL}.npz')
        live=reference.Learner.load(reference.OLD/'B4/seed42/checkpoint3.pt');window=BatchWindow(live)
        install_prediction(window.shadow.policy,window.shadow.opt,torch.tensor(proposal['stored_parameters']),states(window.shadow.policy,a))
        install_prediction(window.shadow.value,window.shadow.vopt,torch.tensor(proposal['stored_value_parameters']),states(window.shadow.value,a,'value_'))
        b={k:torch.tensor(second[k]) for k in ('dx','dp','dm','dt','dw','x','p','mask','t','w','idx','ids','adv','targetv','action','oldlogp') if k in second}
        b['lam']=float(second['lam']);window.open_batch(b);meta,pairs=load_metadata()
        c=read(leaf/'batch00/result.json')['counts_after'];before=dict(c)
        origin=BatchOrigin(window,b,meta,pairs,c,generation=0,source_kind='hypothetical_archive')
        assert np.array_equal(origin.packet['theta_before'],second['theta_before'])
        assert np.array_equal(origin.packet['Adam_delta'],second['delta_predicted'])
        assert np.array_equal(origin.packet['logits_before'],second['logits_before'])
        sink=MemorySink();observer=GuardRecorder(sink);observer.external_phase('preparation',c)
        goal,evidence,plan=observer.call('real_second_batch_selection',select,origin,observer=observer,cell=CELL,end=monotonic()+300)
        assert observer.counts is c and sink.states[-1]['counts']==dict(c)
        assert c['target_selection_derivative_passes']==2 and c['target_selection_analytic_actions']==4098+4096
        observer.external_phase('complete',c);reader=StatusReader(OUT/'unused')
        for n,s in enumerate(sink.states,1):reader.accept(dict(state_sequence=n,state=s))
        assert reader.last['counts']==dict(c);window.validate_live()
        write_at(OUT,'target.json',goal);write_at(OUT,'selection.json',evidence);write_at(OUT,'representation.json',plan)
        write_at(OUT,'analysis.json',dict(passed=True,cell=CELL,current_snapshot_arrays_bitwise=True,global_passes=c['target_selection_derivative_passes'],
            global_action_rows=c['target_selection_analytic_actions'],new_scan_actions=4096,original_status_reader_passed=True,
            observer_global_counter_identity=True,added_counts={k:c[k]-before[k] for k in c},
            new_solver_calls=0,new_parameter_positions=0,source_not_reclassified_as_new_certified_chain=True,seconds=monotonic()-begin))
        write_at(OUT,'decision.json',dict(passed=True,status='REAL_SECOND_BATCH_SCANNER_BINDING_PASSED',new_solver_calls=0,
            new_adoptions=0,new_parameter_positions=0,training_permission=False))
        verify(e['bindings'],e['external'])
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,e)
    print(read(OUT/'decision.json'),flush=True)

if __name__=='__main__':main()

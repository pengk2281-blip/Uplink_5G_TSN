import json
from copy import deepcopy
from .common import *
from .counters import initial_counts,original
from ..mainline_behavior_repair_append_log_v1.transport import AppendOnlySink,StatusReader
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder


def main(e):
    names=[];c=initial_counts();old=original()
    assert {k:c[k] for k in old}==old and set(c)-set(old)=={'target_selection_derivative_passes','target_selection_analytic_actions'}
    assert all(c[k]==0 for k in c)
    names.extend(('all_original_initial_values_retained','two_new_keys_only_initial_zero'))
    # Reproduce the exact rejected prefix, then accept only its initial declaration fix.
    path=BASE/'artifacts/mainline_joint_correction_trial_v1/phases/B4_seed42_cp0.jsonl';states=[json.loads(line) for line in path.read_bytes().split(b'\n')[:-1]]
    fixed=deepcopy(states[:2]);fixed[0]['state']['counts'].update(target_selection_derivative_passes=0,target_selection_analytic_actions=0)
    reader=StatusReader(path)
    for row in fixed:reader.accept(row)
    assert reader.state_sequence==2 and reader.last['counts']['target_selection_derivative_passes']==1
    names.append('actual_failed_prefix_accepts_fixed_initial_schema')
    for name,change in [('late extra',lambda d:d.update(unregistered=1)),
                        ('removed key',lambda d:d.pop('target_selection_analytic_actions')),
                        ('negative',lambda d:d.update(target_selection_derivative_passes=-1)),
                        ('float type',lambda d:d.update(target_selection_derivative_passes=1.)),
                        ('counter rollback',lambda d:d.update(target_selection_derivative_passes=0))]:
        r=StatusReader(path)
        for row in fixed:r.accept(row)
        bad=deepcopy(fixed[1]);bad['state_sequence']=3;change(bad['state']['counts'])
        try:r.accept(bad)
        except ValueError:pass
        else:raise AssertionError('counter negative control admitted: '+name)
        names.append(name+'_still_rejected')
    out=RUN/'counter_controls';sink=AppendOnlySink('schema',out);recorder=Recorder(sink)
    try:
        recorder.external_phase('preparation',c)
        c['target_selection_derivative_passes']=1;c['target_selection_analytic_actions']=9;c['analytic_jacobian_legal_actions']=9
        recorder.call('synthetic_binding_event',lambda:None)
        recorder.external_phase('complete',c)
    finally:sink.close()
    r=StatusReader(out/'phases/schema.jsonl');finished=r.finish(normal=True)
    assert finished['last_state']['counts']==c and finished['records']==4 and finished['solver_since'] is None
    names.append('real_sink_recorder_reader_closed_journal')
    write_at(RUN,'counter_checks.json',dict(passed=True,checks=len(names),names=names,old_decoder_unchanged=True,
                                          original_counts_preserved=True,research_executed=False))

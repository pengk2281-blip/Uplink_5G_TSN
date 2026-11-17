from unittest.mock import patch
import json
import numpy as np
import torch
from .common import *
from .observations import ObservationRecorder,point_hash
from .observations import ObservationArchive
from .diagnostic_review import verify_point
from ..mainline_behavior_repair_append_log_v1.transport import AppendOnlySink
from .constructor import TrialConstructor
from ..mainline_signed_cache_marshal_trial_v1.constructor import TrialConstructor as Baseline
from ..mainline_constraint_representation_adapter_v1 import constructor as representation
from ..mainline_constraint_representation_adapter_v1.fixtures import make
from ..mainline_behavior_repair_timed_trial_v1.telemetry import Recorder,MemorySink
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_zero_guard_trial_v1 import telemetry
from ..mainline_zero_guard_adapter_v1.backend import COUNTERS

def check_observations(names,end,e):
    torch.set_num_threads(1);rng=torch.random.get_rng_state().clone()
    for variant in ('B4','B5','B6'):
        for kind in ('zero','nonzero'):
            l,b,m,t,d,z,loss=make(variant,kind,read(BASE/'configs/stage8c4n.json'),9)
            before=snapshot(l).fingerprint();c1=worker.initial_counts();c2=worker.initial_counts()
            kw=dict(cell=variant+'_seed42_cp0',proxy_source_hash=e['bindings']['r20_6g_tsn/research/mainline_behavior_repair_trial_v1/constructor.py'],synthetic_only=True)
            with patch.object(representation,'settings',settings):base=Baseline(l,b,m,t,d,z,loss,settings(),c1,end,observer=Recorder(MemorySink()),**kw)
            obs=ObservationRecorder(MemorySink());obj=TrialConstructor(l,b,m,t,d,z,loss,settings(),c2,end,observer=obs,**kw)
            first=obj.start.copy();second=first.copy();second[0]+=1e-6
            for u in (first,second):
                a=base.represented_values(u,lambda q:base.values(q)['constraints'])
                v=obj.represented_values(u,lambda q:obj.values(q)['constraints'])
                ja=base.represented_J(u,base.jacobian);jv=obj.represented_J(u,obj.jacobian)
                assert a.tobytes()==v.tobytes() and ja.tobytes()==jv.tobytes() and ja.shape[1]==2305
                assert c1==c2 and base.signed_counts==obj.signed_counts and base.exp_counts==obj.exp_counts
            archive=obs.diagnostic_archive;assert len(archive.rows)==2
            row=archive.rows[-1];arr=archive.arrays[row['array_file']]
            assert row['point_hash']==point_hash(second) and arr['u'].tobytes()==second.tobytes()
            assert row['minimum_represented']==float(arr['represented'].min()) and row['negative_represented']==int((arr['represented']<0).sum())
            assert row['trial_position_change']==float(np.linalg.norm(second-first))
            n=len(archive.rows);prior=dict(c2)
            returned=obj.represented_values(second,lambda q:obj.values(q)['constraints'])
            assert len(archive.rows)==n and c2==prior and returned.tobytes()==arr['represented'].tobytes()
            bad=returned.copy();bad[0]+=1e-6
            try:archive.record(obj,second,bad)
            except ValueError:pass
            else:raise AssertionError('changed diagnostic duplicate accepted')
            assert snapshot(l).fingerprint()==before and torch.equal(rng,torch.random.get_rng_state())
            verify_point(archive.rows[0],archive.arrays[archive.rows[0]['array_file']],first,None)
            verify_point(row,arr,first,first)
            altered=dict(row,minimum_represented=row['minimum_represented']-1.)
            try:verify_point(altered,arr,first,first)
            except AssertionError:pass
            else:raise AssertionError('incorrect diagnostic minimum accepted')
            names.extend(variant+'_'+kind+'_'+v for v in ('values_and_all2305_J_columns_bitwise','original_counts_identical',
                'paired_diagnostic_position_and_constraints','trial_distance_verified','duplicate_without_new_evaluation','duplicate_mutation_rejected',
                'independent_array_arithmetic','incorrect_minimum_rejected','live_and_RNG_unchanged'))
    # Real file transport, still a synthetic fixture and no solver/checkpoint reads.
    disk=ObservationArchive(PREP/'observation_disk_control','synthetic')
    disk.record(obj,second,returned);disk.close()
    raw=(PREP/'observation_disk_control/observations/synthetic.jsonl').read_bytes()
    diskrow=json.loads(raw);assert raw.endswith(b'\n') and diskrow['index']==1
    with np.load(PREP/'observation_disk_control'/diskrow['array_file'],allow_pickle=False) as z:
        verify_point(diskrow,{k:z[k] for k in z.files},obj.start,None)
    assert (PREP/'observation_disk_control/diagnostic_basis/synthetic.npz').exists()
    sink=AppendOnlySink('synthetic',PREP/'observation_recorder_disk_control')
    recorder=ObservationRecorder(sink)
    assert recorder.diagnostic_archive.out==PREP/'observation_recorder_disk_control' and recorder.diagnostic_archive.cell=='synthetic'
    recorder.diagnostic_archive.close();sink.close()
    names.extend(('disk_array_JSON_pair_roundtrip','disk_basis_present','append_only_sink_diagnostic_path_binding'))
    args=[np.array(0.) for _ in range(36)];args[2]=np.zeros(2305);args[10]=np.array(1);args[11]=np.array(1);args[14]=np.array(.5)
    counter=dict.fromkeys(COUNTERS,0)
    def fn(*args):return None
    obs=ObservationRecorder(MemorySink())
    with patch.object(telemetry,'kernel',lambda:fn),patch.object(telemetry,'counters',lambda f:counter):
        obs.call('slsqp_backend',fn,*args,details={},after=lambda:dict(mode_after=1,major_iteration_after=1))
    assert obs.backend_context['native_alpha']==.5 and obs.backend_context['point_hash']==point_hash(args[2])
    assert obs.backend_context['event_sequence']==obs.sequence and obs.backend_context['id']==obs.frames
    names.extend(('native_alpha_slot14_observed_without_mutation','backend_event_and_position_binding'))

"""Save existing paired u/constraint buffers. Never call any numerical oracle."""
import hashlib
import json
import numpy as np
from .common import save_at,write_at
from ..mainline_zero_guard_trial_v1.telemetry import GuardRecorder

def point_hash(u):return hashlib.sha256(np.asarray(u,dtype=np.float64).tobytes()).hexdigest()

class ObservationArchive:
    def __init__(self,out=None,cell=None):
        self.out=out;self.cell=cell;self.keys={};self.previous=None;self.rows=[];self.arrays={};self.stream=None
        if out is not None:
            file=out/'observations'/f'{cell}.jsonl';file.parent.mkdir(parents=True,exist_ok=True)
            self.stream=file.open('xb',buffering=0)

    def record(self,obj,u,represented):
        key=obj.key(u);r=np.asarray(represented);signature=hashlib.sha256(r.tobytes()).hexdigest()
        if key in self.keys:
            if self.keys[key]!=signature:raise ValueError('same diagnostic point changed constraints')
            return
        assert len(self.keys)<obj.cfg['max_parameter_evaluations']
        assert key in obj.cache and obj.signed_cache['key']==key
        assert r.dtype==np.float64 and r.shape==(obj.plan['represented_rows'],) and np.isfinite(r).all()
        index=len(self.keys)+1;x=np.asarray(u,dtype=np.float64)
        if index==1:
            basis=dict(start=obj.start.copy(),radius=np.array(obj.radius,dtype=np.float64))
            if self.out is None:self.arrays['basis']=basis
            else:save_at(self.out,'diagnostic_basis/'+self.cell+'.npz',basis)
        arrays=dict(u=x.copy(),represented=r.copy())
        name=f'diagnostic_arrays/{self.cell}/point{index:03d}.npz'
        if self.out is None:self.arrays[name]=arrays
        else:save_at(self.out,name,arrays)
        diff=x-obj.start
        row=dict(index=index,point_hash=point_hash(x),represented_hash=signature,array_file=name,
            linked_event_sequence=obj.observer.sequence,counts=dict(obj.counts),
            backend_context=getattr(obj.observer,'backend_context',None),
            objective=.5*float(np.dot(diff,diff)),policy_loss=float(obj.cache[key]['loss']),
            minimum_represented=float(r.min()),negative_represented=int((r<0).sum()),
            u_norm2=float(np.dot(x,x)),trial_position_change=None if self.previous is None else float(np.linalg.norm(x-self.previous)),
            paired_existing_arrays=True,accepted_iterate=False,new_forward_or_J_evaluations=0)
        raw=(json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode('utf-8')
        assert len(raw)<=65536
        if self.stream is not None:
            if self.stream.write(raw)!=len(raw):raise OSError('diagnostic short write')
            self.stream.flush()
        else:self.rows.append(row)
        self.keys[key]=signature;self.previous=x.copy()

    def close(self):
        if self.stream is not None:self.stream.close()

class ObservationRecorder(GuardRecorder):
    def __init__(self,sink,**kw):
        super().__init__(sink,**kw);self.backend_context=None
        if hasattr(sink,'log'):self.diagnostic_archive=ObservationArchive(sink.log.parent.parent,sink.log.stem)
        else:self.diagnostic_archive=ObservationArchive()

    def call(self,stage,fn,*args,**kw):
        result=super().call(stage,fn,*args,**kw)
        if stage=='slsqp_backend':
            # Frozen SciPy 36-slot interface: x=2, major=10, mode=11, alpha=14.
            alpha=float(args[14])
            self.backend_context=dict(event_sequence=self.sequence,id=self.frames,major_iteration=int(args[10]),
                mode=int(args[11]),native_alpha=alpha if np.isfinite(alpha) else None,
                native_alpha_finite=bool(np.isfinite(alpha)),point_hash=point_hash(args[2]))
        return result
